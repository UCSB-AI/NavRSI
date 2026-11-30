"""SWE-bench provider: public tasks in, native resolved scores out.

No dataset download or shared registration occurs on import. Private evaluator
rows belong to the scorer, never to an episode or its tools.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
from time import monotonic

from .swebench_runtime import DockerRepository
from ..core.infrastructure import InfrastructureError

VERIFIED = 'princeton-nlp/SWE-bench_Verified'
STANDARD = 'princeton-nlp/SWE-bench'
SWEGYM = 'SWE-Gym/SWE-Gym'
VERIFIED_PARTITION_PROTOCOL = 'swebench-verified-partitioned-v3'
PUBLIC_FIELDS = {'instance_id', 'repo', 'base_commit', 'problem_statement'}


def verified_partition_manifest(config):
    """Explicit opt-in: a frozen 500-case manifest and its exact content hash."""
    if config.get('protocol') != VERIFIED_PARTITION_PROTOCOL:
        return None
    path = Path(config['verified_partition_manifest'])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != config.get('verified_partition_manifest_sha256'):
        raise ValueError('Verified partition manifest checksum mismatch')
    manifest = json.loads(data)
    if manifest.get('protocol') != VERIFIED_PARTITION_PROTOCOL or manifest.get('seed') != 42:
        raise ValueError('Incorrect Verified partition protocol')
    partitions = manifest['partitions']
    if set(partitions) != {'search', 'validation', 'test'}:
        raise ValueError('Verified manifest requires three partitions')
    ids = [ident for values in partitions.values() for ident in values]
    if len(ids) != 500 or len(set(ids)) != 500:
        raise ValueError('Verified manifest must partition all 500 unique cases')
    if manifest.get('canonical_case_ids') != sorted(ids):
        raise ValueError('Verified canonical corpus identity differs')
    if manifest.get('counts') != {key: len(value) for key, value in partitions.items()}:
        raise ValueError('Verified manifest counts differ')
    if manifest.get('dataset') != VERIFIED or not re.fullmatch(r'[0-9a-f]{40}', manifest.get('dataset_revision', '')):
        raise ValueError('Verified manifest dataset identity is invalid')
    return manifest


def public_task(row):
    task = {key: row[key] for key in PUBLIC_FIELDS}
    if any(not isinstance(value, str) or not value for value in task.values()):
        raise ValueError('Task fields must be nonempty strings')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', task['instance_id']):
        raise ValueError('Unsafe instance ID')
    if not re.fullmatch(r'[0-9a-f]{40}', task['base_commit']):
        raise ValueError('base_commit must be a full Git SHA')
    return task


def tool(name, description, properties, required):
    return dict(type='function', function=dict(name=name, description=description,
        parameters=dict(type='object', properties=properties, required=required,
                        additionalProperties=False)))


TOOLS = [tool('shell', 'Run a shell command in the isolated issue repository.',
              {'command': {'type': 'string'}}, ['command']),
         tool('edit', 'Write a UTF-8 file relative to the issue repository.',
              {'path': {'type': 'string'}, 'content': {'type': 'string'}}, ['path', 'content'])]


class SWEBenchAdapter:
    name = 'swebench'

    def __init__(self, config, *, rows, scorer, repository_factory=None):
        # Explicit rows permit pinned local exports and offline tests. Do not let
        # an implicit HF test download decide the search/held-out boundary.
        self.config = deepcopy(config)
        dataset = config.get('dataset', VERIFIED)
        verified_manifest = verified_partition_manifest(config)
        if dataset not in {STANDARD, VERIFIED, SWEGYM}:
            raise ValueError('Unsupported SWE-bench dataset')
        expected = {'search': (STANDARD, 'train'), 'validation': (STANDARD, 'dev'),
                    'test': (VERIFIED, 'test')}
        source_pair = (dataset, config.get('split', 'test'))
        if verified_manifest is not None:
            partition = config.get('partition')
            if (source_pair != (VERIFIED, 'test') or
                    config.get('dataset_revision') != verified_manifest['dataset_revision'] or
                    set(config.get('case_ids', [])) != set(verified_manifest['partitions'].get(partition, []))):
                raise ValueError('Verified source conflicts with frozen partition manifest')
        elif (source_pair != expected.get(config.get('partition')) and
                not (config.get('partition') == 'search' and source_pair == (SWEGYM, 'train'))):
            raise ValueError('SWE dataset/split conflicts with protocol partition')
        for key in ('dataset_revision', 'partition', 'case_ids'):
            if not config.get(key):
                raise ValueError('Explicit ' + key + ' required')
        if config['partition'] not in {'search', 'validation', 'test'}:
            raise ValueError('Unknown partition')
        self.data = {}
        for row in rows:
            task = public_task(row)
            if task['instance_id'] in self.data:
                raise ValueError('Duplicate instance ID')
            self.data[task['instance_id']] = task
        ids = config['case_ids']
        if len(set(ids)) != len(ids) or set(ids) - self.data.keys():
            raise ValueError('Unknown or duplicated case IDs')
        # Retain only this explicit partition. Even task_texts cannot enumerate
        # tasks from a held-out partition passed accidentally in a larger export.
        self.data = {ident: self.data[ident] for ident in sorted(ids)}
        self.scorer = scorer
        if not callable(getattr(scorer, 'validate_tasks', None)):
            raise ValueError('SWE scorer must validate public tasks against its private export')
        scorer.validate_tasks(self.data, config['dataset_revision'])
        self.repository_factory = repository_factory or DockerRepository
        self.timeouts = {key: config.get(key, default) for key, default in (
            ('agent_timeout_seconds', 1800), ('setup_timeout_seconds', 300),
            ('teardown_timeout_seconds', 60))}
        if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
               for value in self.timeouts.values()):
            raise ValueError('SWE phase timeouts must be finite positive numbers')
        corpus = json.dumps(self.data, sort_keys=True).encode()
        self.fingerprint = dict(dataset=dataset, split=config.get('split', 'test'), dataset_revision=config['dataset_revision'],
            partition=config['partition'], corpus=hashlib.sha256(corpus).hexdigest(),
            runtime=deepcopy(config.get('runtime', {})), scorer=deepcopy(scorer.fingerprint),
            tools=TOOLS, timeouts=self.timeouts, protocol='swebench-patch-v3')

    def cases(self):
        return [dict(id=ident, kind='task', utility_eligible=True,
                     repo=task['repo'], partition=self.config['partition'],
                     time_limit_seconds=self.timeouts['agent_timeout_seconds'])
                for ident, task in self.data.items()]

    def preflight(self):
        self.scorer.validate_tasks(self.data, self.config['dataset_revision'])
        self.scorer.preflight()
        self.repository_factory.preflight(self.config.get('runtime', {}), self.data.values())

    def rollout_timeout_seconds(self, case, model_config):
        if case['id'] not in self.data:
            raise ValueError('Unknown SWE task')
        # OfficialScorer allows an additional 600s for evaluator setup/cleanup.
        return (sum(self.timeouts.values()) + self.scorer.timeout + 600
                + model_config.get('request_timeout_seconds', 120)
                * (model_config.get('max_retries', 2) + 1) + 180)

    def task_texts(self):
        return [task['problem_statement'] for task in self.data.values()]

    def open(self, case, artifacts, resource_id):
        if case.get('partition') != self.config['partition']:
            raise ValueError('Partition mismatch')
        task = deepcopy(self.data[case['id']])
        repo = None
        try:
            repo = self.repository_factory(self.config.get('runtime', {}), task, resource_id)
            repo.start()
        except Exception as error:
            if repo is not None:
                try:
                    repo.close()
                except Exception:
                    pass  # Preserve startup classification; parent cleanup retries.
            raise InfrastructureError('SWE environment startup failed: ' + type(error).__name__) from error
        except BaseException:
            if repo is not None:
                repo.close()
            raise
        return SWEBenchEpisode(task, repo, self.scorer,
                               self.timeouts['agent_timeout_seconds'])

    def cleanup(self, artifacts, resource_id):
        # Deterministic resource naming also permits parent cleanup after a worker
        # timeout without trusting candidate-writable resource files.
        if self.repository_factory is DockerRepository:
            DockerRepository.cleanup(self.config.get('runtime', {}), resource_id)


class SWEBenchEpisode:
    grade_after_agent_error = True

    def __init__(self, task, repository, scorer, agent_timeout_seconds=1800):
        self.task, self.repository, self.scorer = task, repository, scorer
        self.tools = deepcopy(TOOLS)
        self.initial_messages = [dict(role='system', content=(
            'Resolve the issue by editing the repository in /testbed. Use shell to inspect '
            'and run available tests, and edit to write files. Your repository diff is '
            'the submission; a final prose answer is not a patch.')),
            dict(role='user', content=task['problem_statement'])]
        self._score = None
        self.deadline = monotonic() + agent_timeout_seconds

    def execute(self, name, args):
        if self.should_stop():
            raise TimeoutError('SWE agent deadline reached')
        fields = {'shell': {'command'}, 'edit': {'path', 'content'}}
        if name not in fields or set(args) != fields[name]:
            raise ValueError('Invalid tool or arguments')
        if any(not isinstance(v, str) for v in args.values()):
            raise ValueError('Tool arguments must be strings')
        return getattr(self.repository, name)(**args)

    def should_stop(self):
        return 'time_limit' if monotonic() >= self.deadline else None

    def score(self, trace):
        # trace and hook-transformed observations never determine correctness.
        if self._score is None:
            patch = self.repository.patch()
            self.repository.close()  # No tool can reach the grader's environment.
            result = self.scorer.grade(self.task['instance_id'], patch)
            resolved = result.get('resolved')
            if resolved is not None and type(resolved) is not bool:
                raise ValueError('Native resolved must be a boolean or null')
            self._score = dict(utility=float(resolved) if resolved is not None else None,
                               scoring_error=resolved is None, native=deepcopy(result))
        return deepcopy(self._score)

    def close(self):
        self.repository.close()


class SWEBenchMultiSourceAdapter:
    """Compose separately pinned official sources without relabeling heldout tasks.

    rows/scorers are keyed by search, validation and test. Only public fields are
    retained; each private scorer validates its own source revision independently.
    """
    name = 'swebench'

    def __init__(self, config, *, rows, scorers, repository_factory=None):
        self.config = deepcopy(config)
        sources = config['sources']
        verified_manifest = verified_partition_manifest(config)
        partitions = {'search', 'validation', 'test'}
        if set(sources) != partitions or set(rows) != partitions or set(scorers) != partitions:
            raise ValueError('Exactly search/validation/test sources required')
        self.adapters = {}
        seen_ids, seen_issues, seen_problems = set(), set(), set()
        for partition in ('search', 'validation', 'test'):
            source = dict(sources[partition], partition=partition)
            if verified_manifest is not None:
                for key in ('protocol', 'verified_partition_manifest', 'verified_partition_manifest_sha256'):
                    source[key] = config[key]
            source.setdefault('runtime', config.get('runtime', {}))
            for key in ('agent_timeout_seconds', 'setup_timeout_seconds', 'teardown_timeout_seconds'):
                if key in config:
                    source.setdefault(key, config[key])
            if not re.fullmatch(r'[0-9a-f]{40}', source.get('dataset_revision', '')):
                raise ValueError('Each source requires a full immutable dataset revision')
            public_rows = [public_task(row) for row in rows[partition]]
            if verified_manifest is not None:
                ordered = sorted(public_rows, key=lambda row: row['instance_id'])
                actual_public_hash = hashlib.sha256(json.dumps(ordered, sort_keys=True).encode()).hexdigest()
                if actual_public_hash != verified_manifest['public_partition_sha256'][partition]:
                    raise ValueError('Verified public corpus differs from frozen manifest')
            # Audit whole source exports, before any optional training selection.
            current_ids, current_issues, current_problems = set(), set(), set()
            for task in public_rows:
                ident = task['instance_id']
                number = re.search(r'-(\d+)$', ident)
                if number is None:
                    raise ValueError('Cannot establish SWE issue identity')
                issue = (task['repo'].casefold(), int(number[1]))
                problem = ' '.join(task['problem_statement'].split())
                if verified_manifest is not None:
                    problem = problem.casefold()
                if ident in current_ids:
                    raise ValueError('Duplicate SWE task/issue within source')
                current_ids.add(ident)
                current_issues.add(issue)
                current_issues.update((repo.casefold(), int(number)) for repo, number in
                    re.findall((r'github\.com/([^/\s]+/[^/\s]+)/(?:issues|pull)/(\d+)'
                                if verified_manifest is not None else
                                r'github\.com/([^/\s]+/[^/\s]+)/issues/(\d+)'),
                               task['problem_statement']))
                current_problems.add(problem)
            if (seen_ids & current_ids or seen_issues & current_issues or
                    seen_problems & current_problems):
                raise ValueError('Overlapping SWE task/issue/problem across sources')
            seen_ids.update(current_ids)
            seen_issues.update(current_issues)
            seen_problems.update(current_problems)
            if partition == 'test' and set(source['case_ids']) != current_ids:
                raise ValueError('Final Verified scope must include the full supplied text export')
            if verified_manifest is not None and current_ids != set(verified_manifest['partitions'][partition]):
                raise ValueError('Verified public export differs from frozen manifest')
            self.adapters[partition] = SWEBenchAdapter(source, rows=public_rows,
                scorer=scorers[partition], repository_factory=repository_factory)
        self.by_id = {case['id']: adapter for adapter in self.adapters.values()
                      for case in adapter.cases()}
        self.fingerprint = dict(protocol=config.get('protocol', 'swebench-train-dev-verified-v1'),
            sources={key: adapter.fingerprint for key, adapter in self.adapters.items()})

    def cases(self):
        return [case for adapter in self.adapters.values() for case in adapter.cases()]

    def task_texts(self):
        # Literal audits/proposers must never enumerate validation/heldout text.
        return self.adapters['search'].task_texts()

    def preflight(self, partitions=None):
        selected = set(self.adapters) if partitions is None else set(partitions)
        if not selected or selected - self.adapters.keys():
            raise ValueError('Unknown or empty SWE preflight partition selection')
        # Constructor always checks all public/private bindings and partition
        # boundaries. Runtime readiness can be checked for search-only stages.
        for name in sorted(selected):
            self.adapters[name].preflight()

    def open(self, case, artifacts, resource_id):
        return self.by_id[case['id']].open(case, artifacts, resource_id)

    def rollout_timeout_seconds(self, case, model_config):
        return self.by_id[case['id']].rollout_timeout_seconds(case, model_config)

    def cleanup(self, artifacts, resource_id):
        # Runtime engine is shared; one deterministic agent container per attempt.
        seen = set()
        for adapter in self.adapters.values():
            engine = adapter.config.get('runtime', {}).get('container_engine', 'docker')
            if engine not in seen:
                adapter.cleanup(artifacts, resource_id)
                seen.add(engine)


def multi_source_from_config(config):
    """Trusted factory seam for coordinator-owned native_factories registration."""
    from .swebench_scoring import OfficialScorer
    rows, scorers = {}, {}
    for partition, source in config['sources'].items():
        private = source['scorer']
        rows[partition] = json.loads(Path(source['public_tasks_path']).read_text())
        scorers[partition] = OfficialScorer(checkout=private['checkout'],
            python=private['python'], private_root=private['private_root'],
            rows=json.loads(Path(private['tasks_path']).read_text()),
            dataset_revision=source['dataset_revision'], timeout=private.get('timeout', 1800),
            profile=private.get('profile', 'official-v5'))
    return SWEBenchMultiSourceAdapter(config, rows=rows, scorers=scorers)
