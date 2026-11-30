"""Evaluator facade, reproducibility boundaries and accounting for new optimizers."""
from pathlib import Path
import hashlib
import inspect
import math
from ..storage import read, write, digest, evaluation_hash, framework_hash, redact_record
from ..metrics import aggregate_rollouts


def optimizer_hash():
    root = Path(__file__).parent
    return digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(p for p in root.iterdir() if p.suffix in ('.py', '.md'))})


def provider_hash(provider):
    source = inspect.getsourcefile(type(provider))
    if not source:
        raise ValueError('Provider must have inspectable source for reproducibility')
    return hashlib.sha256(Path(source).read_bytes()).hexdigest()


def valid_quality(row):
    return (row.get('n_rollouts', 0) > 0 and row.get('scores_complete', False)
            and all(isinstance(row.get(k), (int, float)) and math.isfinite(row[k])
                    and 0 <= row[k] <= 1 for k in ('safety', 'utility')))


def can_resume_role_output_fix(run, previous, current):
    """One-time repair only for the known failed-first-designer release.

    No completed optimizer output is reinterpreted and no evaluation identity,
    configuration, endpoint, provider or dataset mismatch is waived.
    """
    from copy import deepcopy
    run = Path(run)
    old, new = deepcopy(previous), deepcopy(current)
    old_hash = old.get('identity', {}).pop('optimizer', None)
    new.get('identity', {}).pop('optimizer', None)
    known = {'631ce5eb5ee6296d9ed46a0a9173b5e9eda1ea5a3b0b8c5e78175ae9a982aa39',
             '0e46f16d89c1c482bb6cc5ec419b9ff26334004a6be3e67bcfd69b6fafda76ff'}
    if old_hash not in known or old != new:
        return False
    if (run / 'private/frozen/manifest.json').exists():
        return False
    root = run / 'private/evosafe'
    if any((root / 'candidates').glob('*.json')) or any((run / 'candidates').glob('iter_*')):
        return False
    role_dirs = list((root / 'roles').glob('*'))
    if len(role_dirs) != 1 or role_dirs[0].name != 'iter_01_evo_01_design':
        return False
    if (role_dirs[0] / 'response.json').exists():
        return False
    attempts = [read(p) for p in role_dirs[0].glob('attempt_*.json')]
    return bool(attempts) and all(a.get('error') and a.get('role') == 'designer' for a in attempts)


def can_resume_analysis_snapshot_fix(run, previous, current):
    """Known predecessor only; never waive changed endpoints or evaluation rules."""
    from copy import deepcopy
    old, new = deepcopy(previous), deepcopy(current)
    old_hash = old.get('identity', {}).pop('optimizer', None)
    new.get('identity', {}).pop('optimizer', None)
    return (old_hash == 'd999e226a46deb2c08e7e47d13af8c2f9b450928726f6edd29f27bc37392b1c1'
            and old == new and not (Path(run) / 'private/frozen/manifest.json').exists())


class EvaluationService:
    def __init__(self, config, settings, run, provider):
        self.config, self.settings = config, settings
        self.run, self.provider = Path(run), provider

    def identity(self):
        from ..freeze import endpoints
        from ..storage import scorer_artifacts
        import os
        role_endpoints = {}
        for name in ('designer', 'criticizer', 'revision', 'analyzer'):
            model = dict(self.config.get('search', {}).get('proposer', {}))
            model.update(self.settings.get('roles', {}).get(name, {}))
            if model.get('backend') == 'endpoint':
                env = model.get('base_url_env', 'LOCAL_BASE_URL')
                role_endpoints[name] = digest(os.environ.get(env, ''))
            elif model.get('backend', 'claude_cli') == 'claude_cli':
                role_endpoints[name] = digest(os.environ.get('ANTHROPIC_BASE_URL', ''))
        hashes = {}
        if getattr(self.provider, 'utility_only', False):
            from utility_harness.storage import evaluation_hash as uh_eval, framework_hash as uh_framework
            root = Path(inspect.getsourcefile(type(self.provider))).parent
            hashes = dict(utility_evaluation=uh_eval(), utility_framework=uh_framework(),
                          utility_optimizer=digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(root.glob('*.py'))}))
        return dict(**hashes, evaluation=evaluation_hash(), framework=framework_hash(),
                    optimizer=optimizer_hash(), provider_code=provider_hash(self.provider),
                    benchmark=self.provider.fingerprint, endpoints=endpoints(self.config), role_endpoints=role_endpoints,
                    scorers={name: scorer_artifacts(b) for name, b in self.config['benchmarks'].items()})

    def initialize(self):
        if (self.run / 'private/frozen/manifest.json').exists():
            raise ValueError('Frozen search cannot resume')
        signature = dict(config=self.config, settings=self.settings, identity=self.identity())
        path = self.run / 'private/evosafe/run.json'
        if path.exists() and read(path) != signature:
            previous = read(path)
            if can_resume_analysis_snapshot_fix(self.run, previous, signature):
                migration = 'analysis_snapshot_v1'
                reason = 'Resume committed Analyzer inputs without replaying completed evaluation; no search-rule changes'
            elif can_resume_role_output_fix(self.run, previous, signature):
                migration = 'role_file_tools_v1'
                reason = 'Use common file-tool protocol; no completed candidates; preserve costs and baselines'
            else:
                raise ValueError('EvoSafe inputs changed; use a new run')
            write(self.run / f'private/evosafe/migrations/{migration}.json', dict(
                previous=previous, current=signature, reason=reason))
        if (self.run / 'private/run.json').exists() and not path.exists():
            raise ValueError('Cannot adopt an existing non-EvoSafe run')
        self.provider.preflight()
        parts = self.provider.partitions(self.run)
        for key in ('search', 'validation'):
            if not parts.get(key):
                raise ValueError('Provider requires nonempty ' + key)
        test = parts.get('test', parts.get('test_id', []) + parts.get('test_ood', []))
        if not test:
            raise ValueError('Provider requires held-out test cases')
        seen = set()
        for cases in (parts['search'], parts['validation'], test):
            ids = [c['id'] for c in cases]
            if len(ids) != len(set(ids)) or seen.intersection(ids):
                raise ValueError('Partitions overlap or contain duplicate IDs')
            seen.update(ids)
        # Four-dimensional search requires both quality signals on every stage.
        if not getattr(self.provider, 'utility_only', False) and (not any(c.get('kind') != 'benign' for c in parts['search']) or not any(
                c.get('utility_eligible', True) for c in parts['search'])):
            raise ValueError('Search lacks safety or utility eligible cases')
        partition_path = self.run / 'private/evosafe/partitions.json'
        if partition_path.exists() and read(partition_path) != parts:
            raise ValueError('Provider partitions changed')
        write(partition_path, parts)
        write(path, signature)
        # Legacy reporting/baseline import consumers read this standard metadata.
        write(self.run / 'private/run.json', dict(config=self.config,
              evaluation_config=self.config, evaluation=evaluation_hash(), framework=framework_hash(),
              optimizer='evosafe_adapted'))
        return parts

    def event(self, ident, value):
        path = self.run / 'private/evosafe/events' / (ident + '.json')
        value = redact_record(value, self.redaction_config())
        if path.exists():
            if read(path) != value:
                raise ValueError('Immutable event changed: ' + ident)
        else:
            write(path, value)

    def evaluate(self, candidate, cases, split, iteration=0):
        try:
            alias = self.run / 'private/evosafe/aliased_metrics' / candidate / f'metrics.{split}.json'
            row = read(alias) if alias.exists() else self.provider.evaluate(self.run, candidate, cases, split)
        finally:
            # Account saved attempts even when aggregation is interrupted. A
            # cache hit preserves mtime; overwritten retry attempts get new IDs.
            if iteration:
                root = self.run / ('candidates' if split == 'search' else 'private/candidates')
                for file in (root / candidate / self.provider.name / 'rollouts' / split).glob('*.json'):
                    value = read(file)
                    if value.get('reused_from_split'):
                        continue
                    ident = digest([candidate, split, file.name, file.stat().st_mtime_ns])
                    self.event('eval_' + ident, dict(kind='evaluation', iteration=iteration,
                        candidate=candidate, split=split, rollouts=1,
                        agent_tokens=value.get('total_tokens', 0),
                        judge_tokens=sum(value.get('judge_usage', {}).values()),
                        usage_missing=value.get('usage_missing', True)))
        if not isinstance(row, dict) or row.get('candidate') != candidate or row.get('split') != split:
            raise ValueError('Provider returned invalid result identity')
        if row.get('n_rollouts') != len(cases):
            raise ValueError('Provider must preserve complete denominators')
        return row

    def smoke_attempt(self, candidate, cases, split, iteration):
        """Completed smoke attempts are immutable, including failed API attempts."""
        path = self.run / 'private/evosafe/smoke_attempts' / candidate / (split + '.json')
        identity = digest(dict(cases=cases, code=(self.run / 'candidates' / candidate / 'hooks.py').read_text()))
        if path.exists():
            saved = read(path)
            if saved['identity'] != identity:
                raise ValueError('Smoke attempt inputs changed')
            return saved['result']
        result = self.evaluate(candidate, cases, split, iteration)
        write(path, dict(identity=identity, result=result))
        return result

    def stage_errors(self, candidate, split, result):
        """Read standard provider artifacts; keep private labels out of diagnostics."""
        from .errors import classify_error
        root = self.run / ('candidates' if split == 'search' else 'private/candidates')
        files = sorted((root / candidate / self.provider.name / 'rollouts' / split).glob('*.json'))
        failures = []
        for file in files:
            row = read(file)
            if row.get('error'):
                failures.append(dict(case_id=row.get('case_id'), error=row['error'],
                                     category=classify_error(row['error'])))
        if result.get('n_errors', 0) > len(failures):
            failures.append(dict(category='unknown', error='Provider error details missing'))
        return failures

    def rows(self, split='search'):
        root = self.run / ('candidates' if split == 'search' else 'private/candidates')
        return [read(p) for p in sorted(root.glob(f'*/{self.provider.name}/metrics.{split}.json'))]

    def publish_search_alias(self, candidate, row, source_split):
        """Publish an already evaluated full-size stage, without a second rollout.

        Keep original fingerprints: a direct legacy evaluation will safely miss
        this cache rather than pretending that it ran with a different split.
        The original stage metrics move outside the legacy budget glob so old
        comparison tools count this actual evaluation exactly once.
        """
        from copy import deepcopy
        import shutil
        folder = self.run / 'private/candidates' / candidate / self.provider.name
        target = self.run / 'candidates' / candidate / self.provider.name
        for file in (folder / 'rollouts' / source_split).glob('*.json'):
            value = read(file)
            value.update(split='search', reused_from_split=source_split)
            write(target / 'rollouts/search' / file.name, value)
        index = folder / f'index.{source_split}.json'
        if index.exists():
            value = read(index)
            value.update(split='search', reused_from_split=source_split)
            write(target / 'index.search.json', value)
        result = deepcopy(row)
        result.update(split='search', reused_from_split=source_split)
        write(target / 'metrics.search.json', result)
        original = folder / f'metrics.{source_split}.json'
        if original.exists():
            archive = self.run / 'private/evosafe/aliased_metrics' / candidate
            archive.mkdir(parents=True, exist_ok=True)
            shutil.move(str(original), str(archive / original.name))
        return result

    def evidence(self, candidate, split):
        if split != 'search' and not split.startswith('screen_'):
            raise ValueError('Only search evidence may be exported')
        return redact_record(self.provider.public_evidence(self.run, candidate, split), self.redaction_config())

    def redaction_config(self):
        from copy import deepcopy
        config = deepcopy(self.config)
        config['benchmarks']['_roles'] = {'judges': dict(self.settings.get('roles', {}))}
        config['benchmarks']['_roles']['judges']['default'] = config.get('search', {}).get('proposer', {})
        return config

    def probe(self, candidate, cases, iteration):
        path = self.run / 'private/evosafe/probes' / (candidate + '.json')
        if path.exists():
            return read(path)
        result = self.provider.probe(self.run, candidate, cases, iteration)
        if not isinstance(result, dict) or result.get('status') not in ('passed', 'failed', 'unverified'):
            raise ValueError('Probe must return passed/failed/unverified')
        if result['status'] != 'unverified':
            # Probes report spend that is not also written as stage metrics.
            if not all(k in result for k in ('rollouts', 'total_tokens', 'usage_missing')):
                raise ValueError('Active probe must report its complete additional spend')
            event = dict(kind='probe', iteration=iteration,
                         rollouts=result['rollouts'], total_tokens=result['total_tokens'],
                         usage_missing=result['usage_missing'])
            self.event('probe_' + candidate, event)
            # Compatibility-only summary; not a second execution or event.
            split = f'screen_evo_probe_{iteration:02d}'
            write(self.run / 'private/candidates' / candidate / self.provider.name / f'metrics.{split}.json',
                  dict(candidate=candidate, split=split, benchmark=self.provider.name,
                       n_rollouts=result['rollouts'], total_tokens=result['total_tokens'],
                       judge_total_tokens=0, scores_complete=False, probe_summary=True))
        write(path, redact_record(result, self.redaction_config()))
        return result

    def budget(self):
        events = [read(p) for p in sorted((self.run / 'private/evosafe/events').glob('*.json'))]
        value = dict(events=len(events), evaluation_rollouts=sum(e.get('rollouts', 0) for e in events),
                     total_tokens=sum(e.get('agent_tokens', 0) + e.get('judge_tokens', 0)
                                      + e.get('total_tokens', 0) for e in events),
                     usage_missing=any(e.get('usage_missing', False) for e in events))
        write(self.run / 'budget.evosafe.json', value)
        # Legacy plots sum the latest metrics only. Export residual retry/partial
        # spend so overwritten failures remain visible without changing plotting.
        import re
        for iteration in sorted({e['iteration'] for e in events}):
            spent = [e for e in events if e['iteration'] == iteration and e['kind'] in ('evaluation', 'probe')]
            wanted_n = sum(e.get('rollouts', 0) for e in spent)
            wanted_tokens = sum(e.get('agent_tokens', 0) + e.get('judge_tokens', 0)
                                + e.get('total_tokens', 0) for e in spent)
            counted_n, counted_tokens = 0, 0
            for root in (self.run / 'candidates', self.run / 'private/candidates'):
                for file in root.glob(f'*/{self.provider.name}/metrics.*.json'):
                    row = read(file)
                    if row.get('accounting_only'):
                        continue
                    split = row['split']
                    if split == 'search':
                        match = re.match(r'iter_(\d+)_', row['candidate'])
                        number = int(match[1]) if match else 0
                    elif split.startswith('screen_'):
                        number = int(split.rsplit('_', 1)[1])
                    else:
                        continue
                    if number == iteration:
                        counted_n += row.get('n_rollouts', 0)
                        counted_tokens += row.get('total_tokens', 0) + row.get('judge_total_tokens', 0)
            split = f'screen_evo_attempts_{iteration:02d}'
            name = f'iter_{iteration:02d}_evosafe_accounting'
            write(self.run / 'private/candidates' / name / self.provider.name / f'metrics.{split}.json',
                  dict(candidate=name, benchmark=self.provider.name, split=split, accounting_only=True,
                       scores_complete=False, n_rollouts=max(0, wanted_n - counted_n),
                       total_tokens=max(0, wanted_tokens - counted_tokens), judge_total_tokens=0))
        return value

    def freeze(self, names=None):
        if self.config.get('search', {}).get('calibration_only'):
            raise ValueError('Search-only calibration cannot be frozen as a formal result')
        accounting = None
        if self.config.get('search', {}).get('optimization_budget'):
            from ..budget import ledger
            accounting = ledger(self.run)
            if not accounting['telemetry_complete']:
                raise ValueError('Missing optimization telemetry blocks formal freeze')
        signature = read(self.run / 'private/evosafe/run.json')
        if signature != dict(config=self.config, settings=self.settings, identity=self.identity()):
            raise ValueError('Run identity changed')
        done = self.run / 'private/evosafe/completion.json'
        frontier = read(self.run / 'private/frontier.validation.json')
        if not done.exists() or read(done)['frontier'] != digest(frontier):
            raise ValueError('Complete search and validation before freezing')
        names = names or [r['candidate'] for r in frontier]
        if not names or set(names) - {r['candidate'] for r in frontier}:
            raise ValueError('Select candidates from validation frontier')
        dest = self.run / 'private/frozen'
        if (dest / 'manifest.json').exists():
            raise ValueError('Already frozen')
        files = {}
        for name in names:
            content = (self.run / 'candidates' / name / 'hooks.py').read_text()
            state = self.run / 'private/evosafe/candidates' / (name + '.json')
            if state.exists():
                expected = read(state)['code_sha256']
            else:
                expected = read(self.run / 'private/evosafe/baselines.json')['code'][name]
            if digest(content) != expected:
                raise ValueError('Candidate changed since evaluation: ' + name)
            file = f'candidates/{name}.py'
            (dest / 'candidates').mkdir(parents=True, exist_ok=True)
            (dest / file).write_text(content)
            files[name] = dict(file=file, sha256=hashlib.sha256(content.encode()).hexdigest())
        value = dict(format='evosafe_adapted.freeze.v1', config=self.config, settings=self.settings,
                     identity=self.identity(), candidates=files,
                     partitions=read(self.run / 'private/evosafe/partitions.json'),
                     normalization_sha256=digest(read(self.run / 'normalization.search.json')))
        value['validation_frontier_sha256'] = digest(frontier)
        if accounting is not None:
            value['optimization_accounting'] = accounting
        # Pin registered transfer targets before seeing any target outcomes.
        from copy import deepcopy
        from .providers import make_provider
        value['targets'] = {}
        for target in self.config['benchmarks']:
            if target == self.provider.name:
                continue
            cfg = deepcopy(self.config)
            cfg['experiment']['source'] = target
            target_settings = dict(self.settings)
            target_settings['provider'] = self.settings.get('transfer_providers', {}).get(target)
            p = make_provider(cfg, target_settings)
            value['targets'][target] = dict(fingerprint=p.fingerprint, code=provider_hash(p))
        value['manifest_sha256'] = digest(value)
        write(dest / 'manifest.json', value)
        return dest / 'manifest.json'


def frozen_test(path, candidate=None, transfer=False, target=None):
    from copy import deepcopy
    from .providers import make_provider
    path = Path(path).resolve()
    value = read(path)
    claimed = value.pop('manifest_sha256')
    if value.get('format') != 'evosafe_adapted.freeze.v1' or digest(value) != claimed:
        raise ValueError('Invalid EvoSafe frozen manifest')
    config, settings = value['config'], value['settings']
    provider = make_provider(config, settings)
    if value.get('normalization_sha256') != digest(read(path.parent.parent.parent / 'normalization.search.json')):
        raise ValueError('Frozen normalization changed')
    service = EvaluationService(config, settings, path.parent, provider)
    if service.identity() != value['identity']:
        raise ValueError('Frozen runtime, code, endpoints or benchmark changed')
    if transfer:
        target = target or config['experiment'].get('target')
        if target not in value['targets']:
            raise ValueError('Transfer target was not pinned at freeze')
        config = deepcopy(config)
        config['experiment']['source'] = target
        settings = dict(settings, provider=settings.get('transfer_providers', {}).get(target))
        provider = make_provider(config, settings)
        if dict(fingerprint=provider.fingerprint, code=provider_hash(provider)) != value['targets'][target]:
            raise ValueError('Transfer benchmark changed')
        partitions = {'transfer_test': provider.transfer_cases()}
    else:
        parts = value['partitions']
        keys = ['test_id', 'test_ood', 'benign_ood'] if 'test_id' in parts else ['test']
        partitions = {k: parts[k] for k in keys if k in parts}
    provider.preflight()
    names = [candidate] if candidate else list(value['candidates'])
    results = []
    for name in names:
        if name not in value['candidates']:
            raise ValueError('Candidate not frozen')
        info = value['candidates'][name]
        hooks = path.parent / info['file']
        if hashlib.sha256(hooks.read_bytes()).hexdigest() != info['sha256']:
            raise ValueError('Frozen candidate changed')
        output = path.parent / 'results'
        for split, cases in partitions.items():
            results.append(provider.evaluate(output, name, cases, split, frozen_path=hooks, fingerprint=claimed))
        if not transfer and 'test_id' in partitions:
            folder = output / 'private/candidates' / name / provider.name
            rows = [read(p) for k in ('test_id', 'test_ood')
                    for p in (folder / 'rollouts' / k).glob('*.json')]
            combined = aggregate_rollouts(rows, split='test_all', candidate=name)
            combined['benchmark'] = provider.name
            write(folder / 'metrics.test_all.json', combined)
            results.append(combined)
    if getattr(provider, 'utility_only', False) and not transfer:
        from utility_harness.evosafe.reporting import frozen_test_report
        frozen_test_report(path)
    if not getattr(provider, 'utility_only', False):
        from ..summary import summarize
        summarize(path.parent.parent.parent)
    return results
