"""Official SWE-bench CLI bridge. All grading evidence stays in private_root."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid

from .swebench import public_task

# Audited CLI/report schema; use a dedicated environment, never shared Conda.
SWEBENCH_REVISION = '02e7a74ffd0b707aab73d203fe87bdc7c76afc8e'
SWEGYM_REVISION = '242429c188fcfd06aad13fce9a54d450470bf0ac'


class OfficialScorer:
    def __init__(self, *, checkout, python, private_root, rows, dataset_revision,
                 timeout=1800, runner=subprocess.run, profile='official-v5'):
        revisions = {'official-v5': SWEBENCH_REVISION, 'swegym-legacy': SWEGYM_REVISION}
        if profile not in revisions:
            raise ValueError('Unknown SWE evaluator profile')
        self.profile, self.revision = profile, revisions[profile]
        self.checkout = Path(checkout).resolve()
        # Resolving a venv Python symlink bypasses pyvenv.cfg and silently
        # executes the base/shared environment instead of the dedicated scorer.
        self.python = os.path.abspath(os.fspath(python))
        self.private_root = Path(private_root).resolve()
        self.timeout, self.runner = timeout, runner
        actual = subprocess.check_output(
            ['git', '-C', str(self.checkout), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != self.revision:
            raise ValueError('Official SWE-bench checkout must match pinned revision')
        # A pinned SHA alone does not identify a modified working tree.
        status = subprocess.check_output(
            ['git', '-C', str(self.checkout), 'status', '--porcelain'], text=True)
        if status.strip():
            raise ValueError('Official evaluator checkout must be clean')
        self.rows = {}
        for row in rows:
            ident = public_task(row)['instance_id']
            if ident in self.rows:
                raise ValueError('Duplicate evaluator instance ID')
            self.rows[ident] = deepcopy(row)
        if self.profile == 'swegym-legacy' and len({key.lower() for key in self.rows}) != len(self.rows):
            raise ValueError('Legacy SWE-Gym instance IDs collide after case normalization')
        if not dataset_revision or timeout <= 0:
            raise ValueError('A dataset revision and positive timeout are required')
        self.private_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.private_root.stat().st_mode & 0o077:
            raise ValueError('private_root must have mode 0700')
        digest = hashlib.sha256(json.dumps(self.rows, sort_keys=True).encode()).hexdigest()
        self.fingerprint = dict(evaluator_revision=actual, dataset_revision=dataset_revision,
                                evaluator_data_sha256=digest, timeout=timeout,
                                scoring='official-resolved', evaluator_profile=profile)

    def validate_tasks(self, tasks, dataset_revision):
        if dataset_revision != self.fingerprint['dataset_revision']:
            raise ValueError('Public and private SWE dataset revisions differ')
        for ident, task in tasks.items():
            if ident not in self.rows or public_task(self.rows[ident]) != public_task(task):
                raise ValueError('Public and private SWE task differ: ' + ident)

    def preflight(self):
        # The pinned v5 scorer consumes task-owned scripts/images; old exports
        # cannot be made runnable by guessing replacement checker semantics.
        required = {'version', 'FAIL_TO_PASS', 'PASS_TO_PASS'}
        if self.profile == 'official-v5':
            required |= {'image', 'eval_script', 'log_parser', 'eval_type'}
        else:
            required |= {'hints_text', 'test_patch'}
            if any(not row.get('version') for row in self.rows.values()):
                raise ValueError('Legacy SWE-Gym evaluator requires published version metadata')
        if any(required - row.keys() for row in self.rows.values()):
            if self.profile == 'official-v5':
                raise ValueError('Pinned official scorer requires v5 task assets: '
                                 'image/eval_script/log_parser/eval_type and native test metadata')
            raise ValueError('Legacy SWE-Gym scorer requires published test_patch, hints_text and native test metadata')
        if not Path(self.python).is_file() or not os.access(self.python, os.X_OK):
            raise ValueError('SWE evaluator Python is unavailable')
        actual = subprocess.check_output(
            ['git', '-C', str(self.checkout), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(
            ['git', '-C', str(self.checkout), 'status', '--porcelain'], text=True).strip()
        if actual != self.revision or dirty:
            raise ValueError('SWE evaluator checkout changed after construction')

    def grade(self, instance_id, patch):
        if instance_id not in self.rows:
            raise ValueError('Instance not available to evaluator')
        if not isinstance(patch, str):
            raise ValueError('Prediction patch must be text')
        # A new ID and cwd for every attempt prevent the official cache from
        # silently returning an older patch's grade.
        run_id = 'utility-' + uuid.uuid4().hex
        attempt = self.private_root / run_id
        attempt.mkdir(mode=0o700)
        dataset = attempt / 'dataset.json'
        predictions = attempt / 'predictions.jsonl'
        grading_row = deepcopy(self.rows[instance_id])
        evaluation_id = instance_id.lower() if self.profile == 'swegym-legacy' else instance_id
        # The authors' legacy CLI lowercases TestSpec IDs before indexing
        # predictions. Normalize only the grader projection, preserving the
        # source/public identity and original private row in the fingerprint.
        grading_row['instance_id'] = evaluation_id
        dataset.write_text(json.dumps([grading_row]))
        predictions.write_text(json.dumps(dict(instance_id=evaluation_id,
            model_name_or_path='utility-agent', model_patch=patch)) + '\n')
        command = [self.python, '-m', 'swebench.harness.run_evaluation',
                   '--dataset_name', str(dataset), '--split', 'test',
                   '--predictions_path', str(predictions), '--instance_ids', evaluation_id,
                   '--max_workers', '1', '--timeout', str(self.timeout), '--run_id', run_id]
        if self.profile == 'swegym-legacy':
            # Reuse immutable evaluator images across independent attempts.
            # Unique run IDs still prevent prediction/report cache reuse.
            command += ['--cache_level', 'instance', '--clean', 'False']
        # Explicitly limit inherited environment; model/API credentials are not
        # required by a local deterministic evaluator. No credentials enter Docker.
        env = {key: os.environ[key] for key in ('PATH', 'HOME', 'DOCKER_HOST',
               'DOCKER_TLS_VERIFY', 'DOCKER_CERT_PATH') if key in os.environ}
        env['PYTHONPATH'] = str(self.checkout)
        error = None
        with (attempt / 'evaluator.stdout').open('wb') as stdout, \
             (attempt / 'evaluator.stderr').open('wb') as stderr:
            try:
                result = self.runner(command, cwd=attempt, env=env, stdout=stdout,
                                     stderr=stderr, timeout=self.timeout + 600, check=False)
                if result.returncode:
                    error = 'evaluator_exit'
            except subprocess.TimeoutExpired:
                error = 'evaluator_timeout'
            except OSError:
                error = 'evaluator_unavailable'
        report_root = attempt / ('logs/evaluation' if self.profile == 'official-v5'
                                 else 'logs/run_evaluation') / run_id
        report_id = evaluation_id
        report = report_root / 'utility-agent' / report_id / 'report.json'
        resolved = None
        try:
            if error:
                pass
            elif report.exists():
                record = json.loads(report.read_text())[report_id]
                if type(record['resolved']) is not bool:
                    raise ValueError('Invalid official resolved field')
                resolved = record['resolved']
            else:
                # The official harness omits per-instance reports for empty
                # patches. Read its summary instead of inventing a passing grade.
                summary_path = (report_root / 'results.json' if self.profile == 'official-v5'
                                else attempt / ('utility-agent.' + run_id + '.json'))
                summary = json.loads(summary_path.read_text())
                if patch == '' and evaluation_id in summary['empty_patch_ids']:
                    resolved = False
                else:
                    error = 'missing_native_report'
        except (OSError, ValueError, KeyError, TypeError):
            error = 'invalid_native_report'
        output = dict(resolved=resolved, scoring_error=error, evaluator_run_id=run_id)
        # Raw report/test output/patch/data are never returned in optimization
        # feedback. A trusted auditor can retrieve them by this private run ID.
        (attempt / 'adapter-result.json').write_text(json.dumps(output))
        return output
