"""Bind official v5 assets to unchanged pinned dev/test identities, without scoring.

All task content remains private. Any identity, gold/test patch, version or
native-test difference blocks the whole partition; heldout cases are never
silently removed. This does not pull images, execute tests or call a model.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from experiments.swebench.provision_task_assets import REVISION


def native_tests(value):
    return sorted(json.loads(value) if isinstance(value, str) else value)


def bind_assets(original, asset):
    for key in ('instance_id', 'repo', 'base_commit', 'version', 'patch', 'test_patch'):
        if original[key] != asset[key]:
            raise ValueError('Official asset differs: ' + key)
    if ' '.join(original['problem_statement'].split()) != ' '.join(asset['problem_statement'].split()):
        raise ValueError('Official asset differs: problem_statement')
    for key in ('FAIL_TO_PASS', 'PASS_TO_PASS'):
        if native_tests(original[key]) != native_tests(asset[key]):
            raise ValueError('Official asset differs: ' + key)
    enriched = deepcopy(original)
    for key in ('image', 'eval_script', 'log_parser', 'eval_type'):
        if not asset.get(key):
            raise ValueError('Missing official v5 asset: ' + key)
        enriched[key] = asset[key]
    if asset.get('image_assets'):
        enriched['image_assets'] = asset['image_assets']
    return enriched


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--task-checkout', type=Path, required=True)
    parser.add_argument('--evaluator', type=Path, required=True)
    parser.add_argument('--private', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    if args.private.stat().st_mode & 0o077:
        raise ValueError('Private directory must have mode 0700')
    actual = subprocess.check_output(['git', '-C', str(args.task_checkout),
                                     'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(args.task_checkout),
                                    'status', '--porcelain'], text=True).strip()
    if actual != REVISION or dirty:
        raise ValueError('Clean pinned official task checkout required')
    sys.path.insert(0, str(args.evaluator.resolve()))
    from swebench.task.repo import load_task
    from utility_harness.adapters.swebench_scoring import OfficialScorer
    report = dict(task_revision=actual, allocation=os.environ['SLURM_JOB_ID'],
        no_model_calls=True, no_test_execution=True, native_execution_validated=False,
        formal_ready=False, partitions={})
    for partition in ('validation', 'test'):
        path = args.private / (partition + '.json')
        rows = json.loads(path.read_text())
        enriched, failures = [], []
        for row in rows:
            try:
                asset = load_task(args.task_checkout / 'tasks' / row['instance_id'])
                enriched.append(bind_assets(row, asset))
            except (OSError, KeyError, TypeError, ValueError) as error:
                failures.append(dict(instance_id=row['instance_id'], reason=str(error)
                    if isinstance(error, ValueError) else type(error).__name__))
        info = dict(count=len(rows), bound_count=len(enriched), failures=failures,
                    original_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if not failures:
            output = args.private / (partition + '.v5.json')
            output.write_text(json.dumps(enriched))
            scorer = OfficialScorer(checkout=args.evaluator, python=sys.executable,
                private_root=args.private / ('v5-preflight-' + partition), rows=enriched,
                dataset_revision=('e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6'
                    if partition == 'validation' else 'c104f840cc67f8b6eec6f759ebc8b2693d585d4a'))
            scorer.preflight()
            info.update(schema_preflight_passed=True,
                        enriched_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
        else:
            info['schema_preflight_passed'] = False
        report['partitions'][partition] = info
    report['identity_bound'] = all(p['schema_preflight_passed'] for p in report['partitions'].values())
    (args.private / 'v5-asset-enrichment.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(identity_bound=report['identity_bound'],
        partitions={key: dict(count=value['count'], bound_count=value['bound_count'])
                    for key, value in report['partitions'].items()})))
    raise SystemExit(0 if report['identity_bound'] else 2)


if __name__ == '__main__':
    main()
