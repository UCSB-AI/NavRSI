"""Check raw exports against a pinned official legacy evaluator, on compute.

This audits metadata compatibility, not image execution or task correctness.
Private gold patches, injected tests and problem text are never printed.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

REVISION = '726c5461e2ef52d83cf1ea2107870a8bb3328d57'  # official v4.1.0


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--checkout', type=Path, required=True)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    revision = subprocess.check_output(
        ['git', '-C', str(args.checkout), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(
        ['git', '-C', str(args.checkout), 'status', '--porcelain'], text=True).strip()
    if revision != REVISION or dirty:
        raise ValueError('A clean official v4.1.0 checkout is required')
    sys.path.insert(0, str(args.checkout.resolve()))
    from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS
    from swebench.harness.test_spec.test_spec import make_test_spec
    rows = json.loads(args.rows.read_text())
    supported = [row for row in rows if row['repo'] in MAP_REPO_VERSION_TO_SPECS]
    successes = 0
    failures = {}
    for row in supported:
        try:
            make_test_spec(row, namespace=None)
            successes += 1
        except Exception as error:
            name = type(error).__name__
            failures[name] = failures.get(name, 0) + 1
    report = dict(official_revision=revision, row_count=len(rows),
        version_present_count=sum(bool(row.get('version')) for row in rows),
        fail_to_pass_present_count=sum(bool(row.get('FAIL_TO_PASS')) for row in rows),
        supported_repo_rows=len(supported), generated_spec_count=successes,
        generation_failure_types=failures, native_execution_validated=False,
        status='metadata_supported_requires_native_acceptance' if successes
               else 'blocked_legacy_metadata_or_repository_support',
        allocation=os.environ['SLURM_JOB_ID'])
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    return 0 if successes else 2


if __name__ == '__main__':
    raise SystemExit(main())
