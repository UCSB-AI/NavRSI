"""Audit pinned official v5 task-package coverage for original train tasks.

Runs on compute, retains acquired grading assets privately, never substitutes
another split or fabricates scripts when official assets are missing.
Missing v5 packages establish package coverage only, not whether a task can be
provisioned by a legacy evaluator or by a separately constructed environment.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

REPOSITORY = 'https://github.com/SWE-bench/swe-bench-tasks.git'
REVISION = '3d07b464b7b311a0cbfb5ed5b2d8a3b96f84a33d'


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--original-rows', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--existing-checkout', type=Path, help='Reuse an already acquired exact official revision')
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = json.loads(args.original_rows.read_text())
    ids = sorted(row['instance_id'] for row in rows)[:3]
    identity = dict(repository=REPOSITORY, revision=REVISION, case_ids=ids,
        selection='first three lexicographic original official train IDs; no outcomes',
        original_rows_sha256=hashlib.sha256(args.original_rows.read_bytes()).hexdigest())
    (args.output/'identity.json').write_text(json.dumps(identity, indent=2)+'\n')
    checkout = args.existing_checkout or args.output/'official-tasks'
    if args.existing_checkout is None:
        with (args.output/'provision.log').open('w') as log:
            subprocess.run(['git','clone','--filter=blob:none','--no-checkout',REPOSITORY,str(checkout)],
                           stdout=log, stderr=log, check=True)
            subprocess.run(['git','-C',str(checkout),'sparse-checkout','set',
                            *['tasks/'+ident for ident in ids]], stdout=log, stderr=log, check=True)
            subprocess.run(['git','-C',str(checkout),'checkout','--detach',REVISION],
                           stdout=log, stderr=log, check=True)
    actual = subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()
    dirty = subprocess.check_output(['git','-C',str(checkout),'status','--porcelain'],text=True).strip()
    if actual != REVISION or dirty:
        raise ValueError('Official task assets must be clean at exact pinned revision')
    files = subprocess.check_output(['git','-C',str(checkout),'ls-tree','-r','--name-only',REVISION], text=True).splitlines()
    available = {f.split('/')[1] for f in files if f.startswith('tasks/')}
    missing = sorted(set(ids)-available)
    summary = dict(**identity, allocation=os.environ['SLURM_JOB_ID'],
        official_config=subprocess.check_output(['git','-C',str(checkout),'show',REVISION+':sweb.yaml'],text=True), missing_official_train_ids=missing,
        all_original_train_count=len(rows), all_missing_train_count=len({row['instance_id'] for row in rows}-available),
        status='blocked_missing_v5_task_packages' if missing else 'assets_available_identity_audit_pending',
        audit_scope='Pinned v5 task repository coverage; not an audit of all historical environment-generation paths',
        original_version_present_count=sum(bool(row.get('version')) for row in rows),
        original_fail_to_pass_present_count=sum(bool(row.get('FAIL_TO_PASS')) for row in rows),
        native_score_acceptance=False, no_model_calls=True)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary))
    if missing:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
