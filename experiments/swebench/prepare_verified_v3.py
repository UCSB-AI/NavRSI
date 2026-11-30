"""Freeze Verified-only partitions before outcomes; bind authorized v5 grading."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from experiments.swebench.enrich_v5_assets import bind_assets, native_tests
from experiments.swebench.provision_task_assets import REVISION
from experiments.swebench.verified_partition import partition
from utility_harness.adapters.swebench import PUBLIC_FIELDS, VERIFIED, VERIFIED_PARTITION_PROTOCOL

DATA_REVISION = 'c104f840cc67f8b6eec6f759ebc8b2693d585d4a'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--original-parquet', type=Path, required=True)
    parser.add_argument('--task-checkout', type=Path, required=True)
    parser.add_argument('--evaluator', type=Path, required=True)
    parser.add_argument('--private', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest-output', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    if args.manifest_output.exists():
        raise ValueError('Refusing to overwrite an already frozen split manifest')
    import pyarrow.parquet as pq
    actual = subprocess.check_output(['git', '-C', str(args.task_checkout), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(args.task_checkout), 'status', '--porcelain'], text=True).strip()
    if actual != REVISION or dirty:
        raise ValueError('Clean pinned official task checkout required')
    native = pq.read_table(args.original_parquet).to_pylist()
    if len(native) != 500 or len({row['instance_id'] for row in native}) != 500:
        raise ValueError('Exactly 500 original Verified rows required')
    # Splitter receives only public metadata; neither patches nor test outcomes.
    public = [{key: row[key] for key in PUBLIC_FIELDS} for row in native]
    partitions, groups = partition(public, seed=42)
    sys.path.insert(0, str(args.evaluator.resolve()))
    from swebench.task.repo import load_task
    enriched, differences = {}, []
    authorized_removals = {'astropy__astropy-7606': 1, 'django__django-10097': 5}
    for original in native:
        ident = original['instance_id']
        asset = load_task(args.task_checkout / 'tasks' / ident)
        reference = deepcopy(original)
        old, new = native_tests(original['PASS_TO_PASS']), native_tests(asset['PASS_TO_PASS'])
        if old != new:
            removed, added = set(old) - set(new), set(new) - set(old)
            if ident not in authorized_removals or added or len(removed) != authorized_removals[ident]:
                raise ValueError('Unexpected official grading definition change: ' + ident)
            differences.append(dict(instance_id=ident, field='PASS_TO_PASS',
                old_count=len(old), new_count=len(new), removed_count=len(removed),
                added_count=len(added), original_sha256=digest(old), official_sha256=digest(new)))
            reference['PASS_TO_PASS'] = asset['PASS_TO_PASS']
        enriched[ident] = bind_assets(reference, asset)
    os.umask(0o077)
    args.private.mkdir(parents=True, exist_ok=False, mode=0o700)
    args.output.mkdir(parents=True, exist_ok=False)
    repo_by_id = {row['instance_id']: row['repo'] for row in public}
    public_hashes = {}
    for name, ids in partitions.items():
        selected_public = sorted((row for row in public if row['instance_id'] in set(ids)),
                                 key=lambda row: row['instance_id'])
        (args.private / (name + '.json')).write_text(json.dumps([enriched[ident] for ident in ids]))
        (args.output / (name + '.public.json')).write_text(json.dumps(selected_public))
        public_hashes[name] = digest(selected_public)
    manifest = dict(schema_version=3, protocol=VERIFIED_PARTITION_PROTOCOL, dataset=VERIFIED,
        dataset_revision=DATA_REVISION, seed=42, target_counts=dict(search=100, validation=100, test=300),
        counts={name: len(ids) for name, ids in partitions.items()}, partitions=partitions,
        canonical_case_ids=sorted(row['instance_id'] for row in public),
        groups=[sorted(row['instance_id'] for row in group) for group in groups],
        grouping='Connected canonical repo+PR/issue links and casefolded whitespace-normalized problem',
        stratification='Seeded per-repo queues, weighted round robin, whole-group subset sum to target',
        per_repository_counts={name: dict(sorted(Counter(repo_by_id[ident] for ident in ids).items()))
                               for name, ids in partitions.items()},
        original_parquet_sha256=hashlib.sha256(args.original_parquet.read_bytes()).hexdigest(),
        original_public_sha256=digest(sorted(public, key=lambda row: row['instance_id'])),
        public_partition_sha256=public_hashes, grading_task_revision=REVISION,
        grading_profile='official-v5', grading_definition_changes=differences,
        selection='Public metadata only, fixed before any Verified model outcomes',
        model_outcomes_used=False, native_execution_validated=False, formal_ready=False)
    data = json.dumps(manifest, indent=2) + '\n'
    (args.output / 'manifest.json').write_text(data)
    args.manifest_output.write_text(data)
    print(json.dumps(dict(protocol=manifest['protocol'], counts=manifest['counts'],
        groups=len(groups), grading_changes=differences,
        manifest_sha256=hashlib.sha256(data.encode()).hexdigest())))


if __name__ == '__main__':
    main()
