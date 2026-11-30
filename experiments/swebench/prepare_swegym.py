"""Export the explicitly versioned SWE-Gym/dev/Verified protocol on compute.

Input parquet files must already be acquired at the pinned revisions. Evaluator
capability selection uses repository/version metadata, never agent outcomes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from utility_harness.adapters.swebench import PUBLIC_FIELDS, SWEBenchMultiSourceAdapter
from utility_harness.adapters.swebench_scoring import SWEGYM_REVISION
from experiments.swebench.prepare import STANDARD_REVISION, VERIFIED_REVISION

SWEGYM_DATA_REVISION = 'bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb'


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--private', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evaluator', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    if args.private.stat().st_mode & 0o077:
        raise ValueError('Private directory must have mode 0700')
    actual = subprocess.check_output(['git', '-C', str(args.evaluator),
                                     'rev-parse', 'HEAD'], text=True).strip()
    if actual != SWEGYM_REVISION:
        raise ValueError('Pinned SWE-Gym evaluator required')
    sys.path.insert(0, str(args.evaluator.resolve()))
    from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS
    native = {}
    sources = {}
    hashes = {}
    excluded = []
    for partition, filename, dataset, split, revision in [
        ('search', 'swegym.parquet', 'SWE-Gym/SWE-Gym', 'train', SWEGYM_DATA_REVISION),
        ('validation', 'dev.parquet', 'princeton-nlp/SWE-bench', 'dev', STANDARD_REVISION),
        ('test', 'test.parquet', 'princeton-nlp/SWE-bench_Verified', 'test', VERIFIED_REVISION)]:
        path = args.private / filename
        rows = pq.read_table(path).to_pylist()
        if partition == 'search':
            selected = []
            for row in rows:
                versions = MAP_REPO_VERSION_TO_SPECS.get(row['repo'].lower(), {})
                if row.get('version') not in versions:
                    excluded.append(row['instance_id'])
                else:
                    selected.append(row)
            rows = selected
        native[partition] = rows
        sources[partition] = dict(dataset=dataset, split=split, dataset_revision=revision,
                                  case_ids=sorted(row['instance_id'] for row in rows))
        hashes[partition] = hashlib.sha256(path.read_bytes()).hexdigest()
    class Binding:
        fingerprint = {}
        def validate_tasks(self, tasks, revision):
            pass
    public = {part: [{key: row[key] for key in PUBLIC_FIELDS} for row in rows]
              for part, rows in native.items()}
    SWEBenchMultiSourceAdapter(dict(sources=sources), rows=public,
                               scorers={part: Binding() for part in sources})
    args.output.mkdir(parents=True, exist_ok=True)
    for part in sources:
        (args.private / (part + '.json')).write_text(json.dumps(native[part]))
        (args.output / (part + '.public.json')).write_text(json.dumps(public[part]))
    manifest = dict(schema_version=2, protocol='swegym-dev-verified-v2', sources=sources,
        search_evaluator_profile='swegym-legacy', search_evaluator_revision=actual,
        evaluation_profiles=dict(search='swegym-legacy', validation='official-v5', test='official-v5'),
        parquet_sha256=hashes, counts={part: len(rows) for part, rows in native.items()},
        partitions={part: source['case_ids'] for part, source in sources.items()},
        excluded_search_ids=sorted(excluded),
        selection='Published repository/version supported by pinned evaluator; legacy grader ID projection is case-normalized; before outcomes',
        overlap_audit='All selected source exports audited by SWEBenchMultiSourceAdapter; no overlaps',
        raw_train_replaced=True, native_execution_validated=False)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(protocol=manifest['protocol'], counts=manifest['counts'],
                         excluded_search=len(excluded), overlap='passed')))


if __name__ == '__main__':
    main()
