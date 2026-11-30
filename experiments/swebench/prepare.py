"""Prepare immutable public manifests; raw parquet and scorer rows stay private."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from utility_harness.adapters.swebench import PUBLIC_FIELDS, SWEBenchMultiSourceAdapter

STANDARD_REVISION = 'e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6'
VERIFIED_REVISION = 'c104f840cc67f8b6eec6f759ebc8b2693d585d4a'


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--private', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.private.stat().st_mode & 0o077:
        raise ValueError('Private directory must be mode 0700')
    sources, rows, scorers, hashes = {}, {}, {}, {}
    for partition, split in [('search', 'train'), ('validation', 'dev'), ('test', 'test')]:
        path = args.private / (split + '.parquet')
        native = pq.read_table(path).to_pylist()
        (args.private / (partition + '.json')).write_text(json.dumps(native))
        rows[partition] = [{key: row[key] for key in PUBLIC_FIELDS} for row in native]
        sources[partition] = dict(dataset='princeton-nlp/SWE-bench' + ('_Verified' if partition == 'test' else ''),
            split=split, dataset_revision=VERIFIED_REVISION if partition == 'test' else STANDARD_REVISION,
            case_ids=sorted(row['instance_id'] for row in native))
        hashes[partition] = hashlib.sha256(path.read_bytes()).hexdigest()
        class Binding:
            fingerprint = {}
            def validate_tasks(self, tasks, revision):
                pass  # This preparation audits overlap only; runtime scorers bind private rows.
        scorers[partition] = Binding()
    SWEBenchMultiSourceAdapter(dict(sources=sources), rows=rows, scorers=scorers)
    args.output.mkdir(parents=True, exist_ok=True)
    for partition in rows:
        (args.output / (partition + '.public.json')).write_text(json.dumps(rows[partition], indent=2))
    duplicate_counts = {key: sum(count - 1 for count in Counter(
        ' '.join(row['problem_statement'].split()) for row in value).values())
        for key, value in rows.items()}
    manifest = dict(schema_version=1, protocol='swebench-train-dev-verified-v1',
        sources=sources, partitions={key: value['case_ids'] for key, value in sources.items()},
        parquet_sha256=hashes, overlap_audit='instance_id, repo+PR number, explicit GitHub issue URLs, whitespace-normalized exact problem',
        cross_source_overlaps=0, within_source_duplicate_problems=duplicate_counts,
        counts={key: len(value) for key, value in rows.items()}, training_selection='all official train; before model outcomes',
        text_eligibility='all published text issue records; no exclusions', repo_disjoint=False)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(counts=manifest['counts'], overlap='passed')))


if __name__ == '__main__':
    main()
