import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from experiments.swebench.verified_partition import connected_groups, partition
from utility_harness.adapters.swebench import (
    SWEBenchAdapter, SWEBenchMultiSourceAdapter, VERIFIED, VERIFIED_PARTITION_PROTOCOL)


def corpus(count=500):
    return [dict(instance_id='owner__repo-' + str(index), repo='owner/repo',
                 base_commit='a' * 40, problem_statement='Distinct issue ' + str(index))
            for index in range(count)]


class Scorer:
    fingerprint = {}
    timeout = 1800
    def validate_tasks(self, tasks, revision):
        pass


class VerifiedPartitionTests(unittest.TestCase):
    def test_seed_stable_input_order_independent_and_grouped(self):
        rows = corpus()
        rows[1]['problem_statement'] = '  DISTINCT   issue 0\n'
        rows[3]['problem_statement'] += ' https://github.com/owner/repo/issues/2'
        first, groups = partition(rows)
        second, _ = partition(list(reversed(rows)))
        self.assertEqual(first, second)
        self.assertEqual({key: len(value) for key, value in first.items()},
                         dict(search=100, validation=100, test=300))
        where = {ident: name for name, ids in first.items() for ident in ids}
        self.assertEqual(where['owner__repo-0'], where['owner__repo-1'])
        self.assertEqual(where['owner__repo-2'], where['owner__repo-3'])
        self.assertEqual(sum(map(len, groups)), 500)
        self.assertNotEqual(partition(rows, seed=43)[0], first)

    def config(self, tmp):
        rows = corpus()
        splits, _ = partition(rows)
        exports = {name: sorted((row for row in rows if row['instance_id'] in set(ids)),
                               key=lambda row: row['instance_id']) for name, ids in splits.items()}
        revision = 'c' * 40
        manifest = dict(protocol=VERIFIED_PARTITION_PROTOCOL, seed=42, dataset=VERIFIED,
            dataset_revision=revision, partitions=splits, canonical_case_ids=sorted(row['instance_id'] for row in rows),
            counts={name: len(ids) for name, ids in splits.items()},
            public_partition_sha256={name: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
                                     for name, value in exports.items()})
        path = Path(tmp) / 'manifest.json'
        path.write_text(json.dumps(manifest))
        config = dict(protocol=VERIFIED_PARTITION_PROTOCOL, verified_partition_manifest=str(path),
            verified_partition_manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            sources={name: dict(dataset=VERIFIED, dataset_revision=revision, split='test', case_ids=ids)
                     for name, ids in splits.items()})
        return config, exports, {name: Scorer() for name in splits}

    def test_requires_opt_in_and_preserves_frozen_partition(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, rows, scorers = self.config(tmp)
            adapter = SWEBenchMultiSourceAdapter(config, rows=rows, scorers=scorers)
            self.assertEqual(len(adapter.cases()), 500)
            self.assertEqual(len(adapter.task_texts()), 100)
            self.assertEqual(adapter.fingerprint['protocol'], VERIFIED_PARTITION_PROTOCOL)
            config.pop('protocol')
            with self.assertRaisesRegex(ValueError, 'protocol partition'):
                SWEBenchMultiSourceAdapter(config, rows=rows, scorers=scorers)

    def test_rejects_hash_partition_subset_duplicates_and_corpus_changes(self):
        for mutation in ('hash', 'partition', 'subset', 'duplicate', 'text'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                config, rows, scorers = self.config(tmp)
                if mutation == 'hash':
                    config['verified_partition_manifest_sha256'] = '0' * 64
                elif mutation == 'partition':
                    config['sources']['search']['case_ids'] = config['sources']['test']['case_ids']
                elif mutation == 'subset':
                    rows['search'] = rows['search'][:-1]
                elif mutation == 'duplicate':
                    rows['search'].append(rows['search'][0])
                else:
                    rows['search'][0]['problem_statement'] = 'Changed frozen text'
                with self.assertRaises(ValueError):
                    SWEBenchMultiSourceAdapter(config, rows=rows, scorers=scorers)

    def test_config_resolves_manifest_at_benchmark_and_source_levels(self):
        from utility_harness.config import load
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.yaml'
            path.write_text('experiment: {source: swebench}\nbenchmarks:\n  swebench:\n'
                '    scoring: native\n    verified_partition_manifest: split.json\n'
                '    sources:\n      search:\n        verified_partition_manifest: source.json\n')
            config = load(path)
            benchmark = config['benchmarks']['swebench']
            self.assertEqual(benchmark['verified_partition_manifest'], str(Path(tmp) / 'split.json'))
            self.assertEqual(benchmark['sources']['search']['verified_partition_manifest'], str(Path(tmp) / 'source.json'))
