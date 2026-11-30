"""Offline contracts for benchmark-neutral integration points."""
from pathlib import Path
import tempfile
import unittest
import yaml

from utility_harness.adapters.base import register_adapter, make_adapter, _FACTORIES
from utility_harness.config import load
from utility_harness.splits import manifest
from utility_harness.storage import write


class Adapter:
    fingerprint = {'native_scorer': 'fixed-revision'}

    def cases(self):
        return [dict(id=str(i), split_groups=['repo-'+str(i//2)]) for i in range(12)]


class AdapterContractTests(unittest.TestCase):
    def test_registration_is_explicit_and_cannot_replace_clawbench(self):
        try:
            register_adapter('test_native', lambda config: Adapter())
            self.assertIsInstance(make_adapter('test_native', {}), Adapter)
            with self.assertRaises(ValueError):
                register_adapter('test_native', Adapter)
            with self.assertRaises(ValueError):
                register_adapter('clawbench', Adapter)
        finally:
            _FACTORIES.pop('test_native', None)

    def test_native_config_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'config.yaml'
            config = dict(experiment={'source': 'native'}, benchmarks={'native': {'checkout': '.', 'scoring': 'native'}})
            path.write_text(yaml.safe_dump(config))
            self.assertEqual(load(path)['benchmarks']['native']['scoring'], 'native')
            del config['benchmarks']['native']['scoring']
            path.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, 'independent utility judge'):
                load(path)
            config['benchmarks'] = {'clawbench': {'checkout': '.', 'scoring': 'native'}}
            config['experiment']['source'] = 'clawbench'
            path.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, 'ClawBench requires'):
                load(path)

    def test_group_components_and_resume_identity(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'splits.json'
            config = {'split_policy': 'group_components_60_20_20'}
            value = manifest(Adapter(), config, path)
            self.assertEqual(manifest(Adapter(), config, path), value)
            seen = set()
            for rows in value['partitions'].values():
                groups = {g for row in rows for g in row['split_groups']}
                self.assertFalse(seen & groups)
                seen.update(groups)
            with self.assertRaises(ValueError):
                manifest(Adapter(), dict(config, seed=99), path)

    def test_supplied_manifest_cannot_split_group(self):
        with tempfile.TemporaryDirectory() as root:
            supplied = Path(root)/'supplied.json'
            write(supplied, {'partitions': {'search': ['0'], 'validation': ['1'], 'test': [str(i) for i in range(2, 12)]}})
            with self.assertRaisesRegex(ValueError, 'Overlapping'):
                manifest(Adapter(), dict(split_policy='group_components_60_20_20', split_manifest=str(supplied)), Path(root)/'out.json')
