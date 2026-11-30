"""Public task-group manifest reproducibility; no model or container required."""
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('tb2_manifest', ROOT / 'experiments/tb2/build_manifest.py')
manifest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manifest)


class TB2ManifestTests(unittest.TestCase):
    def test_connected_family_category_grouping_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = {name: ('excluded', '') for name in manifest.EXCLUDED}
            rows.update(a=('cat-a', 'family-x'), b=('cat-b', 'family-x'),
                        c=('cat-b', ''), d=('cat-d', ''), e=('cat-e', ''))
            for name, (category, family) in rows.items():
                path = root / name
                path.mkdir()
                (path / 'task.toml').write_text(
                    f'[metadata]\ncategory = "{category}"\nfamily = "{family}"\n'
                    '[environment]\ndocker_image = "example/task:tag"\n')
            first = manifest.build(root, 'revision')
            self.assertEqual(first, manifest.build(root, 'revision'))
            splits = first['splits']
            self.assertTrue(all(splits.values()))
            self.assertEqual(set().union(*map(set, splits.values())), set('abcde'))
            owners = {ident: split for split, ids in splits.items() for ident in ids}
            self.assertEqual(len(owners), sum(map(len, splits.values())))
            self.assertEqual(owners['a'], owners['b'])
            self.assertEqual(owners['b'], owners['c'])
            self.assertEqual(sum(first['counts'].values()), 5)

    def test_preregistered_manifest_has_exact_coverage_and_no_group_leakage(self):
        data = json.loads((ROOT / 'experiments/tb2/split_manifest.json').read_text())
        framework = json.loads((ROOT / 'experiments/tb2/framework_manifest.json').read_text())
        self.assertEqual(framework['partitions'], data['splits'])
        self.assertEqual(framework['preregistration_sha256'], hashlib.sha256(
            (ROOT / 'experiments/tb2/split_manifest.json').read_bytes()).hexdigest())
        owners = {ident: split for split, ids in data['splits'].items() for ident in ids}
        self.assertEqual(len(owners), sum(data['counts'].values()))
        self.assertEqual(set(owners), set(data['public_metadata']) - set(data['exclusions']))
        for group in data['groups']:
            self.assertEqual({owners[ident] for ident in group['ids']}, {group['split']})
        image_data = json.loads((ROOT / 'experiments/tb2/image_manifest.json').read_text())
        self.assertEqual(image_data['corpus_revision'], data['revision'])
        self.assertEqual(set(image_data['tasks']), set(owners))
        for row in image_data['tasks'].values():
            self.assertRegex(row['image'], r'@sha256:[0-9a-f]{64}$')
            self.assertEqual(row['platform'], 'linux/amd64')
