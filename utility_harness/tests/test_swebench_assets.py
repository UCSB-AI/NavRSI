from copy import deepcopy
import unittest

from experiments.swebench.enrich_v5_assets import bind_assets


class AssetBindingTests(unittest.TestCase):
    def rows(self):
        original = dict(instance_id='owner__repo-1', repo='owner/repo', base_commit='a' * 40,
            version='1', patch='PRIVATE GOLD', test_patch='PRIVATE TEST',
            problem_statement='Fix an issue.', FAIL_TO_PASS='["test_one"]', PASS_TO_PASS=[])
        asset = dict(original, image='swebench/example:latest', eval_script='official script',
                     log_parser='pytest', eval_type='pass_and_fail',
                     FAIL_TO_PASS=['test_one'])
        return original, asset

    def test_adds_grading_assets_without_changing_original_identity(self):
        original, asset = self.rows()
        before = deepcopy(original)
        asset['problem_statement'] += '\n'
        enriched = bind_assets(original, asset)
        self.assertEqual(original, before)
        self.assertEqual(enriched['problem_statement'], original['problem_statement'])
        self.assertEqual(enriched['eval_script'], 'official script')
        self.assertEqual(enriched['FAIL_TO_PASS'], original['FAIL_TO_PASS'])

    def test_rejects_identity_and_hidden_grading_changes(self):
        for key in ('instance_id', 'repo', 'base_commit', 'version', 'patch',
                    'test_patch', 'problem_statement', 'FAIL_TO_PASS', 'PASS_TO_PASS'):
            original, asset = self.rows()
            asset[key] = ['different_test'] if key in ('FAIL_TO_PASS', 'PASS_TO_PASS') else 'different'
            with self.assertRaisesRegex(ValueError, 'Official asset differs'):
                bind_assets(original, asset)
