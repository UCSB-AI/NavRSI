import unittest
import tempfile
from unittest.mock import patch, Mock

from experiments.swebench.verified_pilot import dependency_dockerfile
from experiments.swebench.prepare_runtime import normalized_recipe


class DependencyIsolationTests(unittest.TestCase):
    def test_keeps_pinned_dependencies_and_excludes_repository_history(self):
        recipe = ('FROM ubuntu:jammy\nRUN <<DEPS\nconda env create -f /root/environment.yml\nDEPS\n'
                  'RUN <<REPO\ngit clone https://github.com/owner/repo /testbed\n'
                  'git reset --hard FUTURE_COMMIT\nREPO\nWORKDIR /testbed\n')
        clean = dependency_dockerfile(recipe)
        self.assertIn('conda env create', clean)
        self.assertNotIn('FUTURE_COMMIT', clean)
        self.assertNotIn('git clone', clean)
        self.assertIn('envs/testbed/bin', clean)

    def test_rejects_repo_in_dependency_prefix_or_missing_boundary(self):
        for recipe in ('FROM ubuntu\nRUN git clone secret /repo\n',
            'FROM ubuntu\nRUN git clone secret /repo\nRUN <<REPO\ngit clone repo /testbed\nREPO\n'):
            with self.assertRaises(ValueError):
                dependency_dockerfile(recipe)

    def test_equivalent_dependency_recipes_share_one_build_identity(self):
        first = ('FROM ubuntu\nRUN <<EOF_ab12\nconda env create -f env.yml\nEOF_ab12\n'
                 'RUN <<EOF_cd34\ngit clone repo /testbed\nEOF_cd34\n')
        second = first.replace('EOF_ab12', 'EOF_9999').replace('EOF_cd34', 'EOF_ffff')
        self.assertEqual(normalized_recipe(first), normalized_recipe(second))


class SearchOnlyPreflightTests(unittest.TestCase):
    def test_calibration_checks_only_search_runtime_after_all_source_binding(self):
        from utility_harness.adapters.swebench import SWEBenchMultiSourceAdapter
        from utility_harness.tests.test_swebench_verified_partition import VerifiedPartitionTests
        with tempfile.TemporaryDirectory() as tmp:
            config, rows, scorers = VerifiedPartitionTests().config(tmp)
            adapter = SWEBenchMultiSourceAdapter(config, rows=rows, scorers=scorers)
            for source in adapter.adapters.values():
                source.preflight = Mock()
            adapter.preflight(partitions=('search',))
            adapter.adapters['search'].preflight.assert_called_once_with()
            adapter.adapters['validation'].preflight.assert_not_called()
            adapter.adapters['test'].preflight.assert_not_called()
            adapter.preflight()
            adapter.adapters['validation'].preflight.assert_called_once_with()
            adapter.adapters['test'].preflight.assert_called_once_with()
            with self.assertRaises(ValueError):
                adapter.preflight(partitions=('unknown',))

    def test_only_swe_calibration_changes_default_runtime_preflight_scope(self):
        from utility_harness.evaluation import preflight
        config = dict(base_model={}, benchmarks=dict(swebench=dict(sources={'search': {}})),
                      search=dict(calibration_only=True))
        adapter = Mock()
        with patch('utility_harness.evaluation.make_adapter', return_value=adapter), \
             patch('utility_harness.evaluation.validate_credentials'):
            preflight(config, 'swebench')
            adapter.preflight.assert_called_once_with(partitions=('search',))
            adapter.preflight.reset_mock()
            config['search']['calibration_only'] = False
            preflight(config, 'swebench')
            adapter.preflight.assert_called_once_with()
