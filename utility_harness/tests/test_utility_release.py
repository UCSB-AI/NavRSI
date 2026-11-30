"""Native utility release gates and scripts; no live calls or Slurm submission."""
from copy import deepcopy
from pathlib import Path
import unittest

from experiments.utility.release_after_calibration import (
    estimate_screen, formal_script, pilot_config, validate_acceptance, ESTIMATED_MODE)
from safety_harness.budget import record_event
from tempfile import TemporaryDirectory
from experiments.utility.reporting import annotate


class UtilityReleaseTests(unittest.TestCase):
    def test_report_retains_estimated_budget_label_without_changing_hv(self):
        config = dict(protocol_budget_provenance=dict(calibration_is_estimate=True,
            measurement_mode=ESTIMATED_MODE,method_stage_estimate_policy='shared_screen_stage_estimate'))
        report = dict(test_hv=0.42,status='complete')
        result = annotate(config,report)
        self.assertEqual(result['test_hv'],0.42)
        self.assertEqual(result['status'],'complete')
        self.assertTrue(result['reported_budget_is_estimated'])
        self.assertNotIn('optimization_budget_provenance',report)
        with self.assertRaises(ValueError):
            annotate({},report)

    def test_estimated_cap_is_five_times_measured_first_round_not_five_measured_rounds(self):
        with TemporaryDirectory() as directory:
            events = [record_event(directory,phase=phase,role='test',iteration=1,
                usage=dict(input_tokens=cost,output_tokens=2))
                for phase,cost in [('proposal',8),('pilot',18),('full_search',28)]]
        estimate = estimate_screen(events,benchmark='tb2',model='qwen38_27b')
        self.assertEqual(estimate['cap_tokens'],300)
        self.assertEqual(estimate['atomic_stage_estimate_tokens'],60)
        self.assertEqual(estimate['measurement_mode'],ESTIMATED_MODE)
        self.assertEqual(estimate['measured_rounds'],[1])
        self.assertTrue(estimate['calibration_is_estimate'])
        for changed in (dict(events[0],round=2),dict(events[0],phase='validation'),
                        dict(events[0],usage_missing=True)):
            with self.subTest(changed=changed),self.assertRaises(ValueError):
                estimate_screen([changed],benchmark='tb2',model='qwen38_27b')

    def test_summary_acceptance_needs_three_scores_and_complete_cost(self):
        summary = dict(model='qwen38_27b',planned=3,scored=3,usage_complete=True)
        validate_acceptance(summary,'qwen38_27b')
        for changed in ({'scored':2},{'usage_complete':False},{'model':'other'}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                validate_acceptance(dict(summary,**changed),'qwen38_27b')

    def test_native_row_errors_or_missing_cost_block(self):
        accepted = dict(model='qwen38_27b',cases={str(i):dict(
            score={'utility':0},usage={'usage_missing':False},worker_exitcode=0,
            cleanup_confirmed=True) for i in range(3)})
        validate_acceptance(accepted,'qwen38_27b')
        for field,value in (('agent_error','APIError'),('cleanup_confirmed',False),('parent_timeout',True)):
            bad = deepcopy(accepted)
            bad['cases']['0'][field] = value
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_acceptance(bad,'qwen38_27b')

    def test_cost_pilot_is_search_only_and_imports_fixed_baseline(self):
        original = dict(search=dict(mode='parent_skill_screen',iterations=5,
            optimization_budget={'cap_tokens':100},proposer={'model':'claude-opus-5-5'}))
        for method in ('meta_harness','independent_best_of_n'):
            config = pilot_config(original,method,'/fixed/reference','/fixed/hooks')
            self.assertTrue(config['search']['calibration_only'])
            self.assertEqual(config['search']['iterations'],1)
            self.assertEqual(config['search']['baseline_run'],'/fixed/reference')
            self.assertNotIn('optimization_budget',config['search'])
        self.assertEqual(original['search']['iterations'],5)
        with self.assertRaises(ValueError):
            pilot_config(original,'evosafe','/fixed/reference','/fixed/hooks')

    def test_formal_script_uses_utility_entrypoints_and_frozen_endpoint(self):
        script = formal_script('/python',Path('/release'),Path('/configs/meta.yaml'),
            Path('/runs/meta'),'meta_harness',Path('/output'),
            'http://gpu-node-01:18388/v1','ACCEPTANCE_BASE_URL','gpu-node-01')
        self.assertIn('#SBATCH --nodelist=gpu-node-01',script)
        self.assertIn('export ACCEPTANCE_BASE_URL=http://gpu-node-01:18388/v1',script)
        self.assertIn('-m utility_harness search',script)
        self.assertIn('-m utility_harness freeze',script)
        self.assertIn('-m utility_harness test',script)
        self.assertIn('test-report --utility',script)
        self.assertIn('-m experiments.utility.reporting',script)
        self.assertNotIn('safety_harness.evosafe',script)
        self.assertNotIn('api_key=',script)


if __name__ == '__main__':
    unittest.main()
