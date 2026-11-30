import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from experiments.agentdyn import release_after_calibration as release

class ReleaseControllerTests(unittest.TestCase):
    def test_parallel_plan_keeps_aggregate_within_measured_capacity(self):
        plan = release.resource_plan(4, 2, 2)
        self.assertEqual(plan['evaluation_concurrency'], 2)
        for phase in ('method_concurrency', 'formal_slots'):
            self.assertLessEqual(plan[phase] * plan['evaluation_concurrency'], 4)
        for values in ((4, 0, 2), (4, 2, 5), (True, 1, 1)):
            with self.assertRaises(ValueError):
                release.resource_plan(*values)

    def test_stage_requires_complete_checkpoint_and_usage_within_cap(self):
        for complete, telemetry, tokens, accepted in (
                (True, True, 13, True), (False, True, 13, False),
                (True, False, 13, False), (True, True, 31, False)):
            with self.subTest(complete=complete, telemetry=telemetry, tokens=tokens), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)
                run = output / 'method_cost_pilots/meta_harness'
                if complete:
                    (run / 'iterations').mkdir(parents=True)
                    (run / 'iterations/01.json').write_text('{}')
                state = dict(total_optimization_tokens=tokens, telemetry_complete=telemetry)
                template = dict(search={}, evaluation=dict(concurrency=2))
                with patch.object(release, 'run_search'), patch.object(release, 'ledger', return_value=state):
                    method, estimate, failure = release.measure_method((
                        'meta_harness', template, output/'reference', output/'hooks', output, 30))
                self.assertEqual(method, 'meta_harness')
                self.assertEqual(failure is None, accepted)
                self.assertEqual(estimate, 13 if accepted else None)
                self.assertEqual(template['search'], {})

if __name__ == '__main__':
    unittest.main()
