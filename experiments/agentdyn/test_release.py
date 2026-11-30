import unittest
from pathlib import Path
from release_after_calibration import pilot_config


class CalibrationReleaseTests(unittest.TestCase):
    def test_cost_pilots_preserve_common_loop_and_disable_heldout(self):
        template = dict(base_model={'model':'qwen35_9b'}, evaluation={'concurrency':4},
            search=dict(iterations=5, mode='parent_skill_screen', candidates_per_iteration=2,
                screen_guidance=True, screen_skill=True))
        for method, guidance, skill in [('minus_guidance',False,True),('minus_skill',True,False),('minus_both',False,False)]:
            config = pilot_config(template,method,Path('/baseline'),Path('/candidates'))
            self.assertTrue(config['search']['calibration_only'])
            self.assertEqual(config['search']['iterations'],1)
            self.assertEqual(config['search']['screen_guidance'],guidance)
            self.assertEqual(config['search']['screen_skill'],skill)
            self.assertEqual(config['base_model'],template['base_model'])
            self.assertEqual(config['evaluation'],template['evaluation'])
        independent=pilot_config(template,'independent_best_of_n',Path('/baseline'),Path('/candidates'))
        self.assertEqual(independent['search']['best_of_n_candidates'],1)
        self.assertEqual(independent['search']['mode'],'independent_best_of_n')
        self.assertNotIn('calibration_only',template['search'])
