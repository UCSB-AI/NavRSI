"""Transport recovery cannot silently change the model or erase unknown costs."""
import json
from pathlib import Path
import tempfile
import unittest

from experiments.tb2.recover_timeout import extended_timeout_config, predecessor_costs


class TB2TimeoutRecoveryTests(unittest.TestCase):
    def test_only_client_timeout_changes(self):
        config = dict(base_model=dict(model='fixed',request_timeout_seconds=120,max_tokens=16384),
                      benchmarks={'tb2':{'max_rounds':100}},evaluation={'concurrency':4})
        recovered = extended_timeout_config(config,900)
        self.assertEqual(config['base_model']['request_timeout_seconds'],120)
        recovered['base_model']['request_timeout_seconds'] = 120
        self.assertEqual(recovered,config)
        for value in (120,60,True):
            with self.assertRaises(ValueError):
                extended_timeout_config(config,value)

    def test_predecessor_usage_is_retained_and_unknown_timeouts_are_not_zeroed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'candidates/no_defense/tb2/rollouts/search'
            path.mkdir(parents=True)
            row = dict(case_id='fixed-search-task',total_tokens=4554,usage_missing=True,
                error='APITimeoutError: Request timed out.',model_attempts=[
                    {'error':'APITimeoutError','usage_missing':True} for _ in range(3)])
            (path/'case.json').write_text(json.dumps(row))
            result = predecessor_costs(temp)
            self.assertEqual(result['known_total_tokens'],4554)
            self.assertEqual(result['unknown_timeout_attempts'],3)
            self.assertEqual(result['usage_missing_episodes'],1)
            self.assertTrue(result['errors'][0]['usage_missing'])
            self.assertEqual(json.loads((path/'case.json').read_text()),row)


if __name__ == '__main__':
    unittest.main()
