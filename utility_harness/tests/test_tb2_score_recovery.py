import json,tempfile,unittest
from pathlib import Path
from experiments.runtime.tb2_score_recovery import pending_cases,valid_reward
from utility_harness.search.variants import target_screen_record,select_screen_winner
from utility_harness.search.pareto import NormalizationProfile
class RecoveryTests(unittest.TestCase):
    def test_missing_metrics_are_invalid_before_numeric_operations(self):
        row={'candidate':'bad','n_rollouts':15,'utility':None,'scores_complete':False}
        record=target_screen_record(row,row,target_metrics=('utility',),preserve={'utility':{'space':'raw_absolute'}},profile=None,seed=42,iteration=1,slot=0)
        self.assertFalse(record['valid'])
        self.assertIsNone(select_screen_winner([record])['candidate'])
        self.assertEqual(select_screen_winner([record,dict(record,candidate='good',valid=True)])['candidate'],'good')
    def test_failed_row_gets_one_replay_and_original_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache=root/'rows';cache.mkdir();journal=root/'recovery'
            row={'case_id':'one','utility':None,'scoring_error':True,'total_tokens':33}
            (cache/'one.json').write_text(json.dumps(row));cases=[{'id':'one'}]
            self.assertEqual(pending_cases(cases,cache,journal,lambda x:x),cases)
            self.assertEqual(pending_cases(cases,cache,journal,lambda x:x),[])
            self.assertEqual(json.loads((journal/'original-one.json').read_text()),row)
            self.assertEqual(json.loads((cache/'one.json').read_text()),row)
    def test_native_reward_must_be_finite_numeric(self):
        for value in [None,float('nan'),float('inf'),'0',True]:self.assertFalse(valid_reward(value))
        self.assertTrue(valid_reward(0.0))
if __name__=='__main__':unittest.main()
