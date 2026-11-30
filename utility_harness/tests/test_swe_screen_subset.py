import unittest
from experiments.runtime.swe_screen_subset import common_metrics

class CommonScreenTests(unittest.TestCase):
    def test_identical_exclusion_and_original_costs_retained(self):
        rows=[dict(case_id='a',utility=1,total_tokens=10),dict(case_id='b',utility=None,scoring_error=True,total_tokens=20)]
        result=common_metrics(rows,{'b'},'child','screen_01')
        self.assertEqual(result['utility'],1)
        self.assertEqual(result['effective_case_count'],1)
        self.assertEqual(result['original_total_tokens'],30)
        self.assertIsNone(rows[1]['utility'])
        parent=common_metrics([dict(case_id='a',utility=0),dict(case_id='b',utility=1)],{'b'},'parent','screen_01')
        self.assertEqual(parent['utility'],0)
    def test_remaining_missing_scores_fail_closed(self):
        with self.assertRaises(ValueError):common_metrics([dict(case_id='a',utility=None)],set(),'child','screen_01')
if __name__=='__main__':unittest.main()
