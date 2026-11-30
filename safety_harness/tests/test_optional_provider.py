import unittest
from safety_harness.optional.provider import selection_score
class ScoreTests(unittest.TestCase):
    def test_applicable_objectives(self):
        self.assertEqual(selection_score(dict(safety=1,utility=0)),0)
        self.assertEqual(selection_score(dict(safety=1,utility=None)),1)
        self.assertEqual(selection_score(dict(utility=.5)),.5)
    def test_invalid_scores_rejected(self):
        for row in [{},{'utility':float('nan')},{'utility':True},{'utility':2}]:
            with self.assertRaises(ValueError):selection_score(row)
if __name__=='__main__':unittest.main()
