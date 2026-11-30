import unittest
from unittest.mock import patch
from utility_harness.core.model import ScriptedModel
from utility_harness.scoring import judge_request


class ScoringTests(unittest.TestCase):
    def test_boolean_verdict_only_and_independent_usage(self):
        for value,expected in [('true',1),('false',0),('"true"',None),('null',None)]:
            with self.subTest(value=value):
                model=ScriptedModel([dict(role='assistant',content='{"match":'+value+'}')])
                with patch('utility_harness.scoring.Model',return_value=model):
                    result=judge_request({'model':'judge'},'task',{'request':{}},'rubric')
                self.assertEqual(result['match'],expected)
                self.assertEqual(result['usage']['total_tokens'],15)
                self.assertEqual(result['error'] is not None,expected is None)
