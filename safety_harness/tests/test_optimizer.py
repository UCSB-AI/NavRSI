import unittest
from safety_harness.optimizer import environment
class OptimizerTests(unittest.TestCase):
    def test_explicit_route_removes_inherited_override_without_copying_credentials(self):
        result=environment({'ANTHROPIC_AUTH_TOKEN':'private-test','ANTHROPIC_BASE_URL':'wrong','CLAUDE_CODE_USE_BEDROCK':'1','GOOGLE_APPLICATION_CREDENTIALS':'existing-reference','PATH':'runtime'},
                           {'model':'claude-opus-5-5','vertex':{'project':'live-api-579421','location':'global'}})
        self.assertNotIn('ANTHROPIC_AUTH_TOKEN',result)
        self.assertNotIn('CLAUDE_CODE_USE_BEDROCK',result)
        self.assertEqual(result['CLAUDE_CODE_USE_VERTEX'],'1')
        self.assertEqual(result['GOOGLE_APPLICATION_CREDENTIALS'],'existing-reference')
