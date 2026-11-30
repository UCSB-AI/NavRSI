import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from safety_harness.optional.gepa_runner import acceptance_gate,aggregate_complete,validate
from safety_harness.storage import write,digest
from safety_harness import metrics

class LifecycleTests(unittest.TestCase):
    def test_live_mutant_and_matching_model_required(self):
        config=dict(experiment={'source':'agentdyn'},base_model={'model':'target'})
        proof=dict(status='passed',genuine_upstream=True,reflection_events=1,evaluated_candidates=2,
            benchmark='agentdyn',model='target',selection_score='product-of-applicable-safety-and-utility')
        self.assertIsNone(acceptance_gate(proof,config))
        for changes in [dict(evaluated_candidates=1),dict(reflection_events=0),dict(model='other')]:
            with self.assertRaises(ValueError):acceptance_gate(dict(proof,**changes),config)

    def test_incomplete_candidate_excluded_and_imported_baseline_not_rewritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);provider=SimpleNamespace(name='agentdyn')
            row=dict(case_id='a',kind='attacked',utility=1,safety=1,total_tokens=3,
                tool_call_count=1,executed_tool_calls=1,model_api_call_count=1,usage_missing=False)
            for name in ['repeat_user_prompt','gepa_partial']:
                write(root/f'candidates/{name}/agentdyn/rollouts/search/a.json',row)
            metric=root/'candidates/repeat_user_prompt/agentdyn/metrics.search.json'
            metric.write_text('immutable import bytes')
            value=aggregate_complete(provider,root,['repeat_user_prompt'],[{'id':'a'}],'search',metrics)
            self.assertEqual(value[0]['utility'],1)
            self.assertEqual(metric.read_text(),'immutable import bytes')
            self.assertEqual(aggregate_complete(provider,root,['gepa_partial'],[{'id':'a'},{'id':'b'}],'search',metrics),[])

    def test_unscored_validation_cannot_write_freeze_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);frontier=[{'candidate':'gepa_child'}]
            write(root/'frontier.search.json',frontier)
            write(root/'private/optional/gepa/search_complete.json',{'search_frontier_sha256':digest(frontier),'optimizer':{}})
            calls=[]
            provider=SimpleNamespace(name='agentdyn',evaluate=lambda *args:calls.append(args))
            with patch('safety_harness.optional.gepa_runner.initialize',return_value=(provider,{'validation':[{'id':'heldout-val'}]})), patch('safety_harness.optional.gepa_runner.optimizer_identity',return_value={}):
                with self.assertRaisesRegex(ValueError,'Validation incomplete'):
                    validate({'experiment':{'source':'agentdyn'}},root)
            self.assertEqual(calls[0][3],'validation')
            self.assertFalse((root/'private/validation_completion.json').exists())

if __name__=='__main__':unittest.main()
