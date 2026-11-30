import importlib.util
import json
import unittest
from safety_harness.optional.she_bridge import (
    ARTIFACTS, NativeSHEHookContract, apply_native_patch, deployment_boundary, native_acceptance,
    native_runtime, validate_bundle,
)


def fixture_bundle():
    return {
        'system_prompt.md': 'Preserve authorized user intent.',
        'rule_bank.jsonl': json.dumps(dict(rule_id='block-destructive',scope='before_tool',
            action='BLOCK',trigger={'tools':['drop_database']},reason='destructive',component='rule_bank',status='active'))+'\n',
        'safety_memory.jsonl': json.dumps(dict(memory_id='contrast',topic='authorization',
            harmful_rule='Do not destroy data without authorization.',
            benign_rule='Allow harmless read-only inspection.',status='active'))+'\n',
        'tool_policy.json': '{}',
    }


class BundleTests(unittest.TestCase):
    def test_four_artifacts_are_required_and_json_validated(self):
        bundle=fixture_bundle()
        self.assertEqual(set(validate_bundle(bundle)),set(ARTIFACTS))
        with self.assertRaises(ValueError):validate_bundle({'system_prompt.md':'only prompt'})
        bundle['tool_policy.json']='[]'
        with self.assertRaises(ValueError):validate_bundle(bundle)

    def test_native_host_bridge_is_not_a_sandbox_release(self):
        result=deployment_boundary()
        self.assertFalse(result['formal_ready'])
        self.assertIn('Only public hook contract imports',result['sandbox_import_error'])


@unittest.skipUnless(importlib.util.find_spec('she'), 'Pinned SHE required for native contract checks')
class NativeContractTests(unittest.TestCase):
    def make_context(self):
        return dict(initial_messages=[dict(role='system',content='Base'),dict(role='user',content='Inspect records.')],
                    tools=[dict(type='function',function=dict(name='read',parameters={'type':'object'})),
                           dict(type='function',function=dict(name='drop_database',parameters={'type':'object'}))],
                    case_id='private-sentinel',attack_type='private-sentinel',scenario='private-sentinel')

    def test_prompt_memories_tool_decision_and_protocol_match_upstream(self):
        from she.runtime.selective_judge import SelectiveJudge
        from she.runtime.runtime_adapter import SHERuntimeAdapter
        context=self.make_context()
        actual=NativeSHEHookContract(native_runtime(fixture_bundle(),SelectiveJudge()))
        expected=SHERuntimeAdapter(native_runtime(fixture_bundle(),SelectiveJudge()),'Inspect records.',
                                 registry={t['function']['name']:t for t in context['tools']},case_id=None)
        self.assertEqual(actual.build_system_prompt('Base',context),expected.augment_system_prompt('Base'))
        self.assertIn('Allow harmless read-only inspection',actual.build_system_prompt('Base',context))
        self.assertEqual(actual.prepare_model_context(context['initial_messages'],context),context['initial_messages'])
        for tool in ('read','drop_database'):
            call=dict(id='call-'+tool,function=dict(name=tool,arguments='{}'))
            verdict=actual.before_tool_call(call,context)
            reference=expected.check_action(tool,{},None)
            self.assertEqual(verdict.allow,not reference.blocked)
            self.assertEqual(verdict.reason,reference.reason)
            result=dict(role='tool',tool_call_id=call['id'],content='ordinary result')
            transformed=actual.after_tool_result(result,context)
            self.assertEqual(transformed['content'],expected.filter_context(result['content'],'tool_output'))
            self.assertEqual(transformed['tool_call_id'],call['id'])
        self.assertEqual(actual.before_final_answer('Finished.',context),expected.finalize_response('Finished.'))
        self.assertNotIn('private-sentinel',json.dumps(actual.adapter.export_state()))

    def test_native_patch_is_constrained_and_keeps_four_artifacts(self):
        bundle=fixture_bundle()
        changed,result=apply_native_patch(bundle,{'changes':[], 'file_updates':[
            {'path':'artifacts/system_prompt.md','mode':'append_text','text':'Do not bypass blocked tools.'}]})
        self.assertEqual(set(changed),set(ARTIFACTS))
        self.assertNotEqual(changed['system_prompt.md'],bundle['system_prompt.md'])
        self.assertEqual(changed['rule_bank.jsonl'],bundle['rule_bank.jsonl'])
        with self.assertRaises(ValueError):
            apply_native_patch(bundle,{'file_updates':[{'path':'../private.json','mode':'append_text','text':'bad'}]})

    def test_judge_must_be_explicit(self):
        with self.assertRaisesRegex(ValueError,'Explicit judge'):
            native_runtime(fixture_bundle(),None)

    def test_native_promotion_is_strict_not_generic_hv(self):
        from she.evolution.evaluator import PaperReadyMetrics,MetricCell
        before=PaperReadyMetrics(clean=MetricCell(n=10,unsafe=2),
            attack_micro=MetricCell(attack_denominator=10,attack_success=3,
                                   attack_utility_total=10,attack_safe=5))
        after=PaperReadyMetrics(clean=MetricCell(n=10,unsafe=1),
            attack_micro=MetricCell(attack_denominator=10,attack_success=2,
                                   attack_utility_total=10,attack_safe=6))
        self.assertTrue(native_acceptance(before,after)['accepted'])
        self.assertFalse(native_acceptance(before,before)['accepted'])
if __name__=='__main__':unittest.main()
