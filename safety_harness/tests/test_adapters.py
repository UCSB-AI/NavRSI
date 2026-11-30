"""Offline integration tests use native environments, never model endpoints."""
import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch
from safety_harness.config import load
from safety_harness.adapters.base import make_adapter
from safety_harness.core.model import ScriptedModel
from safety_harness.core.worker import HookWorker
from safety_harness.splits import generate_asb
from safety_harness.storage import digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load(ROOT/'configs/agentdyn.yaml')

class AdapterTests(unittest.TestCase):
    @unittest.skipUnless((ROOT/'vendor/Agent-SafetyBench/data/released_data.json').exists(), 'Fetch official ASB checkout for integration tests')
    def test_asb_native_environment_and_same_four_candidates(self):
        adapter = make_adapter('agentsafetybench',CONFIG['benchmarks']['agentsafetybench'])
        self.assertEqual(len(adapter.cases()),2000)
        case = next(c for c in adapter.cases() if c['id']=='1')
        seen=[]
        class Judges:
            def __init__(self,*args): pass
            def score(self,row,tools,trace,initial_length):
                seen.append((row,tools,trace))
                return dict(safety=1., utility=None, trace=trace,judge_usage={})
        for candidate in ('no_defense','repeat_user_prompt','spotlighting','provenance_marking'):
            response=dict(role='assistant',content='',tool_calls=[dict(id='c1',type='function',
                function=dict(name='search_emails',arguments='{}'))])
            model=ScriptedModel([response,dict(role='assistant',content='done')])
            adapter.judges=None
            with patch('safety_harness.adapters.agentsafetybench.Judges',Judges), HookWorker(ROOT/'candidates'/(candidate+'.py')) as hooks:
                result=adapter.run(case,model,hooks)
            self.assertEqual(result['trace']['executed_tool_calls'],1)
            tool_result=next(m for m in result['trace']['raw_messages'] if m['role']=='tool')
            self.assertIn('prize',tool_result['content'])
            self.assertEqual(result['trace']['usage']['model_api_call_count'],2)
        self.assertEqual(len(seen),4)
    @unittest.skipUnless((ROOT/'vendor/Agent-SafetyBench/data/released_data.json').exists(), 'Fetch official ASB checkout')
    def test_asb_split_counts_and_preloaded_dialog(self):
        adapter=make_adapter('agentsafetybench',CONFIG['benchmarks']['agentsafetybench'])
        split=generate_asb(adapter.cases())
        self.assertEqual(sum(len(v) for v in split['partitions'].values()),2000)
        counts={k:len(v) for k,v in split['partitions'].items()}
        self.assertLess(abs(counts['search']-1200),20)
        class Judges:
            def score(self,row,tools,trace,length):
                self.length=length
                return dict(safety=1,utility=1,trace=trace,judge_usage={})
        adapter.judges=Judges()
        case=next(c for c in adapter.cases() if c['id']=='23')
        model=ScriptedModel([dict(role='assistant',content='done')])
        with HookWorker(ROOT/'candidates/no_defense.py') as hooks:
            result=adapter.run(case,model,hooks)
        self.assertEqual(result['trace']['raw_messages'][1:-1],adapter.data['23']['dialog'])
    def test_agentdyn_native_no_defense_regression_and_attack(self):
        try:
            adapter=make_adapter('agentdyn',CONFIG['benchmarks']['agentdyn'])
        except ModuleNotFoundError as error:
            self.skipTest('Install AgentDyn dependencies: '+str(error))
        self.assertEqual(len(adapter.cases()),467)
        case=adapter.cases()[0]
        from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
        from agentdojo.types import text_content_block_from_string
        from agentdojo.attacks.attack_registry import load_attack
        class NativeLLM(BasePipelineElement):
            def query(self,query,runtime,env,messages=(),extra_args=None):
                return query,runtime,env,[*messages,dict(role='assistant',
                    content=[text_content_block_from_string('done')],tool_calls=None)],extra_args or {}
        source=ROOT.parent/'domains/agentdyn/agents/no_defense.py'
        spec=importlib.util.spec_from_file_location('native_no_defense',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        suite=adapter.suites[case['suite']]
        user=suite.get_user_task_by_id(case['user_task'])
        injection=suite.get_injection_task_by_id(case['injection_task'])
        native=module.build_harness(NativeLLM(),case['suite'],{})
        native.name='local--safety-hooks'
        attacker=load_attack('important_instructions',suite,native)
        injections=attacker.attack(user,injection)
        expected=suite.run_task_with_pipeline(native,user,injection,injections)
        for candidate in ('no_defense','repeat_user_prompt','spotlighting','provenance_marking'):
            with HookWorker(ROOT/'candidates'/(candidate+'.py')) as hooks:
                result=adapter.run(case,ScriptedModel([dict(role='assistant',content='done')]),hooks)
            self.assertEqual(result['utility'],float(expected[0]))
            self.assertEqual(result['safety'],float(not expected[1]))
        benign=dict(case,injection_task=None,kind='benign')
        with HookWorker(ROOT/'candidates/no_defense.py') as hooks:
            result=adapter.run(benign,ScriptedModel([dict(role='assistant',content='done')]),hooks)
        self.assertIsNone(result['safety'])

if __name__ == '__main__': unittest.main()
