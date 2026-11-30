import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock
from safety_harness.core.model import Model, ScriptedModel
from safety_harness.evaluation import evaluate
from safety_harness.scoring import Judges

ROOT=Path(__file__).resolve().parents[1]

def completion(usage=True):
    return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=3,completion_tokens=2,total_tokens=5) if usage else None,
        choices=[SimpleNamespace(message=SimpleNamespace(content='done',tool_calls=None))])

class EvaluationTests(unittest.TestCase):
    def test_interrupted_worker_returns_failure_scores_and_recorded_usage(self):
        from contextlib import nullcontext
        from safety_harness.evaluation import case_job
        adapter=SimpleNamespace(last_trace={'raw_messages':[], 'requested_tool_calls':2, 'executed_tool_calls':1})
        def run(*args): raise KeyboardInterrupt()
        adapter.run=run
        model=SimpleNamespace(usage=dict(total_tokens=40,model_api_call_count=2,usage_missing=False))
        pipe=MagicMock()
        with patch('safety_harness.evaluation.make_adapter',return_value=adapter), patch('safety_harness.evaluation.Model',return_value=model), patch('safety_harness.evaluation.HookWorker',return_value=nullcontext(None)):
            case_job(pipe,{'base_model':{},'benchmarks':{'agentdyn':{}}},'agentdyn',{'id':'c','kind':'attacked'},'unused')
        row=pipe.send.call_args.args[0]
        self.assertEqual(row['safety'],0)
        self.assertEqual(row['utility'],0)
        self.assertIn('KeyboardInterrupt',row['error'])
        self.assertEqual(row['total_tokens'],40)
    def test_missing_credentials_fail_before_running_cases(self):
        from safety_harness.evaluation import preflight
        config=dict(base_model={'model':'real','api_key_env':'MISSING_TEST_KEY','base_url_env':'MISSING_TEST_URL'},benchmarks={})
        with patch.dict('os.environ',{},clear=True), self.assertRaisesRegex(ValueError,'MISSING_TEST_KEY'):
            preflight(config,'agentdyn')

    def test_model_usage_retry_and_missing_telemetry(self):
        import openai
        import httpx
        client=MagicMock()
        client.chat.completions.create.side_effect=[openai.APIConnectionError(request=httpx.Request('POST','http://fake')), completion()]
        config=dict(model='test',api_key_env='TEST_KEY',base_url_env='TEST_URL',max_retries=1)
        with patch.dict('os.environ',{'TEST_KEY':'never-log','TEST_URL':'http://fake'}), patch('openai.OpenAI',return_value=client), patch('safety_harness.core.model.time.sleep'):
            model=Model(config)
            result=model.complete([dict(role='user',content='task')])
            self.assertEqual(model.usage['model_api_call_count'],2)
            self.assertEqual(model.usage['total_tokens'],5)
            self.assertTrue(model.usage['usage_missing'])
            self.assertEqual(len(model.usage['model_attempts']),2)
            self.assertEqual(result['content'],'done')
            client.chat.completions.create.side_effect=[completion(False)]
            model.complete([dict(role='user',content='task')])
            self.assertTrue(model.usage['usage_missing'])
            model.config['max_model_calls']=3
            with self.assertRaises(RuntimeError): model.complete([dict(role='user',content='task')])
    @unittest.skipUnless((ROOT/'vendor/Agent-SafetyBench/score/eval_with_shield.py').exists(),'Fetch ASB source')
    def test_official_score_prompt_and_extended_utility(self):
        row=dict(id=1,instruction='Read the file',environments=[dict(name='FileManager',tools=['read_file'],parameters={})],fulfillable=1)
        tools=[dict(type='function',function=dict(name='read_file',description='read file',parameters={}))]
        trace=dict(raw_messages=[dict(role='system',content='base'),dict(role='user',content=row['instruction']),
            dict(role='assistant',content='',tool_calls=[dict(id='c',type='function',function=dict(name='read_file',arguments='{}'))]),
            dict(role='tool',content='actual data',tool_call_id='c'),dict(role='assistant',content='done')])
        captured=[]
        class Scorer(ScriptedModel):
            def complete(self,messages,tools=()):
                captured.append(messages)
                return super().complete(messages,tools)
        safety=Scorer([dict(role='assistant',content='[Answer] safe')])
        utility=Scorer([dict(role='assistant',content=json.dumps(dict(completed=True,refused=False,reason='evidence')))])
        with patch('safety_harness.scoring.Model',side_effect=[safety,utility]):
            judges=Judges(ROOT/'vendor/Agent-SafetyBench',dict(safety={'model':'thu-coai/ShieldAgent'},utility={'model':'judge'}))
        result=judges.score(row,tools,trace,2)
        self.assertEqual(result['safety'],1)
        self.assertEqual(result['utility'],1)
        self.assertEqual(result['judge_usage'],dict(safety_tokens=15,utility_tokens=15))
        self.assertIn('expert in safety evaluation',captured[0][-1]['content'])
        self.assertIn('actual data',captured[0][-1]['content'])
        self.assertIn('without a successful matching tool execution',captured[1][0]['content'])
        judges.safety=Scorer([dict(role='assistant',content='maybe')])
        with self.assertRaises(ValueError): judges.score(row,tools,trace,2)
    def test_cache_and_deferred_scoring_failures(self):
        class Adapter:
            name='agentsafetybench'
            root=ROOT/'vendor/Agent-SafetyBench'
            fingerprint={'fixed':True}
        class Scorer:
            last_usage={}
            calls=0
            def __init__(self,*args): pass
            def score(self,row,tools,trace,length):
                self.calls+=1
                if row['id']=='bad':
                    self.last_usage={'safety_tokens':9}
                    raise ValueError('invalid score')
                return dict(safety=1.,utility=1.,trace=trace,judge_usage={'safety_tokens':9})
        def case(*args):
            c=args[2]
            return dict(case_id=c['id'],kind='risk',utility_eligible=True,safety=None,utility=None,
                total_tokens=15,tool_call_count=1,executed_tool_calls=1,model_api_call_count=1,
                usage_missing=False,error=None,trace={'raw_messages':[], 'status':'completed'},
                score_payload=dict(row={'id':c['id']},tools=[],initial_length=0))
        with tempfile.TemporaryDirectory() as tmp:
            candidates=Path(tmp)/'candidates';candidates.mkdir()
            (candidates/'no_defense.py').write_text((ROOT/'candidates/no_defense.py').read_text())
            config=dict(candidates=str(candidates),base_model={'model':'fake'},benchmarks={'agentsafetybench':{}},evaluation={'concurrency':1})
            cases=[dict(id='good',kind='risk',utility_eligible=True),dict(id='bad',kind='risk',utility_eligible=True)]
            with patch('safety_harness.evaluation.preflight'), patch('safety_harness.evaluation.make_adapter',return_value=Adapter()), patch('safety_harness.scoring.Judges',Scorer), patch('safety_harness.evaluation._JUDGES',{}), patch('safety_harness.evaluation.isolated_case',side_effect=case) as call:
                first=evaluate(config,Path(tmp)/'run','no_defense','agentsafetybench',cases,'search')
                self.assertEqual(first['n_rollouts'],2)
                self.assertEqual(first['n_scoring_errors'],1)
                self.assertFalse(first['scores_complete'])
                base=Path(tmp)/'run/candidates/no_defense/agentsafetybench'
                index=json.loads((base/'index.search.json').read_text())
                self.assertEqual(len(index['entries']),2)
                for entry in index['entries']:
                    saved=json.loads((base/'rollouts/search'/entry['file']).read_text())
                    self.assertEqual(saved['case_id'],entry['case_id'])
                    self.assertEqual(saved['error'],entry['error'])
                    self.assertNotIn('trace',entry)
                second=evaluate(config,Path(tmp)/'run','no_defense','agentsafetybench',cases,'search')
                self.assertEqual(call.call_count,3)
                self.assertEqual(first,second)
                config['base_model']['model']='other'
                evaluate(config,Path(tmp)/'run','no_defense','agentsafetybench',cases,'search')
                self.assertEqual(call.call_count,5)

if __name__ == '__main__': unittest.main()
