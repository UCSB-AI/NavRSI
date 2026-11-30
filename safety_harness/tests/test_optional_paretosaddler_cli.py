import asyncio
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safety_harness.budget import ledger
from safety_harness.storage import write
from safety_harness.optional.paretosaddler_cli import ClaudeCLIProvider

BUDGET=dict(cap_tokens=10000,atomic_stage_estimate_tokens=100,calibration_id='synthetic-only')
CONFIG=dict(base_model={},benchmarks={},search={'proposer':{'backend':'claude_cli','model':'claude-opus-5-5'}})

@unittest.skipUnless(importlib.util.find_spec('autosaddler'),'Requires pinned native source')
class CLIProviderTests(unittest.TestCase):
    def request(self,root):
        from autosaddler.v2.prompting.models import SessionSpec,SessionRequest
        return SessionRequest(session_id='session',operation_id='native-op-1',workspace=root,timeout_seconds=30,
            spec=SessionSpec(kind='reflect',system_context='Native Pareto policy only',task_prompt='native prompt',
                skills={},workspace_files={'evidence.json':'{}'},capabilities=frozenset({'read_workspace'}),
                output_schema={'type':'object','properties':{'lessons':{'type':'array'}},'required':['lessons'],'additionalProperties':False}))
    def test_native_schema_usage_and_replay_preserve_paid_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);provider=ClaudeCLIProvider(CONFIG,root,BUDGET);request=self.request(root)
            calls=[]
            def transport(payload,settings,folder,attempt):
                calls.append(payload)
                self.assertEqual(payload['role'],'paretosaddler_reflect')
                self.assertIn('Native Pareto policy only',payload['prompt'])
                self.assertNotIn('criticizer',payload['prompt'])
                usage={'input_tokens':7,'output_tokens':3,'cache_creation_input_tokens':2,'cache_read_input_tokens':4}
                write(folder/'cli_001.json',{'usage':usage})
                return {'lessons':[]},usage,False
            with patch('safety_harness.optional.paretosaddler_cli.RoleRunner.claude',side_effect=transport):
                result=asyncio.run(provider.run(request));second=asyncio.run(provider.run(request))
            self.assertEqual(result.status,'completed');self.assertEqual(len(calls),1)
            self.assertEqual(result.usage[0].input_tokens,13)
            self.assertEqual(result.usage[0].cached_input_tokens,4)
            self.assertEqual(ledger(root)['total_optimization_tokens'],16)
            self.assertEqual(second.raw_response,result.raw_response)
    def test_failed_paid_call_preserves_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);provider=ClaudeCLIProvider(CONFIG,root,BUDGET)
            def transport(payload,settings,folder,attempt):
                write(folder/'cli_001.json',{'usage':{'input_tokens':7,'output_tokens':3}})
                raise RuntimeError('failed after paying')
            with patch('safety_harness.optional.paretosaddler_cli.RoleRunner.claude',side_effect=transport):
                with self.assertRaisesRegex(RuntimeError,'failed after paying'):asyncio.run(provider.run(self.request(root)))
            self.assertEqual(ledger(root)['total_optimization_tokens'],10)
    def test_no_unapproved_capabilities(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);request=self.request(root)
            request=replace(request,spec=replace(request.spec,capabilities=frozenset({'network'})))
            with self.assertRaises(ValueError):asyncio.run(ClaudeCLIProvider(CONFIG,root,BUDGET).run(request))
if __name__=='__main__':unittest.main()
