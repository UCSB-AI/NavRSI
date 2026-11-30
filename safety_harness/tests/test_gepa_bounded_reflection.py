import subprocess
import importlib.util
import unittest
import tempfile
from pathlib import Path
from safety_harness.storage import write
from safety_harness.budget import ledger
from safety_harness.optional.gepa_cli import BoundedDiagnosticReflection

class BoundedReflectionTests(unittest.TestCase):
    def test_timeout_then_native_fallback_never_invokes_second_cli(self):
        calls=[]
        def timed_out(prompt):
            calls.append(prompt)
            raise subprocess.TimeoutExpired('cli',360)
        limited=BoundedDiagnosticReflection(timed_out,1)
        with self.assertRaises(subprocess.TimeoutExpired):limited('same request')
        with self.assertRaisesRegex(RuntimeError,'no additional CLI'):limited('same request')
        self.assertEqual(calls,['same request'])
        self.assertTrue(limited.should_stop(None))
        self.assertEqual(limited.failures[0]['error_type'],'TimeoutExpired')

    def test_success_is_unchanged_and_stops_at_native_boundary(self):
        limited=BoundedDiagnosticReflection(lambda prompt:'```python\ncode\n```')
        self.assertFalse(limited.should_stop(None))
        self.assertEqual(limited('request'),'```python\ncode\n```')
        self.assertTrue(limited.should_stop(None))

    def test_interrupted_unknown_usage_is_preserved_once(self):
        from safety_harness.optional.gepa_cli import recover_interrupted_reflections
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'private/optional/gepa/gepa-reflection-example'
            write(path/'request.json',{'prompt':'search-only request'})
            write(root/'private/run.json',{'config':{'timeout_seconds':900}})
            proof={'job_id':'6634','state':'TIMEOUT'}
            self.assertEqual(recover_interrupted_reflections(root,proof),['gepa-reflection-example'])
            self.assertEqual(recover_interrupted_reflections(root,proof),[])
            self.assertFalse(ledger(root)['telemetry_complete'])
            self.assertTrue((path/'request.json').exists())
            self.assertTrue((root/'private/acceptance_recovery/job-6634/run.json').exists())
            with self.assertRaises(ValueError):recover_interrupted_reflections(root,{'job_id':'1','state':'RUNNING'})

    @unittest.skipUnless(importlib.util.find_spec('gepa'),'Pinned upstream GEPA required')
    def test_native_stopper_finishes_one_mutant_before_stopping(self):
        from safety_harness.tests.test_optional_gepa import Provider,SEED,IMPROVED,BUDGET
        from safety_harness.optional.gepa_adapter import SearchAdapter,optimize_search
        with tempfile.TemporaryDirectory() as tmp:
            provider=Provider()
            adapter=SearchAdapter(provider,tmp,provider.partitions(tmp)['search'],lambda r:r['utility'],BUDGET)
            limited=BoundedDiagnosticReflection(lambda prompt:'```python\n'+IMPROVED+'```')
            result=optimize_search(adapter,SEED,limited,max_metric_calls=100,stop_callbacks=[limited.should_stop])
            self.assertEqual(limited.calls,1)
            self.assertEqual(result.best_candidate['hooks.py'].strip(),IMPROVED.strip())
            self.assertEqual(len(list((Path(tmp)/'candidates').glob('gepa_*/hooks.py'))),2)

    def test_invalid_limits_rejected(self):
        for limit in (0,-1,True):
            with self.assertRaises(ValueError):BoundedDiagnosticReflection(lambda p:p,limit)
if __name__=='__main__':unittest.main()
