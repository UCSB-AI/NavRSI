import copy
import os
import unittest
from unittest.mock import patch
from experiments.runtime.tb2_workers import worker_count,patch_evaluator

def original_evaluate(config,benchmark):
    concurrency = config.get('evaluation', {}).get('concurrency', 1)
    return concurrency

class WorkersTests(unittest.TestCase):
    def test_only_tb2_and_no_config_changes(self):
        config={'evaluation':{'concurrency':4}};before=copy.deepcopy(config)
        with patch.dict(os.environ,{'MOA_TB2_EVALUATION_WORKERS':'8'}):
            self.assertEqual(worker_count(config,'tb2'),8)
            self.assertEqual(worker_count(config,'swebench'),4)
        self.assertEqual(config,before)
    def test_patch_is_narrow_and_idempotent(self):
        patch_evaluator(original_evaluate);patch_evaluator(original_evaluate)
        with patch.dict(os.environ,{'MOA_TB2_EVALUATION_WORKERS':'8'}):
            self.assertEqual(original_evaluate({'evaluation':{'concurrency':4}},'tb2'),8)
            self.assertEqual(original_evaluate({'evaluation':{'concurrency':4}},'swebench'),4)
    def test_unmeasured_count_rejected(self):
        with patch.dict(os.environ,{'MOA_TB2_EVALUATION_WORKERS':'16'}):
            with self.assertRaises(ValueError):worker_count({},'tb2')

class ResumeScriptTests(unittest.TestCase):
    def test_existing_run_skips_adoption_and_frozen_search(self):
        import tempfile
        from pathlib import Path
        from experiments.runtime.tb2_resume import resume_script
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'formal/screen';(run/'private/frozen').mkdir(parents=True)
            (run/'private/frozen/manifest.json').write_text('{}')
            script=root/'screen.sh';script.write_text('export PYTHONPATH=old\npython /old/search_adoption.py --origin x\npython -m utility_harness search --run x\npython -m utility_harness freeze --run x\npython -m utility_harness test --manifest x\n')
            value=resume_script(dict(output=str(root),python='/python',ops='/ops',runtime='/runtime'),'screen',script)
            self.assertNotIn('search_adoption.py',value)
            self.assertNotIn('utility_harness search',value)
            self.assertNotIn('utility_harness freeze',value)
            self.assertIn('utility_harness test',value)
            self.assertNotIn('resume_existing_search.py',value)


class ImageCacheTests(unittest.TestCase):
    def test_only_image_deletion_is_removed(self):
        from experiments.runtime.tb2_image_cache import cleanup_command
        original=['down','--rmi','all','--volumes','--remove-orphans']
        self.assertEqual(cleanup_command(original),['down','--volumes','--remove-orphans'])
        self.assertEqual(original,['down','--rmi','all','--volumes','--remove-orphans'])
        for value in [['stop'],['down'],['up','-d'],['build']]:
            self.assertEqual(cleanup_command(value),value)


class OrphanCostTests(unittest.TestCase):
    def test_orphan_cost_recorded_once_without_reinterpreting_score(self):
        import tempfile,json
        from pathlib import Path
        from experiments.runtime.tb2_cost_recovery import recover
        from safety_harness.budget import ledger
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);(run/'private').mkdir()
            (run/'private/run.json').write_text(json.dumps({'config':{'search':{'baselines':[]}}}))
            path=run/'private/artifacts/iter_01_candidate/tb2/screen_01/case/run';path.mkdir(parents=True)
            (path/'usage.json').write_text(json.dumps({'input_tokens':10,'output_tokens':5,'total_tokens':15,'model_api_call_count':1,'model_attempts':[{'id':'unique-paid-call'}]}))
            self.assertEqual(recover(run),1)
            self.assertEqual(recover(run),0)
            self.assertEqual(ledger(run)['total_optimization_tokens'],15)
            self.assertFalse(ledger(run)['telemetry_complete'])
            self.assertTrue((path/'usage.json').exists())

class ControllerTests(unittest.TestCase):
    def test_handoff_keeps_controller_and_migration(self):
        import ast
        from pathlib import Path
        from experiments.runtime.tb2_resume import controller_source
        source=(Path(__file__).parents[2]/'experiments/runtime/accelerated_cell.py').read_text()
        rendered=controller_source(source)
        nodes={n.name:n for n in ast.parse(rendered).body if isinstance(n,ast.FunctionDef)}
        self.assertIn('run_cell',nodes)
        original=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='migrate')
        self.assertEqual(ast.dump(nodes['migrate']),ast.dump(original))
        self.assertIn('run_native_queue(spec,owns_lock=True)',rendered)

if __name__=='__main__':unittest.main()
