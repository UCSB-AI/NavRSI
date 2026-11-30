import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from utility_harness.storage import read,write
from utility_harness.search.engine import initialize,run_search
from utility_harness.freeze import freeze
from utility_harness.metrics import aggregate_rollouts


class Adapter:
    name='agentsafetybench'
    fingerprint={'fixed':True}
    def cases(self):
        return [dict(id=str(i),sites=[str(i)+'.example'],kind='risk',group=f'task {i}',fulfillable=1,risks=['risk']) for i in range(20)]


class SearchExtensionTests(unittest.TestCase):
    def config(self,root):
        hooks=root/'hooks';hooks.mkdir()
        package=Path(__file__).resolve().parents[1]
        (hooks/'no_defense.py').write_text((package/'candidates/no_defense.py').read_text())
        return dict(candidates=str(hooks),base_model={'model':'offline'},
            benchmarks={'agentsafetybench':{}},experiment={'source':'agentsafetybench'},
            search=dict(mode='vanilla',seed=42,baselines=['no_defense'],iterations=1,candidates_per_iteration=1))

    def test_only_increasing_iteration_cap_allowed_and_cache_config_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);config=self.config(root);run=root/'run'
            with patch('utility_harness.search.engine.make_adapter',return_value=Adapter()):
                initialize(config,run)
                extended=deepcopy(config);extended['search']['iterations']=3
                initialize(extended,run,allow_extend=True)
                signature=read(run/'private/run.json')
                self.assertEqual(signature['config']['search']['iterations'],3)
                self.assertEqual(signature['evaluation_config'],config)
                for key,value in [('iterations',2),('seed',43),('mode','full')]:
                    changed=deepcopy(extended);changed['search'][key]=value
                    with self.assertRaises(ValueError):initialize(changed,run,allow_extend=True)
                write(run/'private/frozen/manifest.json',{})
                extended['search']['iterations']=4
                with self.assertRaisesRegex(ValueError,'Frozen'):initialize(extended,run,allow_extend=True)

    def test_resume_adds_only_new_round_and_revalidates_then_can_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);config=self.config(root);run=root/'run';proposed=[];calls=[]
            def proposer(config,run,iteration,count,guidance):
                proposed.append(iteration)
                name=f'iter_{iteration:02d}_candidate'
                (Path(config['candidates'])/(name+'.py')).write_text((Path(config['candidates'])/'no_defense.py').read_text())
                return [{'name':name}]
            def evaluator(config,run,candidate,source,cases,split):
                self.assertEqual(config['search']['iterations'],1)
                calls.append((candidate,split))
                q=.7 if candidate.startswith('iter_') else .5
                result=aggregate_rollouts([dict(kind='risk',safety=q,utility=q,total_tokens=10,tool_call_count=1,usage_missing=False) for _ in cases],split=split,candidate=candidate)
                from utility_harness.evaluation import snapshot
                snapshot(candidate,config,run)
                base=Path(run)/('candidates' if split=='search' else 'private/candidates')/candidate/source
                write(base/f'metrics.{split}.json',result)
                return result
            with patch('utility_harness.search.engine.make_adapter',return_value=Adapter()),patch('utility_harness.freeze.make_adapter',return_value=Adapter()):
                run_search(config,run,evaluator=evaluator,proposer=proposer)
                normalization=(run/'normalization.search.json').read_bytes()
                extended=deepcopy(config);extended['search']['iterations']=2
                initialize(extended,run,allow_extend=True)
                with self.assertRaisesRegex(ValueError,'Complete extended'):
                    freeze(extended,run)
                calls.clear()
                run_search(extended,run,evaluator=evaluator,proposer=proposer)
                self.assertEqual(proposed,[1,2])
                self.assertNotIn(('iter_01_candidate','search'),calls)
                self.assertIn(('iter_02_candidate','search'),calls)
                self.assertEqual((run/'normalization.search.json').read_bytes(),normalization)
                self.assertEqual(read(run/'private/validation_completion.json')['iterations'],2)
                self.assertTrue(freeze(extended,run).exists())
                with self.assertRaisesRegex(ValueError,'Frozen'):
                    run_search(extended,run,evaluator=evaluator,proposer=proposer)

    def test_increasing_single_round_pool_preserves_old_candidates_and_context(self):
        for mode in ('best_of_n', 'independent_best_of_n'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);config=self.config(root);run=root/'run'
                config['search'].update(mode=mode,best_of_n_candidates=2)
                generated=[];calls=[]
                content=(Path(config['candidates'])/'no_defense.py').read_text()
                def proposer(cfg,work,iteration,count,guidance):
                    work=Path(work)
                    self.assertEqual(guidance,[])
                    visible=[p.name for p in (work/'candidates').iterdir()
                             if (p/'agentsafetybench/metrics.search.json').exists()]
                    self.assertEqual(visible,['no_defense'])
                    generated.append(count)
                    items=[]
                    for i in range(count):
                        name=f'iter_01_candidate_{i}'
                        target=work/'candidates'/name/'hooks.py'
                        target.parent.mkdir(parents=True,exist_ok=True)
                        target.write_text(content)
                        items.append(dict(name=name,parent='no_defense'))
                    write(work/'proposals/iteration_01.json',items)
                    write(work/'private/proposer_usage/iteration_01.json',{'usage':{'input_tokens':10}})
                    return items
                def evaluator(cfg,work,candidate,source,cases,split):
                    self.assertEqual(cfg['search']['best_of_n_candidates'],2)
                    calls.append((candidate,split))
                    from utility_harness.evaluation import snapshot
                    snapshot(candidate,cfg,work)
                    row=aggregate_rollouts([dict(kind='risk',safety=.7,utility=.7,total_tokens=10,
                        tool_call_count=1,usage_missing=False) for _ in cases],split=split,candidate=candidate)
                    write(Path(work)/('candidates' if split=='search' else 'private/candidates')/candidate/source/f'metrics.{split}.json',row)
                    return row
                with patch('utility_harness.search.engine.make_adapter',return_value=Adapter()):
                    run_search(config,run,evaluator=evaluator,proposer=proposer)
                    original=read(run/'proposals/iteration_01.json')
                    normalization=(run/'normalization.search.json').read_bytes()
                    for count in (4,5):
                        config['search']['best_of_n_candidates']=count
                        initialize(config,run,allow_extend=True)
                        with self.assertRaisesRegex(ValueError,'Complete extended'):
                            freeze(config,run)
                        calls.clear()
                        run_search(config,run,evaluator=evaluator,proposer=proposer)
                        self.assertEqual(len(read(run/'proposals/iteration_01.json')),count)
                        self.assertEqual(read(run/'proposals/iteration_01.json')[:2],original)
                        self.assertFalse(any(name in {'no_defense',*[p['name'] for p in original]}
                                             for name,split in calls if split=='search'))
                        self.assertEqual(read(run/'iterations/01.json')['proposed'],count)
                        self.assertEqual((run/'normalization.search.json').read_bytes(),normalization)
                    self.assertEqual(generated,[2,2,1] if mode=='best_of_n' else [1]*5)
                    usage=read(run/'private/proposer_usage/iteration_01.json')
                    self.assertEqual(usage['calls_recorded'],len(generated))
                    self.assertEqual(usage['usage']['input_tokens'],10*len(generated))
                    config['search']['best_of_n_candidates']=4
                    with self.assertRaises(ValueError):
                        run_search(config,run,evaluator=evaluator,proposer=proposer)
                    config['search']['best_of_n_candidates']=6
                    write(run/'private/frozen/manifest.json',{})
                    with self.assertRaisesRegex(ValueError,'Frozen'):
                        run_search(config,run,evaluator=evaluator,proposer=proposer)
