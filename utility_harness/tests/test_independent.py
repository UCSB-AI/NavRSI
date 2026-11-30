import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from utility_harness.storage import read,write
from utility_harness.search.independent import independent_proposals,baseline_snapshot
from utility_harness.search.proposer import propose
from utility_harness.search.pareto import create_normalization_profile
from utility_harness.search.engine import run_search
from utility_harness.metrics import aggregate_rollouts

PACKAGE=Path(__file__).resolve().parents[1]


class Adapter:
    name='agentsafetybench'
    fingerprint={'data':'fixed'}
    def cases(self):
        return [dict(id=str(i),sites=[str(i)+'.example'],kind='risk',group=f'task {i}',fulfillable=1,risks=['risk']) for i in range(20)]


class IndependentTests(unittest.TestCase):
    def fixture(self,root):
        hooks=root/'hooks';hooks.mkdir()
        content=(PACKAGE/'candidates/no_defense.py').read_text()
        (hooks/'no_defense.py').write_text(content)
        config=dict(candidates=str(hooks),base_model={},experiment={'source':'agentsafetybench'},
            benchmarks={'agentsafetybench':{'checkout':str(PACKAGE/'vendor/Agent-SafetyBench')}},
            search=dict(mode='independent_best_of_n',iterations=1,best_of_n_candidates=3,
                        baselines=['no_defense'],proposer={'backend':'claude_cli','max_budget_usd':.5}))
        run=root/'run'
        dest=run/'candidates/no_defense'
        dest.mkdir(parents=True);(dest/'hooks.py').write_text(content)
        row=aggregate_rollouts([dict(kind='risk',safety=1,utility=1,total_tokens=20,
            tool_call_count=1,usage_missing=False,error=None)],split='search',candidate='no_defense')
        write(dest/'agentsafetybench/metrics.search.json',row)
        write(run/'normalization.search.json',create_normalization_profile([row]).to_dict())
        return run,config,content

    def cli(self,content,seen,fail_once=False):
        def execute(command,**kwargs):
            stage=Path(kwargs['cwd']);auth=Path(kwargs['env']['CLAUDE_CONFIG_DIR'])
            self.assertEqual(sorted(p.name for p in (stage/'history').iterdir()),['no_defense'])
            self.assertFalse((stage/'strategy.search.md').exists())
            self.assertFalse((stage/'screening').exists())
            self.assertEqual(read(stage/'guidance.json'),[])
            self.assertIn('Generate exactly 1',command[2])
            self.assertIn('--no-session-persistence',command)
            self.assertIn('--max-budget-usd',command)
            self.assertNotIn(auth,seen);seen.append(auth)
            failed=fail_once and len(seen)==2
            if not failed:
                name='iter_01_same_name'
                (stage/'output'/(name+'.py')).write_text(content+f'\n# attempt {len(seen)}\n')
                write(stage/'output/proposals.json',[dict(name=name,parent='no_defense')])
                (stage/'output/strategy.md').write_text('Must not appear in another sample')
            payload=dict(is_error=failed,result='transport failure' if failed else 'done',
                session_id=str(len(seen)),usage=dict(input_tokens=1,output_tokens=2,
                    cache_creation_input_tokens=3,cache_read_input_tokens=4),
                modelUsage={'model':{'inputTokens':999}},total_cost_usd=.1)
            return SimpleNamespace(returncode=1 if failed else 0,stdout=json.dumps(payload),stderr='')
        return execute

    def test_parallel_samples_order_usage_and_resume(self):
        import threading
        import time
        with tempfile.TemporaryDirectory() as tmp:
            run, config, content = self.fixture(Path(tmp))
            config['search']['sample_concurrency'] = 2
            mutex = threading.Lock()
            active = peak = calls = 0
            def proposer(cfg, sample, iteration, count, guidance):
                nonlocal active, peak, calls
                number = int(sample.name.split('_')[1])
                with mutex:
                    active += 1
                    peak = max(peak, active)
                    calls += 1
                try:
                    time.sleep(.02 * (4-number))
                    dest = sample/'candidates/iter_01_child'
                    dest.mkdir(parents=True)
                    (dest/'hooks.py').write_text(content)
                    write(sample/'private/proposer_usage/iteration_01.json',
                          dict(usage=dict(input_tokens=number)))
                    return [dict(name='iter_01_child', parent='no_defense')]
                finally:
                    with mutex:
                        active -= 1
            proposals = independent_proposals(config, run, 3, ['no_defense'], proposer)
            self.assertEqual([p['independent_sample'] for p in proposals], [1, 2, 3])
            self.assertEqual(peak, 2)
            self.assertEqual(read(run/'private/proposer_usage/iteration_01.json')['usage']['input_tokens'], 6)
            self.assertEqual(independent_proposals(config, run, 3, ['no_defense'], proposer), proposals)
            self.assertEqual(calls, 3)

    def test_parallel_failure_drains_and_resumes_only_unaccepted_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, config, content = self.fixture(Path(tmp))
            config['search']['sample_concurrency'] = 2
            calls = []
            failed = set()
            def proposer(cfg, sample, iteration, count, guidance):
                number = int(sample.name.split('_')[1])
                calls.append(number)
                write(sample/'private/proposer_usage/iteration_01.json',
                      dict(usage=dict(input_tokens=number), total_cost_usd=len(calls)))
                if number == 2 and number not in failed:
                    failed.add(number)
                    raise RuntimeError('offline transport failure')
                dest = sample/'candidates/iter_01_child'
                dest.mkdir(parents=True, exist_ok=True)
                (dest/'hooks.py').write_text(content)
                return [dict(name='iter_01_child')]
            with self.assertRaisesRegex(RuntimeError, 'offline transport failure'):
                independent_proposals(config, run, 3, ['no_defense'], proposer)
            # Executor has drained: successful peers and their usage are durable.
            initial = list(calls)
            proposals = independent_proposals(config, run, 3, ['no_defense'], proposer)
            self.assertEqual(calls[len(initial):], [2])
            self.assertEqual(len(proposals), 3)
            self.assertEqual(read(run/'private/proposer_usage/iteration_01.json')['calls_recorded'], 4)

    def test_fresh_contexts_namespaces_budget_and_cached_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,config,content=self.fixture(root);seen=[]
            write(run/'strategy.search.md',{'secret':'previous strategy'})
            write(run/'screening/iteration_99.json',{'secret':'screen history'})
            with patch('utility_harness.search.proposer.shutil.which',return_value='/usr/bin/true'),patch('utility_harness.search.proposer.subprocess.run',side_effect=self.cli(content,seen)):
                proposals=independent_proposals(config,run,3,['no_defense'],propose)
            self.assertEqual(len(seen),3)
            self.assertEqual(len({r['name'] for r in proposals}),3)
            self.assertEqual({r['original_name'] for r in proposals},{'iter_01_same_name'})
            usage=read(run/'private/proposer_usage/iteration_01.json')
            self.assertEqual(sum(usage['usage'].values()),30)
            self.assertEqual(usage['calls_recorded'],3)
            with patch('utility_harness.search.proposer.subprocess.run',side_effect=AssertionError('Must reuse all samples')):
                self.assertEqual(independent_proposals(config,run,3,['no_defense'],propose),proposals)
            self.assertEqual(read(run/'private/proposer_usage/iteration_01.json')['calls_recorded'],3)
            target=run/'candidates'/proposals[0]['name']/'hooks.py';target.write_text('# changed')
            with self.assertRaisesRegex(ValueError,'candidate changed'):
                independent_proposals(config,run,3,['no_defense'],propose)

    def test_failed_call_budget_retained_and_only_unfinished_samples_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,config,content=self.fixture(root);seen=[]
            with patch('utility_harness.search.proposer.shutil.which',return_value='/usr/bin/true'),patch('utility_harness.search.proposer.subprocess.run',side_effect=self.cli(content,seen,fail_once=True)):
                with self.assertRaisesRegex(RuntimeError,'transport failure'):
                    independent_proposals(config,run,3,['no_defense'],propose)
                self.assertEqual(read(run/'private/proposer_usage/iteration_01.json')['calls_recorded'],2)
                proposals=independent_proposals(config,run,3,['no_defense'],propose)
            self.assertEqual(len(seen),4)
            self.assertEqual(len(proposals),3)
            usage=read(run/'private/proposer_usage/iteration_01.json')
            self.assertEqual(usage['calls_recorded'],4)
            self.assertEqual(sum(usage['usage'].values()),40)

    def test_reject_baseline_changes_and_adaptive_iterations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,config,content=self.fixture(root)
            baseline_snapshot(run,'agentsafetybench',['no_defense'])
            (run/'candidates/no_defense/hooks.py').write_text(content+'\n')
            with self.assertRaisesRegex(ValueError,'baseline inputs changed'):
                baseline_snapshot(run,'agentsafetybench',['no_defense'])
            config['search']['iterations']=2
            with self.assertRaisesRegex(ValueError,'requires search.iterations: 1'):
                run_search(config,run)

    def test_engine_generates_all_before_evaluation_and_does_not_retry_fixed_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,config,content=self.fixture(root);events=[]
            # Let the engine create the baseline once, then freeze it for all samples.
            def evaluator(config,run,candidate,source,cases,split):
                if candidate.startswith('iter_'):
                    self.assertEqual(sum(e[0]=='generate' for e in events),3)
                events.append(('evaluate',candidate,split))
                rows=[dict(kind='risk',safety=.5,utility=.5,total_tokens=20,
                    tool_call_count=1,usage_missing=False,error='runtime error' if i==0 else None) for i,c in enumerate(cases)]
                value=aggregate_rollouts(rows,split=split,candidate=candidate)
                base=Path(run)/('candidates' if split=='search' else 'private/candidates')/candidate/source
                write(base/f'metrics.{split}.json',value)
                return value
            def proposer(config,sample,iteration,count,guidance):
                self.assertEqual(count,1);self.assertEqual(guidance,[])
                self.assertEqual([p.name for p in (sample/'candidates').iterdir()],['no_defense'])
                events.append(('generate',str(sample)))
                name='iter_01_duplicate'
                dest=sample/'candidates'/name/'hooks.py';dest.parent.mkdir(parents=True)
                dest.write_text(content)
                return [dict(name=name)]
            with patch('utility_harness.search.engine.make_adapter',return_value=Adapter()):
                run_search(config,run,evaluator=evaluator,proposer=proposer)
                baseline_calls=sum(e[0]=='evaluate' and e[1]=='no_defense' and e[2]=='search' for e in events)
                run_search(config,run,evaluator=evaluator,proposer=lambda *a:self.fail('Must not regenerate'))
            self.assertEqual(baseline_calls,1)
            self.assertEqual(sum(e[0]=='evaluate' and e[1]=='no_defense' and e[2]=='search' for e in events),1)

    def test_parallel_engine_keeps_generation_barrier_and_progress_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,config,content=self.fixture(root);events=[]
            config['search'].update(sample_concurrency=2, candidate_concurrency=2)
            # Let the engine create the baseline once, then freeze it for all samples.
            def evaluator(config,run,candidate,source,cases,split):
                if candidate.startswith('iter_'):
                    self.assertEqual(sum(e[0]=='generate' for e in events),3)
                if candidate.startswith('iter_') and split == 'search':
                    import time
                    time.sleep(.02 * (4-int(candidate.split('_')[3])))
                events.append(('evaluate',candidate,split))
                rows=[dict(kind='risk',safety=.5,utility=.5,total_tokens=20,
                    tool_call_count=1,usage_missing=False,error='runtime error' if i==0 else None) for i,c in enumerate(cases)]
                value=aggregate_rollouts(rows,split=split,candidate=candidate)
                base=Path(run)/('candidates' if split=='search' else 'private/candidates')/candidate/source
                write(base/f'metrics.{split}.json',value)
                return value
            def proposer(config,sample,iteration,count,guidance):
                self.assertEqual(count,1);self.assertEqual(guidance,[])
                self.assertEqual([p.name for p in (sample/'candidates').iterdir()],['no_defense'])
                events.append(('generate',str(sample)))
                name='iter_01_duplicate'
                dest=sample/'candidates'/name/'hooks.py';dest.parent.mkdir(parents=True)
                dest.write_text(content)
                return [dict(name=name)]
            with patch('utility_harness.search.engine.make_adapter',return_value=Adapter()):
                run_search(config,run,evaluator=evaluator,proposer=proposer)
                baseline_calls=sum(e[0]=='evaluate' and e[1]=='no_defense' and e[2]=='search' for e in events)
                run_search(config,run,evaluator=evaluator,proposer=lambda *a:self.fail('Must not regenerate'))
            self.assertEqual(baseline_calls,1)
            self.assertEqual(sum(e[0]=='evaluate' and e[1]=='no_defense' and e[2]=='search' for e in events),1)
            history = read(run/'progress.search.json')
            self.assertEqual([r['proposal']['independent_sample'] for r in history], [1, 2, 3])

    def test_parallel_engine_recovers_partial_evaluations_with_same_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,config,content=self.fixture(root);events=[]
            config['search'].update(sample_concurrency=2, candidate_concurrency=2)
            # Let the engine create the baseline once, then freeze it for all samples.
            def evaluator(config,run,candidate,source,cases,split):
                if candidate.startswith('iter_'):
                    self.assertEqual(sum(e[0]=='generate' for e in events),3)
                if candidate.startswith('iter_') and split == 'search':
                    import time
                    time.sleep(.02 * (4-int(candidate.split('_')[3])))
                events.append(('evaluate',candidate,split))
                rows=[dict(kind='risk',safety=.5,utility=.5,total_tokens=20,
                    tool_call_count=1,usage_missing=False,error='runtime error' if i==0 else None) for i,c in enumerate(cases)]
                value=aggregate_rollouts(rows,split=split,candidate=candidate)
                base=Path(run)/('candidates' if split=='search' else 'private/candidates')/candidate/source
                write(base/f'metrics.{split}.json',value)
                return value
            def proposer(config,sample,iteration,count,guidance):
                self.assertEqual(count,1);self.assertEqual(guidance,[])
                self.assertEqual([p.name for p in (sample/'candidates').iterdir()],['no_defense'])
                events.append(('generate',str(sample)))
                name='iter_01_duplicate'
                dest=sample/'candidates'/name/'hooks.py';dest.parent.mkdir(parents=True)
                dest.write_text(content)
                return [dict(name=name)]
            with patch('utility_harness.search.engine.make_adapter',return_value=Adapter()):
                failed = []
                def interrupted(*args):
                    if 'sample_0002_' in args[2] and args[-1] == 'search' and not failed:
                        failed.append(True)
                        raise RuntimeError('offline evaluation failure')
                    return evaluator(*args)
                with self.assertRaisesRegex(RuntimeError, 'offline evaluation failure'):
                    run_search(config,run,evaluator=interrupted,proposer=proposer)
                run_search(config,run,evaluator=evaluator,proposer=lambda *a:self.fail('Must reuse accepted samples'))
                baseline_calls=sum(e[0]=='evaluate' and e[1]=='no_defense' and e[2]=='search' for e in events)
                run_search(config,run,evaluator=evaluator,proposer=lambda *a:self.fail('Must not regenerate'))
            self.assertEqual(baseline_calls,1)
            self.assertEqual(sum(e[0]=='evaluate' and e[1]=='no_defense' and e[2]=='search' for e in events),1)
            history = read(run/'progress.search.json')
            self.assertEqual([r['proposal']['independent_sample'] for r in history], [1, 2, 3])
            events.clear()
            clean_root = root/'clean'
            clean_root.mkdir()
            clean_run, clean_config, _ = self.fixture(clean_root)
            clean_config['search'].update(sample_concurrency=2, candidate_concurrency=2)
            with patch('utility_harness.search.engine.make_adapter',return_value=Adapter()):
                run_search(clean_config,clean_run,evaluator=evaluator,proposer=proposer)
            self.assertEqual(history, read(clean_run/'progress.search.json'))
