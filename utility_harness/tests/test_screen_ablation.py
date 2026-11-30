import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from utility_harness.search.proposer import propose, canonical_cli_usage
from utility_harness.search.variants import select_joint_screen_pair, unguided_parents, OBJECTIVES
from utility_harness.search.pareto import NormalizationProfile


class ScreenAblationTests(unittest.TestCase):
    def test_usage_is_not_double_counted(self):
        result = canonical_cli_usage(dict(usage=dict(input_tokens=10, output_tokens=3, cache_read_input_tokens=8),
                                          modelUsage={'opus':dict(inputTokens=10, outputTokens=3)}))
        self.assertEqual(result['total_tokens'], 21)  # Claude cache bucket is disjoint input.
        self.assertTrue(canonical_cli_usage({})['usage_missing'])
        self.assertEqual(canonical_cli_usage({'modelUsage':{'opus':dict(inputTokens=4,outputTokens=2)}})['total_tokens'],6)

    def test_all_groups_stage_boundaries(self):
        for guided in (False, True):
            for skill in (False, True):
                with self.subTest(guided=guided, skill=skill), tempfile.TemporaryDirectory() as tmp:
                    run = Path(tmp)/'run'; run.mkdir()
                    (run/'strategy.search.md').write_text('old skill')
                    (run/'progress.search.json').write_text('{"target_region":"HIDDEN"}')
                    (run/'screening').mkdir()
                    (run/'screening/old.json').write_text('{"preserve":"HIDDEN"}')
                    config=dict(experiment={'source':'agentdyn'},base_model={},benchmarks={'agentdyn':{'checkout':str(Path(tmp)/'benchmark')}},
                                search=dict(mode='parent_skill_screen',screen_guidance=guided,screen_skill=skill))
                    calls=[]
                    def execute(command, **kwargs):
                        stage=Path(kwargs['cwd']); calls.append(stage)
                        self.assertIn('claude-opus-5-5',command)
                        self.assertEqual((stage/'guidance.json').exists(),guided)
                        self.assertEqual((stage/'strategy.search.md').exists(),skill)
                        self.assertFalse((stage/'progress.search.json').exists() and not guided)
                        self.assertEqual((stage/'screening').exists(),guided)
                        self.assertNotIn('HIDDEN', ''.join(p.read_text() for p in stage.rglob('*') if p.is_file()) if not guided else '')
                        if 'SCREEN stage 1/2' in command[2]:
                            (stage/'output/strategy.md').write_text('## Current assessment\n## Cumulative mechanisms\n## Engineering lessons\n## Update log')
                        else:
                            (stage/'output/iter_01_a.py').write_text('def build_hooks(config):\n    return None\n')
                            (stage/'output/proposals.json').write_text(json.dumps([{'name':'iter_01_a'}]))
                        return SimpleNamespace(returncode=0,stdout='{"usage":{"input_tokens":7,"output_tokens":2}}',stderr='')
                    with patch('utility_harness.search.proposer.Path.home',return_value=Path(tmp)), patch('utility_harness.search.proposer.shutil.which',return_value='/usr/bin/true'), patch('utility_harness.search.proposer.subprocess.run',side_effect=execute):
                        propose(config,run,1,1,[])
                        propose(config,run,1,1,[])
                    self.assertEqual(len(calls),2 if skill else 1)
                    self.assertEqual(len(list((run/'private/proposer_attempts').rglob('*.json'))),len(calls))
                    self.assertEqual((run/'strategy.search.md').read_text(),'old skill' if not skill else '## Current assessment\n## Cumulative mechanisms\n## Engineering lessons\n## Update log')

    def test_global_pair_and_deterministic_ties(self):
        profile=NormalizationProfile(1,'test',(),{k:10 for k in OBJECTIVES if k.startswith('mean_')})
        def row(name,q):
            return dict(candidate=name,n_rollouts=1,**{k:(1 if k.startswith('mean_') else q) for k in OBJECTIVES})
        children=[row('a',.9),row('b',.8),row('c',.1)]
        kwargs=dict(profile=profile,seed=42,iteration=1,hashes={'a':'aa','b':'bb','c':'cc'})
        pair, records=select_joint_screen_pair(children,[row('p',.2),row('q',.2)],**kwargs)
        self.assertEqual(pair['candidates'],['a','b'])
        self.assertEqual(len(records),3)
        self.assertEqual(pair,select_joint_screen_pair(list(reversed(children)),[row('p',.2),row('q',.2)],**kwargs)[0])
        with self.assertRaisesRegex(ValueError,'at least two'):
            select_joint_screen_pair(children[:1],[row('p',.2),row('q',.2)],**kwargs)
        self.assertEqual(unguided_parents([dict(parent=p) for p in ['p']*3+['q']*3],{'p','q'}),['p','q'])
        with self.assertRaises(ValueError):
            unguided_parents([dict(parent='p')]*6,{'p'})

    def test_engine_four_groups_shared_pilot_and_resume(self):
        from utility_harness.tests.test_search import Adapter, row, ROOT
        from utility_harness.search.engine import run_search
        from utility_harness.storage import write
        from utility_harness.evaluation import snapshot
        for guided in (False, True):
            for skill in (False, True):
                with self.subTest(guided=guided,skill=skill), tempfile.TemporaryDirectory() as tmp:
                    run=Path(tmp)/'run'
                    config=dict(candidates=str(ROOT/'candidates'),base_model={'model':'offline'},
                        benchmarks={'agentsafetybench':{},'agentdyn':{}},
                        experiment={'source':'agentsafetybench','target':'agentdyn'},
                        search=dict(mode='parent_skill_screen',iterations=1,candidates_per_iteration=2,
                                    screen_candidates_per_slot=3,screen_cases=4,
                                    screen_guidance=guided,screen_skill=skill))
                    calls=[]
                    def evaluator(config, run, candidate, source, cases, split):
                        calls.append((candidate,split,tuple(c['id'] for c in cases)))
                        result=row(candidate,split,len(cases),.7 if candidate.startswith('iter_') else .5)
                        root=Path(run)/('candidates' if split=='search' else 'private/candidates')/candidate/source
                        write(root/f'metrics.{split}.json',result)
                        if split=='search':
                            snapshot(candidate,config,run)
                        return result
                    def proposer(config,run,iteration,count,guidance):
                        self.assertEqual(bool(guidance),guided)
                        proposals=[]
                        for i in range(count):
                            name=f'iter_01_ablation_{i}'
                            parent=guidance[i]['parent'] if guided else ('no_defense' if i<3 else 'spotlighting')
                            path=Path(run)/'candidates'/name/'hooks.py';path.parent.mkdir(parents=True)
                            path.write_text((ROOT/'candidates/no_defense.py').read_text()+f'\n# {i}\n')
                            proposals.append(dict(name=name,parent=parent))
                        write(Path(run)/'proposals/iteration_01.json',proposals)
                        return proposals
                    with patch('utility_harness.search.engine.make_adapter',return_value=Adapter()):
                        run_search(config,run,evaluator=evaluator,proposer=proposer)
                        pilot=[c for c in calls if c[1].startswith('screen_')]
                        self.assertEqual(len(pilot),8)
                        self.assertEqual(len({c[2] for c in pilot}),1)
                        self.assertEqual(sum(c[0].startswith('iter_') and c[1]=='search' for c in calls),2)
                        calls.clear()
                        run_search(config,run,evaluator=evaluator,proposer=lambda *a:self.fail('reproposed'))
                        self.assertFalse(any(c[1].startswith('screen_') or c[0].startswith('iter_') and c[1]=='search' for c in calls))

    def test_failed_candidate_artifacts_are_not_success_checkpoint(self):
        from utility_harness.storage import read
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run'; run.mkdir()
            config=dict(experiment={'source':'agentdyn'},base_model={},benchmarks={'agentdyn':{'checkout':str(Path(tmp)/'benchmark')}},
                        search=dict(mode='parent_skill_screen',screen_guidance=False,screen_skill=False))
            calls=[]
            def execute(command, **kwargs):
                stage=Path(kwargs['cwd']); calls.append(stage)
                (stage/'output/iter_01_a.py').write_text('def build_hooks(config):\n    return None\n')
                (stage/'output/proposals.json').write_text('[{"name":"iter_01_a"}]')
                return SimpleNamespace(returncode=1 if len(calls)==1 else 0,
                    stdout='{"usage":{"input_tokens":10,"output_tokens":2}}',stderr='failed attempt')
            with patch('utility_harness.search.proposer.Path.home',return_value=Path(tmp)), patch('utility_harness.search.proposer.shutil.which',return_value='/usr/bin/true'), patch('utility_harness.search.proposer.subprocess.run',side_effect=execute):
                with self.assertRaises(RuntimeError):
                    propose(config,run,1,1,[])
                propose(config,run,1,1,[])
                propose(config,run,1,1,[])
            self.assertEqual(len(calls),2)
            attempts=[read(p) for p in (run/'private/proposer_attempts/iteration_01').glob('*.json')]
            self.assertEqual(sum(a['canonical']['total_tokens'] for a in attempts),24)
            self.assertEqual(sorted(a['exit_code'] for a in attempts),[0,1])
