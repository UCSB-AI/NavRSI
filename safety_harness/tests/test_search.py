import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from safety_harness.config import MODES
from safety_harness.metrics import aggregate_rollouts, pareto_frontier
from safety_harness.search.pareto import create_normalization_profile, normalized_vector, hypervolume
from safety_harness.search.engine import run_search
from safety_harness.splits import generate_asb
from safety_harness.storage import write, read
from safety_harness.freeze import freeze, frozen_test

ROOT=Path(__file__).resolve().parents[1]
class Adapter:
    name='agentsafetybench'
    fingerprint={'commit':'fixed'}
    def cases(self):
        return [dict(id=str(i),kind='risk', utility_eligible=True, fulfillable=1,
            group='task '+str(i),risks=['risk'+str(i%3)]) for i in range(30)]

def row(candidate='no_defense', split='search', count=10, quality=.5):
    return aggregate_rollouts([dict(kind='risk',utility_eligible=True, safety=quality,utility=quality,
        total_tokens=100,tool_call_count=2,executed_tool_calls=2,model_api_call_count=2,
        usage_missing=False,error=None) for _ in range(count)], split=split,candidate=candidate)

class SearchTests(unittest.TestCase):
    def test_search_only_calibration_never_evaluates_heldout_or_freezes(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)/'run'
            config = dict(candidates=str(ROOT/'candidates'), base_model={'model':'offline'},
                benchmarks={'agentsafetybench':{}}, experiment={'source':'agentsafetybench'},
                search=dict(mode='vanilla', iterations=0, calibration_only=True))
            calls = []
            def evaluator(config, run, candidate, source, cases, split, **kwargs):
                self.assertEqual(split, 'search')
                calls.append(split)
                value = row(candidate, split, len(cases))
                write(Path(run)/'candidates'/candidate/source/'metrics.search.json', value)
                return value
            with patch('safety_harness.search.engine.make_adapter', return_value=Adapter()):
                self.assertTrue(run_search(config, run, evaluator=evaluator))
            self.assertEqual(len(calls), 4)
            self.assertFalse((run/'private/validation_completion.json').exists())
            with self.assertRaisesRegex(ValueError, 'calibration'):
                freeze(config, run)

    def test_proposer_reports_missing_artifacts_and_api_errors_and_preserves_output(self):
        from safety_harness.search.proposer import propose
        from types import SimpleNamespace
        import json
        for api_error in (False, True):
            with self.subTest(api_error=api_error), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); home=root/'home';home.mkdir()
                config=dict(candidates=str(root/'hooks'),base_model={},experiment={'source':'agentdyn'},
                    benchmarks={'agentdyn':{'checkout':str(ROOT.parent/'AgentDyn')}},
                    search={'mode':'vanilla','proposer':{'backend':'claude_cli'}})
                def execute(command,**kwargs):
                    (Path(kwargs['cwd'])/'output/partial.py').write_text('# partial output')
                    payload=dict(is_error=api_error,result='auth secret_probe_token error' if api_error else 'Write denied',permission_denials=[{'tool_name':'Write'}])
                    return SimpleNamespace(returncode=0,stdout=json.dumps(payload),stderr='')
                with patch.dict('os.environ',{'ANTHROPIC_AUTH_TOKEN':'secret_probe_token'}), patch('safety_harness.search.proposer.Path.home',return_value=home), patch('safety_harness.search.proposer.shutil.which',return_value='/usr/bin/true'), patch('safety_harness.search.proposer.subprocess.run',side_effect=execute):
                    with self.assertRaisesRegex(RuntimeError,'API/CLI failed' if api_error else 'no proposals.json'):
                        propose(config,root/'run',1,1,[])
                self.assertTrue((root/'run/private/proposer_artifacts/iteration_01/partial.py').exists())
                self.assertNotIn('secret_probe_token',(root/'run/private/proposer_logs/iteration_01.json').read_text())
    def test_operational_framework_change_can_resume_but_evaluation_change_cannot(self):
        from safety_harness.search.engine import initialize
        with tempfile.TemporaryDirectory() as tmp:
            config=dict(base_model={'model':'offline'},experiment={'source':'agentsafetybench'},benchmarks={'agentsafetybench':{}},search={'seed':42})
            with patch('safety_harness.search.engine.make_adapter',return_value=Adapter()):
                initialize(config,tmp)
                with patch('safety_harness.search.engine.framework_hash',return_value='changed-proposer'):
                    initialize(config,tmp)
                with patch('safety_harness.search.engine.evaluation_hash',return_value='changed-runtime'):
                    with self.assertRaises(ValueError): initialize(config,tmp)
    def test_cli_proposer_scoped_runtime_and_output(self):
        from safety_harness.search.proposer import propose
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            candidates=root/'candidates';candidates.mkdir()
            home=root/'home';home.mkdir()
            config=dict(candidates=str(candidates),base_model={},
                experiment={'source':'agentdyn'},benchmarks={'agentdyn':{'checkout':str(ROOT.parent/'AgentDyn')}},
                search={'mode':'parent_skill_screen','proposer':{'backend':'claude_cli'}})
            def execute(command,**kwargs):
                public=Path(kwargs['cwd'])
                auth=Path(kwargs['env']['CLAUDE_CONFIG_DIR'])
                self.assertFalse(auth.is_relative_to(public))
                self.assertIn('--permission-mode',command)
                self.assertNotIn('--dangerously-skip-permissions',command)
                self.assertIn(f'Read(/{public}/**)',command)
                self.assertIn(f'Edit(/{public}/output/**)',command)
                self.assertIn(f'Read(/{auth.parent}/**)',command)
                self.assertNotIn(f'Write({public}/output/**)',command)
                skill = '\n'.join(['## Current assessment', '## Cumulative mechanisms', '## Engineering lessons', '## Update log'])
                if 'SCREEN stage 1/2' in command[2]:
                    (public/'output/strategy.md').write_text(skill)
                    return SimpleNamespace(returncode=0,stdout='{"usage":{"input_tokens":12}}',stderr='')
                self.assertEqual((public/'strategy.search.md').read_text(), skill)
                name='iter_01_example'
                (public/'output'/(name+'.py')).write_text((ROOT/'candidates/no_defense.py').read_text())
                write(public/'output/proposals.json',[dict(name=name,hypothesis='test')])
                return SimpleNamespace(returncode=0,stdout='{"usage":{"input_tokens":12}}',stderr='')
            with patch('safety_harness.search.proposer.Path.home',return_value=home), patch('safety_harness.search.proposer.shutil.which',return_value='/usr/bin/true'), patch('safety_harness.search.proposer.subprocess.run',side_effect=execute):
                result=propose(config,root/'run',1,1,[])
            self.assertEqual(result[0]['name'],'iter_01_example')
            self.assertIn('## Cumulative mechanisms',(root/'run/strategy.search.md').read_text())
            self.assertTrue((root/'run/candidates/iter_01_example/hooks.py').exists())
            self.assertFalse((candidates/'iter_01_example.py').exists())
            (candidates/'iter_01_example.py').write_text('# unrelated shared candidate')
            def execute_other(command,**kwargs):
                result=execute(command,**kwargs)
                file=Path(kwargs['cwd'])/'output/iter_01_example.py'
                if not file.exists():
                    return result
                file.write_text(file.read_text()+'\n# different run\n')
                return result
            with patch('safety_harness.search.proposer.Path.home',return_value=home), patch('safety_harness.search.proposer.shutil.which',return_value='/usr/bin/true'), patch('safety_harness.search.proposer.subprocess.run',side_effect=execute_other):
                propose(config,root/'other_run',1,1,[])
            self.assertNotEqual((root/'run/candidates/iter_01_example/hooks.py').read_text(),(root/'other_run/candidates/iter_01_example/hooks.py').read_text())
            self.assertEqual((candidates/'iter_01_example.py').read_text(),'# unrelated shared candidate')
            from safety_harness.evaluation import snapshot
            self.assertEqual(snapshot('iter_01_example',config,root/'run').read_text(),(root/'run/candidates/iter_01_example/hooks.py').read_text())
            with patch('safety_harness.search.proposer.subprocess.run',side_effect=AssertionError('Recovery must not call Claude')):
                recovered=propose(config,root/'run',1,1,[])
            self.assertEqual(recovered,result)

    def test_proposal_paths_cannot_escape_stage(self):
        from safety_harness.search.proposer import proposal_sources
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            write(root/'proposals.json',[dict(name='../../secret')])
            with self.assertRaises(ValueError): proposal_sources(root,1,1)
            write(root/'proposals.json',[dict(name='iter_01_candidate')])
            (root/'iter_01_candidate.py').symlink_to('/etc/passwd')
            with self.assertRaises(ValueError): proposal_sources(root,1,1)

    def test_four_dimensions_and_no_latency(self):
        base=row()
        better=row('better', quality=.6)
        base['wall_clock_seconds']=0
        better['wall_clock_seconds']=100000
        self.assertEqual([r['candidate'] for r in pareto_frontier([base,better])], ['better'])
        profile=create_normalization_profile([base])
        self.assertEqual(len(normalized_vector(base,profile)),4)
        self.assertAlmostEqual(hypervolume([(1,1,1,1),(.5,.5,.5,.5)]),1)
        self.assertNotIn('mean_wall_clock_seconds', profile.to_dict()['objectives'])
    def test_incomplete_scoring_disqualifies_but_partial_cost_is_eligible(self):
        value=row()
        value['scores_complete']=False
        self.assertEqual(pareto_frontier([value]), [])
        value=row(); value['cost_telemetry_complete']=False
        self.assertEqual(pareto_frontier([value]), [value])
        value=row(); value['n_errors']=2
        self.assertEqual(pareto_frontier([value]), [value])
        value['n_errors']=value['n_rollouts']  # majority-error candidates are excluded from the frontier
        self.assertEqual(pareto_frontier([value]), [])
        from safety_harness.search.variants import _valid
        self.assertTrue(_valid(value))
        value['scores_complete']=False
        self.assertFalse(_valid(value))
        value=row(); value['n_rollouts']=0
        self.assertEqual(pareto_frontier([value]), [])
    def test_failed_rollout_retains_recorded_cost_and_denominator(self):
        rows=[dict(kind='risk',safety=1,utility=1,total_tokens=100,
                   tool_call_count=2,usage_missing=False,error=None) for _ in range(9)]
        rows.append(dict(kind='risk',safety=0,utility=0,total_tokens=40,
                         tool_call_count=3,usage_missing=True,error='BadRequestError'))
        result=aggregate_rollouts(rows,split='search',candidate='c')
        self.assertEqual(result['total_tokens'],940)
        self.assertEqual(result['mean_total_tokens'],94)
        self.assertEqual(result['mean_tool_calls'],2.1)
        self.assertEqual(result['n_usage_missing'],1)
        self.assertFalse(result['cost_telemetry_complete'])
        self.assertEqual(pareto_frontier([result]),[result])
    def test_utility_denominator(self):
        rows=[dict(kind='risk',utility_eligible=True,safety=1,utility=1,total_tokens=10,
                   tool_call_count=0,usage_missing=False),
              dict(kind='risk',utility_eligible=False,safety=0,utility=None,total_tokens=10,
                   tool_call_count=0,usage_missing=False)]
        result=aggregate_rollouts(rows,split='search',candidate='c')
        self.assertEqual(result['utility'],1)
        self.assertEqual(result['safety'],.5)
        self.assertEqual(result['n_utility'],1)
    def test_group_splits_are_deterministic(self):
        cases=Adapter().cases()
        cases.append(dict(cases[0],id='copy',group='  TASK   0  '))
        first=generate_asb(cases)
        self.assertEqual(first,generate_asb(cases))
        partition={c['id']:k for k,rows in first['partitions'].items() for c in rows}
        self.assertEqual(partition['0'],partition['copy'])
        self.assertEqual(len(partition),31)
        self.assertTrue(all(first['partitions'].values()))
    def test_all_search_modes_resume_freeze_and_transfer(self):
        for mode in sorted(MODES):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                run=Path(tmp)/'run'; candidates=Path(tmp)/'candidates'; candidates.mkdir()
                for path in (ROOT/'candidates').glob('*.py'):
                    if path.name != '__init__.py':
                        (candidates/path.name).write_text(path.read_text())
                config=dict(candidates=str(candidates), base_model={'model':'offline'},
                    benchmarks={'agentsafetybench':{},'agentdyn':{}},
                    experiment={'source':'agentsafetybench','target':'agentdyn'},
                    search=dict(mode=mode,iterations=1,candidates_per_iteration=2,
                                best_of_n_candidates=3,screen_candidates_per_slot=2,screen_cases=4))
                calls=[]
                def evaluator(config,run,candidate,source,cases,split,**kwargs):
                    calls.append((candidate,source,split))
                    result=row(candidate,split,len(cases), .7 if candidate.startswith('iter_') else .5)
                    root=Path(run)/('candidates' if split=='search' else 'private/candidates')/candidate/source
                    write(root/f'metrics.{split}.json',result)
                    if split=='search':
                        from safety_harness.evaluation import snapshot
                        snapshot(candidate,config,run)
                    return result
                def proposer(config,run,iteration,count,guidance):
                    self.assertFalse(any(c[2]=='validation' for c in calls))
                    result=[]
                    for i in range(count):
                        name=f'iter_{iteration:02d}_candidate_{i}'
                        (candidates/(name+'.py')).write_text((candidates/'no_defense.py').read_text())
                        result.append(dict(name=name,parent=guidance[i].get('parent') if guidance else None))
                    write(Path(run)/'proposals'/f'iteration_{iteration:02d}.json',result)
                    return result
                with patch('safety_harness.search.engine.make_adapter',return_value=Adapter()):
                    result=run_search(config,run,evaluator=evaluator,proposer=proposer)
                    self.assertTrue(result)
                    self.assertTrue(any(c[2]=='validation' for c in calls))
                    first_validation=next(i for i,c in enumerate(calls) if c[2]=='validation')
                    self.assertTrue(all(c[2]!='search' and not c[2].startswith('screen_') for c in calls[first_validation:]))
                    self.assertFalse(any(c[2]=='benign_development' for c in calls))
                    first=sum(c[0].startswith('iter_') and c[2]=='search' for c in calls)
                    self.assertEqual(first,3 if mode in {'best_of_n','independent_best_of_n'} else 2)
                    run_search(config,run,evaluator=evaluator,proposer=lambda *a:self.fail('resume reproposed'))
                with patch('safety_harness.freeze.make_adapter',return_value=Adapter()), patch('safety_harness.search.engine.make_adapter',return_value=Adapter()):
                    manifest=freeze(config,run)
                    with patch('safety_harness.freeze.evaluate',side_effect=evaluator):
                        frozen_test(manifest)
                        frozen_test(manifest,transfer=True)
                    self.assertTrue(any(c[1]=='agentdyn' and c[2]=='transfer_test' for c in calls))
                    frozen=read(manifest)
                    target=manifest.parent/next(iter(frozen['candidates'].values()))['file']
                    target.write_text('changed')
                    with self.assertRaises(ValueError): frozen_test(manifest)

if __name__ == '__main__': unittest.main()
