"""Trusted prefix adoption: real fingerprints, accounting, and engine continuation."""
from copy import deepcopy
import importlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.shared.search_adoption import adopt_search, transitions
from safety_harness.budget import record_event, ledger


class SearchAdoptionTests(unittest.TestCase):
    def fixture(self,root,package,rounds=2):
        storage = importlib.import_module(package+'.storage')
        evaluation = importlib.import_module(package+'.evaluation')
        metrics = importlib.import_module(package+'.metrics')
        pareto = importlib.import_module(package+'.search.pareto')
        source = 'tb2' if package=='utility_harness' else 'agentsafetybench'
        origin = root/'reference'
        hooks = root/'hooks';hooks.mkdir()
        code = (Path(importlib.import_module(package).__file__).parent/'candidates/no_defense.py').read_text()
        baselines = ['no_defense','repeat_user_prompt','spotlighting','provenance_marking']
        for name in baselines:
            (hooks/(name+'.py')).write_text(code)
        config = dict(candidates=str(hooks),base_model={'model':'offline'},
            evaluation={'concurrency':1},experiment={'source':source},benchmarks={source:{}},
            search=dict(mode='parent_skill_screen',calibration_only=True,iterations=rounds,seed=42,
                baselines=baselines,candidates_per_iteration=2,screen_candidates_per_slot=3,
                screen_guidance=True,screen_skill=True))
        cases = [dict(id=str(i),kind='task',utility_eligible=True) for i in range(5)]
        splits = dict(fingerprint='fixed',partitions=dict(search=cases[:3],validation=cases[3:4],test=cases[4:]))
        adapter = SimpleNamespace(fingerprint={'fixed':True},cases=lambda:cases)
        storage.write(origin/'private/splits.json',splits)
        storage.write(origin/'private/run.json',dict(config=config,evaluation_config=deepcopy(config),
            evaluation=storage.evaluation_hash(),framework=storage.framework_hash()))
        rows_by_name = {}
        def candidate(name,quality):
            path = origin/'candidates'/name/'hooks.py'
            path.parent.mkdir(parents=True,exist_ok=True);path.write_text(code)
            inputs = evaluation.evaluation_inputs(config,source,path,adapter)
            rows = []
            for case in splits['partitions']['search']:
                row = dict(case_id=case['id'],case=case,kind='task',utility_eligible=True,
                    utility=quality,safety=quality,total_tokens=10,input_tokens=7,output_tokens=3,
                    tool_call_count=1,executed_tool_calls=1,model_api_call_count=1,
                    usage_missing=False,error=None)
                row['evaluation_fingerprint'] = storage.digest(dict(inputs=inputs,case=case,split='search'))
                storage.write(path.parent/source/'rollouts/search'/(storage.digest(case['id'])+'.json'),row)
                rows.append(row)
            metric = metrics.aggregate_rollouts(rows,split='search',candidate=name)
            storage.write(path.parent/source/'metrics.search.json',metric)
            rows_by_name[name] = metric
        for name in baselines:
            candidate(name,.2)
        profile = pareto.create_normalization_profile([rows_by_name[name] for name in baselines])
        storage.write(origin/'normalization.search.json',profile.to_dict())
        record_event(origin,phase='shared_initial_baselines',role='target',
                     usage=dict(input_tokens=20,output_tokens=2))
        for iteration in range(1,rounds+1):
            names = [f'iter_{iteration:02d}_variant_{i}' for i in range(6)]
            winners = [names[0],names[3]]
            storage.write(origin/'proposals'/f'iteration_{iteration:02d}.json',[{'name':name} for name in names])
            for name in names:
                path = origin/'candidates'/name/'hooks.py';path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(code)
            for name in winners:
                candidate(name,.6 if iteration==1 else .9)
            storage.write(origin/'iterations'/f'{iteration:02d}.json',
                dict(iteration=iteration,proposed=6,evaluated=winners))
            for phase,cost in (('proposal',8),('pilot',18),('full_search',28)):
                record_event(origin,phase=phase,role='test',iteration=iteration,
                             usage=dict(input_tokens=cost,output_tokens=2))
            strategy = '# cumulative skill '+str(iteration)
            artifact = origin/'private/proposer_artifacts'/f'iteration_{iteration:02d}_skill/strategy.md'
            artifact.parent.mkdir(parents=True,exist_ok=True);artifact.write_text(strategy)
        (origin/'strategy.search.md').write_text(strategy)
        # A recorded failed attempt remains chargeable, even though a later
        # successful proposal completed this same round.
        record_event(origin,phase='proposal',role='failed_attempt',iteration=1,
                     usage=dict(input_tokens=4,output_tokens=1))
        storage.write(origin/'private/proposer_attempts/iteration_01/failed.json',{'error':'transient'})
        formal = deepcopy(config)
        formal['search'].update(calibration_only=False,iterations=5,baseline_run=str(origin),
            optimization_budget=dict(cap_tokens=80,atomic_stage_estimate_tokens=60,calibration_id='fixed'))
        return SimpleNamespace(package=package,storage=storage,evaluation=evaluation,metrics=metrics,
            pareto=pareto,source=source,origin=origin,formal=formal,config=config,
            adapter=adapter,splits=splits,rows_by_name=rows_by_name)

    def test_both_frameworks_adopt_without_repeating_search_and_keep_overshoot(self):
        for package in ('safety_harness','utility_harness'):
            with self.subTest(package=package),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);fixture=self.fixture(root,package);destination=root/'formal'
                with patch(package+'.evaluation.make_adapter',return_value=fixture.adapter):
                    provenance = adopt_search(fixture.origin,destination,fixture.formal,package=package)
                self.assertEqual(provenance['completed_iterations'],2)
                self.assertEqual(provenance['observed_overshoot_tokens'],45)
                self.assertEqual(ledger(destination),ledger(fixture.origin))
                signature = fixture.storage.read(destination/'private/run.json')
                self.assertEqual(signature['evaluation_config'],fixture.config)
                self.assertEqual(signature['config'],fixture.formal)
                self.assertTrue((destination/'private/proposer_attempts/iteration_01/failed.json').exists())
                first = fixture.storage.read(destination/'private/budget_checkpoints/01.json')
                second = fixture.storage.read(destination/'private/budget_checkpoints/02.json')
                self.assertEqual(first['total_optimization_tokens'],65)
                self.assertEqual(second['total_optimization_tokens'],125)
                self.assertFalse(any(name.startswith('iter_02_') for name in first['candidates']))
                self.assertTrue(any(name.startswith('iter_02_') for name in second['candidates']))
                # Real search engine must reuse copied checkpoints and original
                # fingerprint config; only final validation executes below B.
                engine = importlib.import_module(package+'.search.engine')
                calls=[]
                def evaluate(config,run,name,source,cases,split):
                    self.assertEqual(config,fixture.config)
                    self.assertEqual(split,'validation')
                    self.assertFalse(name.startswith('iter_02_'))
                    calls.append((name,split))
                    metric = deepcopy(fixture.rows_by_name[name]);metric['split']=split
                    fixture.storage.write(Path(run)/'private/candidates'/name/source/('metrics.'+split+'.json'),metric)
                    return metric
                def proposer(*args):
                    self.fail('Adoption must not repeat completed proposal rounds')
                with patch(package+'.search.engine.make_adapter',return_value=fixture.adapter), \
                     patch(package+'.search.engine.manifest',return_value=fixture.splits):
                    engine.run_search(fixture.formal,destination,evaluator=evaluate,proposer=proposer)
                self.assertTrue(calls)
                self.assertTrue((destination/'private/budget_stop.json').exists())
                self.assertFalse((fixture.origin/'private/frontier.validation.json').exists())

    def test_contract_changes_are_rejected_before_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture=self.fixture(Path(directory),'utility_harness')
            for field in ('base_model','evaluation','benchmarks'):
                changed=deepcopy(fixture.formal);changed[field]={'changed':True}
                with self.subTest(field=field),self.assertRaises(ValueError):
                    transitions(fixture.config,changed,fixture.origin)
            for key,value in (('seed',43),('screen_skill',False),('mode','vanilla')):
                changed=deepcopy(fixture.formal);changed['search'][key]=value
                with self.subTest(key=key),self.assertRaises(ValueError):
                    transitions(fixture.config,changed,fixture.origin)

    def test_destination_parent_symlink_cannot_place_copy_inside_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);fixture=self.fixture(root,'utility_harness')
            (root/'alias').symlink_to(fixture.origin,target_is_directory=True)
            with self.assertRaisesRegex(ValueError,'separate'):
                adopt_search(fixture.origin,root/'alias/copy',fixture.formal,package='utility_harness')
            self.assertFalse((fixture.origin/'copy').exists())

    def test_heldout_missing_usage_tampering_and_unfinished_round_are_rejected(self):
        for failure in ('heldout','missing_usage','metric','fingerprint','unfinished','implementation'):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);fixture=self.fixture(root,'utility_harness');storage=fixture.storage
                if failure=='heldout':
                    storage.write(fixture.origin/'private/candidates/x/tb2/index.validation.json',{})
                elif failure=='missing_usage':
                    record_event(fixture.origin,phase='proposal',role='failed',iteration=1,usage={})
                elif failure=='metric':
                    path=fixture.origin/'candidates/iter_01_variant_0/tb2/metrics.search.json'
                    value=storage.read(path);value['utility']=.99;storage.write(path,value)
                elif failure=='fingerprint':
                    path=next((fixture.origin/'candidates/no_defense/tb2/rollouts/search').glob('*.json'))
                    value=storage.read(path);value['evaluation_fingerprint']='changed';storage.write(path,value)
                elif failure=='unfinished':
                    storage.write(fixture.origin/'proposals/iteration_03.json',[])
                else:
                    path=fixture.origin/'private/run.json';value=storage.read(path)
                    value['framework']='changed';storage.write(path,value)
                with patch('utility_harness.evaluation.make_adapter',return_value=fixture.adapter),self.assertRaises(ValueError):
                    adopt_search(fixture.origin,root/'formal',fixture.formal,package='utility_harness')
                self.assertFalse((root/'formal').exists())


if __name__=='__main__':
    unittest.main()
