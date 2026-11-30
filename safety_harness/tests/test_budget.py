import tempfile
import unittest
from safety_harness.budget import canonical_usage, record_event, ledger, admit_stage, calibrate_screen, complete_prefix

class BudgetTests(unittest.TestCase):
    def test_parallel_episode_events_wait_without_losing_or_duplicating_usage(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from time import sleep
        from unittest.mock import patch
        from safety_harness import budget
        barrier = Barrier(8)
        original_write = budget.write
        def contended_write(path, value):
            sleep(.01)  # Keep the first transaction open while peers arrive.
            return original_write(path, value)
        with tempfile.TemporaryDirectory() as run:
            def record(number):
                barrier.wait(timeout=5)
                return record_event(run, phase='pilot', role='target',
                    usage={'input_tokens': number + 1, 'output_tokens': 2},
                    event_id='episode-' + str(number))
            with patch.object(budget, 'write', side_effect=contended_write), \
                 ThreadPoolExecutor(max_workers=8) as pool:
                events = list(pool.map(record, range(8)))
            self.assertEqual(len(events), 8)
            self.assertEqual(ledger(run)['recorded_events'], 8)
            self.assertEqual(ledger(run)['total_optimization_tokens'], sum(range(1, 9)) + 16)
            for number in range(8):
                record_event(run, phase='pilot', role='target',
                    usage={'input_tokens': number + 1, 'output_tokens': 2},
                    event_id='episode-' + str(number))
            self.assertEqual(ledger(run)['recorded_events'], 8)

    def test_no_subset_or_model_duplication(self):
        value = dict(usage=dict(input_tokens=10, output_tokens=3, cache_read_input_tokens=8, reasoning_tokens=2), model_usage={'a':dict(inputTokens=10, outputTokens=3)})
        self.assertEqual(canonical_usage(value)['total_tokens'], 13)
        value['usage_schema']='anthropic_disjoint_cache'
        self.assertEqual(canonical_usage(value)['total_tokens'], 21)
        self.assertTrue(canonical_usage({'usage':{'input_tokens':10}})['usage_missing'])
        partial=canonical_usage({'input_tokens':10,'output_tokens':2,'usage_missing':True})
        self.assertEqual(partial['total_tokens'],12)
        self.assertTrue(partial['usage_missing'])

    def test_attempts_cache_and_admission(self):
        with tempfile.TemporaryDirectory() as run:
            args = dict(phase='pilot', role='target', usage={'input_tokens':7,'output_tokens':3}, event_id='attempt1')
            record_event(run, **args)
            record_event(run, **args)
            record_event(run, phase='test', role='judge', usage={}, event_id='heldout')
            self.assertEqual(ledger(run)['total_optimization_tokens'], 10)
            budget = dict(cap_tokens=15, atomic_stage_estimate_tokens=6, calibration_id='frozen')
            self.assertFalse(admit_stage(run,budget))
            record_event(run, phase='review', role='optimizer', usage={}, event_id='failed')
            with self.assertRaises(ValueError): admit_stage(run,budget)

    def test_calibration_and_prefix(self):
        events = [dict(event_id=str(i), round=i, phase='pilot', total_tokens=10, usage_missing=False) for i in range(1,6)]
        self.assertEqual(calibrate_screen(events,benchmark='a',model='b')['cap_tokens'],50)
        events[0]['phase']='validation'
        with self.assertRaises(ValueError): calibrate_screen(events,benchmark='a',model='b')
        points=[dict(total_optimization_tokens=n,telemetry_complete=True,complete=True) for n in (20,60)]
        curve=complete_prefix(points,50)
        self.assertEqual(len(curve['points']),1)
        self.assertEqual(curve['overshoot_tokens'],10)

    def test_atomic_overshoot_is_retained_but_excluded_from_validation(self):
        from pathlib import Path
        from unittest.mock import patch
        from safety_harness.tests.test_search import Adapter, row, ROOT
        from safety_harness.search.engine import run_search
        from safety_harness.storage import write, read
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'run'
            config=dict(candidates=str(ROOT/'candidates'),base_model={'model':'offline'},
                        benchmarks={'agentsafetybench':{}},experiment={'source':'agentsafetybench'},
                        search=dict(mode='vanilla',iterations=2,candidates_per_iteration=1,
                                    optimization_budget=dict(cap_tokens=10,atomic_stage_estimate_tokens=5,calibration_id='measured')))
            validated=[]
            def evaluate(config,run,candidate,source,cases,split):
                metric=row(candidate,split,len(cases),.9 if candidate.startswith('iter_') else .5)
                base=Path(run)/('candidates' if split=='search' else 'private/candidates')/candidate/source
                write(base/f'metrics.{split}.json',metric)
                if candidate.startswith('iter_') and split=='search':
                    record_event(run,phase='full_search',role='target',usage={'input_tokens':12,'output_tokens':0},event_id='overshoot')
                if split=='validation':validated.append(candidate)
                return metric
            def propose(config,run,iteration,count,guidance):
                name='iter_01_over';path=Path(run)/'candidates'/name/'hooks.py'
                path.parent.mkdir(parents=True);path.write_text((ROOT/'candidates/no_defense.py').read_text())
                return [dict(name=name)]
            with patch('safety_harness.search.engine.make_adapter',return_value=Adapter()):
                run_search(config,run,evaluator=evaluate,proposer=propose)
            self.assertEqual(ledger(run)['total_optimization_tokens'],12)
            self.assertNotIn('iter_01_over',validated)
            self.assertFalse((run/'iterations/02.json').exists())
            self.assertEqual(read(run/'private/budget_checkpoints/01.json')['total_optimization_tokens'],12)

            from safety_harness.freeze import freeze
            with patch('safety_harness.freeze.make_adapter', return_value=Adapter()), patch('safety_harness.search.engine.make_adapter', return_value=Adapter()):
                manifest = freeze(config, run)
                self.assertTrue(manifest.exists())
                stopped = read(run/'private/budget_stop.json')
                stopped['next_iteration'] = 1
                write(run/'private/budget_stop.json', stopped)
                with self.assertRaisesRegex(ValueError, 'checkpoint after budget stop'):
                    freeze(config, run)


class ActualRoundBudgetTests(unittest.TestCase):
    def test_actual_prefix_ignores_estimate_and_legacy_round_limit(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from safety_harness.tests.test_search import Adapter,row,ROOT
        from safety_harness.search.engine import run_search
        from safety_harness.budget import record_event,ledger
        from safety_harness.storage import read,write
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run'
            config=dict(candidates=str(ROOT/'candidates'),base_model={'model':'offline'},
                benchmarks={'agentsafetybench':{}},experiment={'source':'agentsafetybench'},
                search=dict(mode='vanilla',iterations=1,candidates_per_iteration=1,
                    optimization_budget=dict(cap_tokens=10,atomic_stage_estimate_tokens=9,
                        calibration_id='frozen',stopping_policy='actual_complete_rounds')))
            validated=[]
            def evaluate(config,run,candidate,source,cases,split):
                metric=row(candidate,split,len(cases),.9 if candidate.startswith('iter_') else .5)
                write(Path(run)/('candidates' if split=='search' else 'private/candidates')/candidate/source/f'metrics.{split}.json',metric)
                if candidate.startswith('iter_') and split=='search':
                    record_event(run,phase='full_search',role='target',usage={'input_tokens':4,'output_tokens':0},event_id=candidate)
                if split=='validation':validated.append(candidate)
                return metric
            def propose(config,run,iteration,count,guidance):
                name=f'iter_{iteration:02d}_candidate';path=Path(run)/'candidates'/name/'hooks.py'
                path.parent.mkdir(parents=True);path.write_text((ROOT/'candidates/no_defense.py').read_text())
                return [{'name':name}]
            with patch('safety_harness.search.engine.make_adapter',return_value=Adapter()):
                run_search(config,run,evaluator=evaluate,proposer=propose)
            self.assertEqual(ledger(run)['total_optimization_tokens'],12)
            self.assertTrue((run/'iterations/03.json').exists())
            self.assertFalse((run/'iterations/04.json').exists())
            self.assertIn('iter_02_candidate',validated)
            self.assertNotIn('iter_03_candidate',validated)
            self.assertEqual(read(run/'private/budget_checkpoints/02.json')['total_optimization_tokens'],8)
            from safety_harness.freeze import freeze
            with patch('safety_harness.freeze.make_adapter',return_value=Adapter()),patch('safety_harness.search.engine.make_adapter',return_value=Adapter()):
                manifest=freeze(config,run)
            self.assertNotIn('iter_03_candidate',read(manifest)['candidates'])
    def test_exact_cap_does_not_start_another_round(self):
        from safety_harness.budget import admit_stage,record_event
        with tempfile.TemporaryDirectory() as tmp:
            budget=dict(cap_tokens=10,atomic_stage_estimate_tokens=9,calibration_id='frozen',stopping_policy='actual_complete_rounds')
            record_event(tmp,phase='proposal',role='proposer',usage={'input_tokens':9,'output_tokens':0})
            self.assertTrue(admit_stage(tmp,budget))
            record_event(tmp,phase='proposal',role='proposer',usage={'input_tokens':1,'output_tokens':0})
            self.assertFalse(admit_stage(tmp,budget))
