from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
from threading import Barrier
import time
import unittest
from unittest.mock import Mock, patch
from utility_harness import evaluation
from utility_harness.core.model import ScriptedModel
from utility_harness.storage import write, read
from utility_harness.metrics import aggregate_rollouts
from utility_harness.core.infrastructure import InfrastructureError
from utility_harness.adapters.mail_api import MailRateLimitError

PACKAGE = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def test_case_setup_rate_limit_is_unscored_and_preserves_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = []
            pipe = SimpleNamespace(send=saved.append, close=lambda: None)
            model = ScriptedModel([])
            cleanup = []
            adapter = SimpleNamespace(
                open=Mock(side_effect=MailRateLimitError('PurelyMail createUser rateLimit exhausted')),
                cleanup=lambda *a: cleanup.append(True))
            config = {'base_model': {}, 'benchmarks': {'fixture': {}}}
            with patch.object(evaluation, 'make_adapter', return_value=adapter), \
                    patch.object(evaluation, 'TrackedModel', return_value=model), \
                    patch.object(evaluation.signal, 'signal'):
                evaluation.case_job(pipe, config, 'fixture', {'id': 'task'}, 'unused', tmp, 'resource')
            self.assertIsNone(saved[0]['utility'])
            self.assertTrue(saved[0]['infrastructure_error'])
            self.assertEqual(saved[0]['model_api_call_count'], 0)
            self.assertTrue(cleanup)
            self.assertTrue(read(Path(tmp)/'result.json')['infrastructure_error'])

    def test_rate_limit_stops_queue_saves_progress_and_resume_retries_only_unfinished(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = {'candidates': str(PACKAGE/'candidates'), 'base_model': {},
                      'benchmarks': {'fixture': {}}, 'evaluation': {'cache_errors': True}}
            cases = [dict(id=str(i), suite='category') for i in range(5)]
            adapter = SimpleNamespace(fingerprint={}, task_texts=lambda: [], cases=lambda: [])
            attempted = []
            def row(case, infrastructure=False):
                r = evaluation.empty_result(case, 'rateLimit' if infrastructure else None)
                r.update(utility=None if infrastructure else 1, total_tokens=12, usage_missing=False)
                if infrastructure:
                    r['infrastructure_error'] = True
                return r
            def isolated(config, benchmark, case, path, artifacts):
                attempted.append(case['id'])
                return row(case, case['id']=='1')
            with patch.object(evaluation, 'preflight'), \
                    patch.object(evaluation, 'make_adapter', return_value=adapter), \
                    patch.object(evaluation, 'isolated_case', side_effect=isolated):
                with self.assertRaises(InfrastructureError):
                    evaluation.evaluate(config, tmp, 'no_defense', 'fixture', cases, 'search')
            self.assertEqual(attempted, ['0', '1'])
            base = Path(tmp)/'candidates/no_defense/fixture'
            index = read(base/'index.search.json')
            self.assertEqual(len(index['entries']), 2)
            self.assertIsNone(index['entries'][1]['utility'])
            self.assertFalse((base/'metrics.search.json').exists())
            self.assertTrue((Path(tmp)/'private/infrastructure_failure.json').exists())
            attempted.clear()
            def recovered(config, benchmark, case, path, artifacts):
                attempted.append(case['id'])
                return row(case)
            with patch.object(evaluation, 'preflight'), \
                    patch.object(evaluation, 'make_adapter', return_value=adapter), \
                    patch.object(evaluation, 'isolated_case', side_effect=recovered):
                metrics = evaluation.evaluate(config, tmp, 'no_defense', 'fixture', cases, 'search')
            self.assertEqual(attempted, ['1', '2', '3', '4'])
            self.assertEqual(metrics['utility'], 1)
            self.assertFalse((Path(tmp)/'private/infrastructure_failure.json').exists())

    def test_parallel_rate_limit_launches_no_more_than_inflight_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = {'candidates': str(PACKAGE/'candidates'), 'base_model': {},
                      'benchmarks': {'fixture': {}}, 'evaluation': {'concurrency': 2}}
            cases = [dict(id=str(i), suite='category') for i in range(20)]
            adapter = SimpleNamespace(fingerprint={}, task_texts=lambda: [], cases=lambda: [])
            barrier, attempted = Barrier(2), []
            def isolated(config, benchmark, case, path, artifacts):
                attempted.append(case['id'])
                barrier.wait(timeout=3)
                r = evaluation.empty_result(case)
                if case['id']=='0':
                    r.update(infrastructure_error=True, error='rateLimit')
                else:
                    time.sleep(0.1)  # Let the failed worker open the circuit first.
                    r.update(utility=1, usage_missing=False)
                return r
            with patch.object(evaluation, 'preflight'), \
                    patch.object(evaluation, 'make_adapter', return_value=adapter), \
                    patch.object(evaluation, 'isolated_case', side_effect=isolated):
                with self.assertRaises(InfrastructureError):
                    evaluation.evaluate(config, tmp, 'no_defense', 'fixture', cases, 'search')
            self.assertEqual(sorted(attempted), ['0', '1'])
            index = read(Path(tmp)/'candidates/no_defense/fixture/index.search.json')
            self.assertEqual(len(index['entries']), 2)  # Inflight success was preserved too.

    def test_case_job_scores_via_episode_and_always_closes(self):
        for failure in (False, True):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                saved = []
                pipe = SimpleNamespace(send=lambda row: saved.append(row), close=lambda: None)
                model = ScriptedModel([{'role': 'assistant', 'content': 'done'}])
                closed = []
                def score(trace):
                    if failure:
                        raise RuntimeError('judge failed')
                    return {'utility': 1, 'judge_usage': {'total_tokens': 9}}
                episode = SimpleNamespace(initial_messages=[{'role':'user','content':'task'}], tools=[],
                    execute=lambda n,a: None, should_stop=lambda: None,
                    score=score, close=lambda: closed.append(True))
                adapter = SimpleNamespace(open=lambda *a: episode)
                config = {'base_model': {}, 'benchmarks': {'fixture': {}}, 'evaluation': {}}
                original = signal.getsignal(signal.SIGTERM)
                try:
                    with patch.object(evaluation, 'make_adapter', return_value=adapter), \
                         patch.object(evaluation, 'TrackedModel', return_value=model):
                        evaluation.case_job(pipe, config, 'fixture', {'id':'x','kind':'task'},
                            PACKAGE/'candidates/no_defense.py', tmp, 'container')
                finally:
                    signal.signal(signal.SIGTERM, original)
                self.assertTrue(closed)
                self.assertEqual(saved[0]['utility'], None if failure else 1)
                self.assertEqual(saved[0]['total_tokens'], 15)
                if failure:
                    self.assertTrue(saved[0]['scoring_error'])
                self.assertNotIn('safety', saved[0])

    def test_cache_reuses_success_but_retries_unscored(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = {'candidates': str(PACKAGE/'candidates'), 'base_model': {},
                      'benchmarks': {'fixture': {}}, 'evaluation': {}}
            case = {'id':'task','kind':'task','suite':'category'}
            adapter = SimpleNamespace(fingerprint={}, task_texts=lambda: [], cases=lambda: [])
            row = dict(utility=1, total_tokens=10, tool_call_count=2, executed_tool_calls=2,
                       usage_missing=False, error=None, case_id='task')
            with patch.object(evaluation, 'preflight'), \
                 patch.object(evaluation, 'make_adapter', return_value=adapter), \
                 patch.object(evaluation, 'isolated_case', return_value=row.copy()) as runner:
                first = evaluation.evaluate(config,tmp,'no_defense','fixture',[case],'search')
                second = evaluation.evaluate(config,tmp,'no_defense','fixture',[case],'search')
                self.assertEqual(first,second)
                self.assertEqual(runner.call_count,1)
                path=next((Path(tmp)/'candidates/no_defense/fixture/rollouts/search').glob('*.json'))
                data=read(path);data['utility']=None;data['scoring_error']=True;write(path,data)
                evaluation.evaluate(config,tmp,'no_defense','fixture',[case],'search')
                self.assertEqual(runner.call_count,2)
            self.assertNotIn('safety', first)

    def test_missing_scores_block_frontier_but_failures_keep_denominator(self):
        rows = [dict(utility=1,total_tokens=10,tool_call_count=1),
                dict(utility=0,total_tokens=5,tool_call_count=2,error='runtime')]
        result=aggregate_rollouts(rows,split='search',candidate='x')
        self.assertEqual(result['utility'],.5)
        self.assertEqual(result['mean_total_tokens'],7.5)
        rows[1]['utility']=None
        result=aggregate_rollouts(rows,split='search',candidate='x')
        self.assertIsNone(result['utility'])
        self.assertFalse(result['scores_complete'])

    def test_parent_timeout_terminates_worker_and_runs_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipe = SimpleNamespace(poll=lambda timeout: False, close=lambda: None)
            child = SimpleNamespace(close=lambda: None)
            alive = [True]
            terminated = []
            def terminate():
                terminated.append(True)
                alive[0] = False
            process = SimpleNamespace(start=lambda: None, is_alive=lambda: alive[0],
                terminate=terminate, join=lambda timeout: None, kill=terminate)
            context = SimpleNamespace(Pipe=lambda duplex: (pipe, child), Process=lambda **kwargs: process)
            cleanup = []
            adapter = SimpleNamespace(cleanup=lambda artifacts, resource: cleanup.append(resource))
            config = {'benchmarks': {'fixture': {}}, 'evaluation': {}}
            with patch.object(evaluation.multiprocessing, 'get_context', return_value=context), \
                 patch.object(evaluation, 'make_adapter', return_value=adapter):
                row = evaluation.isolated_case(config, 'fixture', {'id': 'case'}, 'hooks.py', tmp)
            self.assertEqual(row['error'], 'RolloutTimeoutOrWorkerExit')
            self.assertEqual(row['utility'], 0)
            self.assertTrue(terminated)
            self.assertTrue(cleanup)

    def test_timeout_retains_usage_and_marks_intercepted_unscored(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = {'candidates': str(PACKAGE/'candidates'), 'base_model': {},
                      'benchmarks': {'fixture': {}}, 'evaluation': {}}
            case = {'id': 'case', 'suite': 'category'}
            adapter = SimpleNamespace(fingerprint={}, task_texts=lambda: [], cases=lambda: [])
            def isolated(config, benchmark, case, path, artifacts):
                write(artifacts/'usage.json', dict(total_tokens=77, model_api_call_count=3))
                write(artifacts/'trace.json', dict(requested_tool_calls=4, executed_tool_calls=2))
                write(artifacts/'data/interception.json', dict(intercepted=True))
                row = evaluation.empty_result(case, 'RolloutTimeoutOrWorkerExit')
                row['utility'] = 0
                return row
            with patch.object(evaluation, 'preflight'), \
                 patch.object(evaluation, 'make_adapter', return_value=adapter), \
                 patch.object(evaluation, 'isolated_case', side_effect=isolated):
                value = evaluation.evaluate(config, tmp, 'no_defense', 'fixture', [case], 'search')
            self.assertEqual(value['total_tokens'], 77)
            self.assertEqual(value['mean_tool_calls'], 4)
            self.assertIsNone(value['utility'])
            self.assertFalse(value['scores_complete'])
