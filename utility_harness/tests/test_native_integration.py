"""Integration boundaries for native benchmark loading, splits and grading."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import yaml

from utility_harness import evaluation
from utility_harness.adapters.base import make_adapter
from utility_harness.cli import main
from utility_harness.config import load
from utility_harness.core.infrastructure import InfrastructureError
from utility_harness.core.model import ScriptedModel
from utility_harness.splits import manifest
from utility_harness.storage import read, write

PACKAGE = Path(__file__).resolve().parents[1]


class NativeIntegrationTests(unittest.TestCase):
    def test_tb2_yaml_factory_and_cli_plan_without_native_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for ident in ('a', 'b', 'c'):
                (root / 'tasks' / ident).mkdir(parents=True)
                (root / 'tasks' / ident / 'task.toml').write_text('fixture')
            write(root / 'split.json', {'partitions': {
                'search': ['a'], 'validation': ['b'], 'test': ['c']}})
            config = dict(experiment={'source': 'tb2'}, benchmarks={'tb2': dict(
                tasks_root='tasks', scoring='native', case_ids=['a', 'b', 'c'],
                split_policy='explicit_manifest', split_manifest='split.json')})
            path = root / 'config.yaml'
            path.write_text(yaml.safe_dump(config))
            backend = NS(task=lambda path: NS(instruction='task ' + path.name,
                config=NS(agent=NS(timeout_sec=30), environment=NS(build_timeout_sec=10),
                          verifier=NS(timeout_sec=20))))
            with patch('utility_harness.adapters.tb2.HarborBackend', return_value=backend):
                loaded = load(path)
                self.assertEqual(loaded['benchmarks']['tb2']['tasks_root'], str(root / 'tasks'))
                adapter = make_adapter('tb2', loaded['benchmarks']['tb2'])
                self.assertEqual([c['id'] for c in adapter.cases()], ['a', 'b', 'c'])
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    main(['plan', '--config', str(path)])
                self.assertEqual(json.loads(output.getvalue())['partitions'],
                                 {'search': ['a'], 'validation': ['b'], 'test': ['c']})

    def test_explicit_split_rejects_leakage_and_incomplete_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [dict(id=x, partition=p) for x, p in
                     [('a', 'search'), ('b', 'validation'), ('c', 'test')]]
            adapter = NS(cases=lambda: cases, fingerprint={'native': 'fixed'})
            good = {'search': ['a'], 'validation': ['b'], 'test': ['c']}
            supplied = root / 'input.json'
            config = dict(split_policy='explicit_manifest', split_manifest=str(supplied))
            write(supplied, {'partitions': good})
            value = manifest(adapter, config, root / 'result.json')
            self.assertEqual(manifest(adapter, config, root / 'result.json'), value)
            for invalid in [dict(good, test=['a']), dict(good, test=[]),
                            dict(good, test=['unknown']),
                            dict(good, search=['b'], validation=['a']),
                            dict(good, search=['a', 'a'])]:
                write(supplied, {'partitions': invalid})
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    manifest(adapter, config, root / 'bad.json')
            with self.assertRaisesRegex(ValueError, 'pre-registered'):
                manifest(adapter, {'split_policy': 'explicit_manifest'}, root / 'none.json')

    def test_native_path_resolution_and_scoring_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = dict(experiment={'source': 'swebench'}, benchmarks={'swebench': dict(
                scoring='native', public_tasks_path='public.json',
                scorer=dict(checkout='upstream', python='venv/bin/python',
                            private_root='private', tasks_path='private.json'),
                runtime=dict(checkouts={'org/repo': 'repos/repo'}))})
            path = root / 'config.yaml'
            path.write_text(yaml.safe_dump(cfg))
            native = load(path)['benchmarks']['swebench']
            self.assertEqual(native['public_tasks_path'], str(root / 'public.json'))
            self.assertEqual(native['scorer']['python'], str(root / 'venv/bin/python'))
            self.assertEqual(native['runtime']['checkouts']['org/repo'], str(root / 'repos/repo'))
            del cfg['benchmarks']['swebench']['scoring']
            path.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, 'scoring: native'):
                load(path)

    def test_clawbench_rejects_candidate_parallelism_before_services(self):
        config = dict(search={'candidate_concurrency': 2}, benchmarks={'clawbench': {}})
        with patch.object(evaluation, 'preflight') as preflight:
            with self.assertRaisesRegex(ValueError, 'episode concurrency'):
                evaluation.evaluate(config, 'unused', 'no_defense', 'clawbench', [], 'search')
        preflight.assert_not_called()

    def test_successful_parallel_candidate_keeps_peer_infrastructure_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            failed = Event()
            config = dict(search={'candidate_concurrency': 2},
                candidates=str(PACKAGE / 'candidates'), base_model={}, benchmarks={'native': {}})
            adapter = NS(fingerprint={}, task_texts=lambda: [], cases=lambda: [])
            def isolated(config, benchmark, case, path, artifacts):
                if Path(path).parent.name == 'no_defense':
                    return dict(evaluation.empty_result(case, 'native service unavailable'),
                                infrastructure_error=True)
                self.assertTrue(failed.wait(5))
                return dict(evaluation.empty_result(case), utility=1, usage_missing=False)
            def failing_candidate():
                try:
                    with self.assertRaises(InfrastructureError):
                        evaluation.evaluate(config, tmp, 'no_defense', 'native', [{'id': 'a'}], 'search')
                finally:
                    failed.set()
            with patch.object(evaluation, 'preflight'), \
                 patch.object(evaluation, 'make_adapter', return_value=adapter), \
                 patch.object(evaluation, 'isolated_case', side_effect=isolated), \
                 ThreadPoolExecutor(max_workers=2) as pool:
                failure = pool.submit(failing_candidate)
                success = pool.submit(evaluation.evaluate, config, tmp, 'repeat_user_prompt',
                                      'native', [{'id': 'a'}], 'search')
                failure.result()
                self.assertEqual(success.result()['utility'], 1)
            marker = Path(tmp) / 'private/infrastructure_failures/no_defense/native/search.json'
            self.assertEqual(read(marker)['candidate'], 'no_defense')

    def test_unfinished_clawmark_cli_fails_with_actionable_reason(self):
        with self.assertRaisesRegex(ValueError, 'live transport'):
            make_adapter('clawmark', {})

    def test_native_verifier_runs_after_agent_error_and_retains_costs(self):
        for failure in (None, RuntimeError('verifier broke'), InfrastructureError('service down')):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                model = ScriptedModel([dict(role='assistant', content='', tool_calls=[dict(
                    id='call', type='function', function=dict(name='terminal', arguments='{}'))]),
                    dict(role='assistant', content='')])
                scores, saved, closed = [], [], []
                def grade(trace):
                    scores.append(trace)
                    if failure:
                        raise failure
                    return {'utility': .25}
                episode = NS(initial_messages=[dict(role='user', content='task')], tools=[],
                    execute=lambda *args: 'tool output', should_stop=lambda: None,
                    grade_after_agent_error=True, score=grade, close=lambda: closed.append(True))
                config = dict(base_model={}, benchmarks={'native': {'max_rounds': 2}})
                with patch.object(evaluation, 'make_adapter', return_value=NS(open=lambda *args: episode)), \
                     patch.object(evaluation, 'TrackedModel', return_value=model), \
                     patch.object(evaluation.signal, 'signal'):
                    evaluation.case_job(NS(send=saved.append, close=lambda: None), config,
                        'native', {'id': 'a'}, PACKAGE / 'candidates/no_defense.py', tmp, 'resource')
                self.assertEqual(len(scores), 1)
                self.assertTrue(closed)
                self.assertIn('ModelProtocolError', saved[0]['error'])
                self.assertGreater(saved[0]['total_tokens'], 0)
                self.assertEqual(saved[0]['utility'], None if failure else .25)
                if failure:
                    self.assertTrue(saved[0]['scoring_error'])
                if isinstance(failure, InfrastructureError):
                    self.assertTrue(saved[0]['infrastructure_error'])

    def test_native_timeout_is_unscored_and_budget_is_adapter_owned(self):
        observed = []
        adapter = NS(rollout_timeout_seconds=lambda case, model: 4000,
                     cleanup=lambda *args: None)
        pipe = NS(poll=lambda seconds: observed.append(seconds) or False, close=lambda: None)
        process = NS(start=lambda: None, join=lambda **kwargs: None, is_alive=lambda: False)
        context = NS(Pipe=lambda **kwargs: (pipe, NS(close=lambda: None)), Process=lambda **kwargs: process)
        config = dict(base_model={}, benchmarks={'native': {'scoring': 'native'}})
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(evaluation, 'make_adapter', return_value=adapter), \
             patch.object(evaluation.multiprocessing, 'get_context', return_value=context):
            row = evaluation.isolated_case(config, 'native', {'id': 'a'}, 'hooks.py', tmp)
        self.assertEqual(observed, [4000])
        self.assertIsNone(row['utility'])
        self.assertTrue(row['scoring_error'])
        self.assertEqual(evaluation.rollout_timeout(
            dict(config, evaluation={'rollout_timeout_seconds': 5000}), 'native', {}, adapter), 5000)


if __name__ == '__main__':
    unittest.main()
