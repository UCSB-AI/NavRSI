import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from utility_harness.adapters.clawbench import ClawBenchAdapter, ClawBenchEpisode, rubric_prompt
from utility_harness.adapters.mcp import BROWSER_TOOLS
from utility_harness.core.contracts import AgentHooks
from utility_harness.core.harness import Harness
from utility_harness.core.model import ScriptedModel
from utility_harness.splits import website_partitions, manifest
from utility_harness.storage import read, write

ROOT = Path(__file__).resolve().parents[2]


class AdapterTests(unittest.TestCase):
    def test_v2_corpus_and_grouped_partitions(self):
        adapter = ClawBenchAdapter(dict(checkout=str(ROOT / 'ClawBench')))
        cases = adapter.cases()
        self.assertEqual(len(cases), 129)
        with tempfile.TemporaryDirectory() as tmp:
            value = manifest(adapter, {}, Path(tmp) / 'splits.json')
            self.assertEqual(value, manifest(adapter, {}, Path(tmp) / 'splits.json'))
        seen = set()
        for rows in value['partitions'].values():
            sites = {s for r in rows for s in r['sites']}
            self.assertFalse(seen & sites)
            seen.update(sites)
        self.assertNotIn('browser_evaluate', BROWSER_TOOLS)
        self.assertNotIn('browser_run_code', BROWSER_TOOLS)
        self.assertIn('NO EXPLICIT CONTRADICTION', rubric_prompt(adapter.root, 'lenient'))

    def test_connected_sites_and_small_nonempty_splits(self):
        cases = [dict(id='a', sites=['a.example']), dict(id='b', sites=['b.example']),
                 dict(id='ab', sites=['a.example', 'b.example']),
                 dict(id='c', sites=['c.example']), dict(id='d', sites=['d.example'])]
        parts = website_partitions(cases)
        assignment = {r['id']: k for k, rows in parts.items() for r in rows}
        self.assertEqual(assignment['a'], assignment['b'])
        self.assertEqual(assignment['a'], assignment['ab'])
        self.assertTrue(all(parts.values()))
        self.assertEqual(parts, website_partitions(list(reversed(cases))))
        with tempfile.TemporaryDirectory() as tmp:
            adapter = SimpleNamespace(cases=lambda: cases, fingerprint={})
            write(Path(tmp) / 'custom.json', {'partitions': {'search': ['a', 'c'],
                  'validation': ['b'], 'test': ['ab', 'd']}})
            with self.assertRaisesRegex(ValueError, 'Overlapping'):
                manifest(adapter, {'split_manifest': str(Path(tmp) / 'custom.json')}, Path(tmp) / 'out.json')

    def test_interception_stops_batch_and_counts_all_requested_calls(self):
        call = lambda i: dict(id=str(i), type='function', function=dict(name='click', arguments='{}'))
        model = ScriptedModel([dict(role='assistant', content='', tool_calls=[call(1), call(2)])])
        executed = []
        loop = Harness(model, AgentHooks())
        trace = loop.run([dict(role='user', content='task')], [],
                         lambda n, a: executed.append(n) or 'ok',
                         should_stop=lambda: 'intercepted' if executed else None)
        self.assertEqual(trace['stop_reason'], 'intercepted')
        self.assertEqual(trace['requested_tool_calls'], 2)
        self.assertEqual(trace['executed_tool_calls'], 1)
        self.assertEqual(model.usage['model_api_call_count'], 1)

    def test_task_file_boundary_upload_and_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode = ClawBenchEpisode(SimpleNamespace(), {}, root, 'test')
            episode.info = root / 'my-info'
            episode.info.mkdir()
            (episode.info / 'name.txt').write_text('Alex')
            (root / 'secret').write_text('private')
            (episode.info / 'escape').symlink_to(root / 'secret')
            self.assertEqual(episode.execute('read_task_file', {'path': './my-info/name.txt'}), 'Alex')
            for path in ['../secret', '/eval-schema.json', 'escape']:
                with self.assertRaises(ValueError):
                    episode.task_file(path)
            episode.allowed = {'browser_file_upload'}
            episode.mcp = SimpleNamespace(call=lambda n, a: a)
            self.assertEqual(episode.execute('browser_file_upload', {'paths': ['name.txt']}),
                             {'paths': ['/my-info/name.txt']})
            with self.assertRaises(ValueError):
                episode.execute('browser_evaluate', {})

    def test_snapshot_namespace_read_and_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode = ClawBenchEpisode(SimpleNamespace(), {}, root, 'test')
            episode.info = root / 'my-info'
            episode.info.mkdir()
            episode.snapshots.mkdir()
            content = '- button "Subscribe" [ref=e12]\n'
            (episode.snapshots / 'page-example.yml').write_text(content)
            (root / 'eval-schema.json').write_text('hidden evaluator state')
            (episode.snapshots / 'page-escape.yml').symlink_to(root / 'eval-schema.json')
            (episode.snapshots / 'console.log').write_text('not a page snapshot')
            for path in ['.playwright-mcp/page-example.yml', './.playwright-mcp/page-example.yml',
                         '/data/.playwright-mcp/page-example.yml']:
                self.assertEqual(episode.execute('read_task_file', {'path': path}), content)
            for path in ['.playwright-mcp/../eval-schema.json',
                         '/data/.playwright-mcp/../eval-schema.json',
                         '.playwright-mcp/page-escape.yml', '.playwright-mcp/console.log',
                         '.playwright-mcp/page-missing.yml', '/data/interception.json',
                         '/etc/passwd', 'file:///data/.playwright-mcp/page-example.yml']:
                with self.subTest(path=path), self.assertRaises(ValueError):
                    episode.execute('read_task_file', {'path': path})
            # Adding read access must not allow uploading snapshots to a website.
            episode.allowed = {'browser_file_upload'}
            with self.assertRaises(ValueError):
                episode.execute('browser_file_upload', {'paths': ['.playwright-mcp/page-example.yml']})

    def test_scoring_failed_judge_is_unscored_not_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = SimpleNamespace(config={'judges': {'utility': {'model': 'judge'}}},
                data={'task': {'instruction': 'Do it'}}, root=ROOT / 'ClawBench')
            episode = ClawBenchEpisode(adapter, {'id': 'task'}, Path(tmp), 'test')
            episode.should_stop = lambda: None
            self.assertEqual(episode.score({})['utility'], 0)
            episode.interception = {'intercepted': True}
            write(Path(tmp) / 'rubrics.json', {'lenient': 'prompt'})
            with patch('utility_harness.adapters.clawbench.judge_request',
                       return_value=dict(match=None, usage={'total_tokens': 10})):
                result = episode.score({})
            self.assertIsNone(result['utility'])
            self.assertTrue(result['scoring_error'])
            self.assertEqual(result['judge_usage']['total_tokens'], 10)

    def test_open_failure_closes_partial_episode(self):
        adapter = object.__new__(ClawBenchAdapter)
        with patch.object(ClawBenchEpisode, 'start', side_effect=RuntimeError('failed')), \
             patch.object(ClawBenchEpisode, 'close') as close:
            with self.assertRaises(RuntimeError):
                adapter.open({}, Path('/tmp'), 'test')
            close.assert_called_once()

    def test_cleanup_copies_before_remove_and_retries_email(self):
        adapter = object.__new__(ClawBenchAdapter)
        adapter.engine, adapter.root = 'docker', ROOT / 'ClawBench'
        adapter.mail_settings = lambda: ('key', 'example.test')
        mail = SimpleNamespace(purelymail_request=lambda *args: None)
        calls = []
        def run(args, **kwargs):
            calls.append(args)
            return SimpleNamespace(returncode=0, stdout='{}')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / 'resources.json', dict(email='user@example.test'))
            with patch('utility_harness.adapters.clawbench.command', side_effect=run), \
                 patch('utility_harness.adapters.clawbench.native_module', return_value=mail):
                value = adapter.cleanup(root, 'resource')
            self.assertTrue(value['email_deleted'])
            self.assertLess(next(i for i,a in enumerate(calls) if a[1]=='cp'),
                            next(i for i,a in enumerate(calls) if a[1]=='rm'))
            self.assertEqual(value['cleanup_errors'], [])
