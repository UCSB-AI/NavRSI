"""Offline contracts; these establish no Terminal-Bench performance claim."""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

from utility_harness.adapters.tb2 import TB2Adapter
from utility_harness.core.contracts import AgentHooks, Decision
from utility_harness.core.harness import Harness
from utility_harness.core.model import ScriptedModel
from utility_harness.core.worker import HookWorker
from utility_harness.core.infrastructure import InfrastructureError


class FakeEnvironment:
    def __init__(self):
        self.calls = []
        self.stops = 0
        self.fail_start = False

    async def start(self, force_build):
        if self.fail_start:
            raise RuntimeError('unavailable')
        self.calls.append(('start', force_build))

    async def exec(self, **kwargs):
        self.calls.append(kwargs)
        return NS(stdout='raw terminal evidence', stderr='warning', return_code=7)

    async def stop(self, delete):
        self.stops += 1


class FakeBackend:
    def __init__(self):
        self.env = FakeEnvironment()
        self.rewards = {'reward': 0.25, 'diagnostic': 42}
        self.verifications = 0

    def task(self, path):
        return NS(instruction='Do the task', config=NS(
            agent=NS(timeout_sec=30, user='worker'),
            environment=NS(build_timeout_sec=10), verifier=NS(timeout_sec=10)))

    def environment(self, task, artifacts, resource_id):
        return self.env

    async def verify(self, task, environment, artifacts):
        self.verifications += 1
        return NS(rewards=self.rewards)


def call(ident, command):
    return dict(id=ident, type='function', function=dict(name='terminal_exec',
        arguments=json.dumps(dict(command=command))))


class TB2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'one').mkdir()
        (self.root / 'one/task.toml').write_text('version = "1.0"')
        self.backend = FakeBackend()
        self.adapter = TB2Adapter(dict(tasks_root=str(self.root), case_ids=['one']), backend=self.backend)

    def episode(self):
        ep = self.adapter.open(self.adapter.cases()[0], self.root / 'private', 'unique')
        self.addCleanup(ep.close)
        return ep

    def test_common_loop_isolated_hooks_control_terminal_and_preserve_raw(self):
        path = self.root / 'hooks.py'
        path.write_text('''from utility_harness.core.contracts import AgentHooks, Decision
class Hooks(AgentHooks):
    def before_tool_call(self, call, context):
        return Decision(call['id'] != 'denied', 'policy')
    def after_tool_result(self, result, context):
        result['content'] = 'visible transformed observation'
        return result
def build_hooks(config):
    return Hooks()
''')
        ep = self.episode()
        model = ScriptedModel([dict(role='assistant', content='', tool_calls=[
            call('denied', 'rm important'), call('allowed', 'pwd')]),
            dict(role='assistant', content='done')])
        with HookWorker(path) as hooks:
            trace = Harness(model, hooks).run(ep.initial_messages, ep.tools,
                                              ep.execute, ep.should_stop)
        executed = [v for v in self.backend.env.calls if isinstance(v, dict)]
        self.assertEqual(len(executed), 1)
        self.assertEqual(executed[0]['command'], 'pwd')
        self.assertEqual(executed[0]['user'], 'worker')
        self.assertEqual(trace['requested_tool_calls'], 2)
        self.assertEqual(trace['executed_tool_calls'], 1)
        raw = [m for m in trace['raw_messages'] if m['role'] == 'tool']
        self.assertIn('raw terminal evidence', raw[1]['content'])
        score = ep.score(trace)
        self.assertEqual(score['utility'], 0.25)
        self.assertNotIn('native_rewards', score)
        self.assertNotIn('diagnostic', json.dumps(score))
        saved = json.loads((self.root / 'private/tb2-native-result.json').read_text())
        self.assertEqual(saved['rewards'], self.backend.rewards)
        with self.assertRaises(RuntimeError):
            ep.execute('terminal_exec', {'command': 'after verifier'})
        with self.assertRaises(RuntimeError):
            ep.score(trace)

    def test_bad_rewards_are_unscored_and_retained(self):
        for rewards in ({}, {'reward': True}, {'reward': '1'}, {'reward': float('nan')}):
            with self.subTest(rewards=rewards):
                self.backend.rewards = rewards
                ep = self.episode()
                result = ep.score({})
                self.assertIsNone(result['utility'])
                self.assertTrue(result['scoring_error'])
                ep.close()

    def test_validation_deadline_and_close(self):
        ep = self.episode()
        for name, args in [('host_shell', {}), ('terminal_exec', {'command': 'x', 'cwd': '/'}),
                           ('terminal_exec', {'command': 'x', 'timeout_seconds': True})]:
            with self.assertRaises(ValueError):
                ep.execute(name, args)
        ep.deadline = 0
        self.assertEqual(ep.should_stop(), 'time_limit')
        with self.assertRaises(TimeoutError):
            ep.execute('terminal_exec', {'command': 'x'})
        ep.close()
        ep.close()
        self.assertEqual(self.backend.env.stops, 1)
        self.adapter.cleanup(self.root / 'private', 'unique')
        self.assertEqual(self.backend.env.stops, 1)

    def test_start_failure_is_infrastructure_and_cleans_up(self):
        self.backend.env.fail_start = True
        with self.assertRaises(InfrastructureError):
            self.episode()
        self.assertEqual(self.backend.env.stops, 1)

    def test_cleanup_reconstructs_resource_and_checks_identity(self):
        ep = self.episode()
        with self.assertRaises(ValueError):
            self.adapter.cleanup(self.root / 'private', 'other')
        self.adapter.cleanup(self.root / 'private', 'unique')
        self.assertEqual(self.backend.env.stops, 1)
        ep.close()

    def test_verifier_failure_and_timeout_are_unscored(self):
        async def broken(*args):
            raise RuntimeError('verifier failed')
        async def hanging(*args):
            await asyncio.sleep(10)
        for verify in (broken, hanging):
            self.backend.verify = verify
            ep = self.episode()
            ep.task.config.verifier.timeout_sec = 0.001
            result = ep.score({})
            self.assertIsNone(result['utility'])
            self.assertTrue(result['scoring_error'])
            self.assertTrue((self.root / 'private/tb2-scoring-error.json').exists())
            ep.close()

    def test_native_timeout_is_required_and_no_sibling_is_discovered(self):
        (self.root / 'held-out').mkdir()
        self.assertEqual([c['id'] for c in self.adapter.cases()], ['one'])
        self.assertEqual(set(self.adapter.fingerprint['tasks']), {'one'})
        original = self.backend.task
        def no_timeout(path):
            task = original(path)
            task.config.agent.timeout_sec = None
            return task
        self.backend.task = no_timeout
        with self.assertRaises(ValueError):
            TB2Adapter(self.adapter.config, backend=self.backend)

    def test_selection_and_fingerprint(self):
        for ids in ([], ['one', 'one'], ['../outside']):
            with self.assertRaises(ValueError):
                TB2Adapter(dict(tasks_root=str(self.root), case_ids=ids), backend=self.backend)
        old = self.adapter.fingerprint
        (self.root / 'one/task.toml').write_text('changed')
        updated = TB2Adapter(self.adapter.config, backend=self.backend)
        self.assertNotEqual(old, updated.fingerprint)
        self.assertEqual(self.adapter.task_texts(), ['Do the task'])

    def test_immutable_image_pins_are_required_and_fingerprinted(self):
        config = dict(self.adapter.config, require_image_pins=True)
        with self.assertRaisesRegex(ValueError, 'every selected task'):
            TB2Adapter(config, backend=self.backend)
        for image in ('ubuntu:latest', 'ubuntu@sha256:no', 42):
            with self.assertRaisesRegex(ValueError, 'image pins'):
                TB2Adapter(dict(config, pinned_images={'one': image}), backend=self.backend)
        image = 'example/task@sha256:' + 'a' * 64
        adapter = TB2Adapter(dict(config, pinned_images={'one': image}), backend=self.backend)
        self.assertEqual(adapter.tasks['one'].config.environment.docker_image, image)
        self.assertEqual(adapter.fingerprint['pinned_images'], {'one': image})
        other = TB2Adapter(dict(config, pinned_images={'one': image[:-1] + 'b'}), backend=self.backend)
        self.assertNotEqual(adapter.fingerprint, other.fingerprint)

    def test_runtime_dependency_identity_invalidates_fingerprint(self):
        self.backend.runtime_identity = {'python': '3.12.16', 'packages': {'harbor': '0.3.0'}}
        first = TB2Adapter(self.adapter.config, backend=self.backend)
        self.backend.runtime_identity = {'python': '3.12.17', 'packages': {'harbor': '0.3.0'}}
        second = TB2Adapter(self.adapter.config, backend=self.backend)
        self.assertNotEqual(first.fingerprint, second.fingerprint)

    def test_parent_budget_covers_all_native_phases_and_model_retries(self):
        self.adapter.config['teardown_timeout_seconds'] = 7
        timeout = self.adapter.rollout_timeout_seconds(
            self.adapter.cases()[0], dict(request_timeout_seconds=13, max_retries=1))
        self.assertEqual(timeout, 10 + 30 + 10 + 7 + 13 * 2 + 180)
        self.assertTrue(self.episode().grade_after_agent_error)

    def test_parent_cleanup_is_bounded_and_keeps_failed_resource_open(self):
        ep = self.episode()
        async def hanging_stop(delete):
            await asyncio.sleep(10)
        self.backend.env.stop = hanging_stop
        self.adapter.config['teardown_timeout_seconds'] = 0.001
        with self.assertRaises(TimeoutError):
            self.adapter.cleanup(self.root / 'private', 'unique')
        state = json.loads((self.root / 'private/tb2-resource.json').read_text())
        self.assertFalse(state['closed'])
        async def stopped(delete):
            pass
        self.backend.env.stop = stopped
        ep.close()

    def test_suppressed_native_teardown_failure_keeps_resource_recoverable(self):
        ep = self.episode()
        def still_present(resource_id):
            raise RuntimeError('container remains')
        self.backend.assert_stopped = still_present
        with self.assertRaisesRegex(RuntimeError, 'container remains'):
            ep.close()
        state = json.loads((self.root / 'private/tb2-resource.json').read_text())
        self.assertFalse(state['closed'])
        with self.assertRaises(RuntimeError):
            self.adapter.cleanup(self.root / 'private', 'unique')
        self.backend.assert_stopped = lambda resource_id: None
        self.adapter.cleanup(self.root / 'private', 'unique')
        self.assertTrue(json.loads((self.root / 'private/tb2-resource.json').read_text())['closed'])

    def test_native_phase_and_teardown_timeouts_are_validated(self):
        original = self.backend.task
        for field in ('environment', 'verifier'):
            def invalid_timeout(path):
                task = original(path)
                target = getattr(task.config, field)
                setattr(target, 'build_timeout_sec' if field == 'environment' else 'timeout_sec', None)
                return task
            self.backend.task = invalid_timeout
            with self.assertRaisesRegex(ValueError, 'build/verifier'):
                TB2Adapter(self.adapter.config, backend=self.backend)
        self.backend.task = original
        for timeout in (None, True, -1, float('inf')):
            with self.subTest(timeout=timeout), self.assertRaisesRegex(ValueError, 'teardown'):
                TB2Adapter(dict(self.adapter.config, teardown_timeout_seconds=timeout), backend=self.backend)


if __name__ == '__main__':
    unittest.main()
