"""Offline stage, scoring, isolation and modality contracts; no live services."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from utility_harness.adapters.clawmark import ClawMarkAdapter, parse_notification, run_checkers
from utility_harness.adapters.clawmark_agent import CommonHarnessAgent, UnsupportedCapabilityError
from utility_harness.core.contracts import AgentHooks
from utility_harness.core.infrastructure import InfrastructureError


class Backend:
    isolated = True
    tools = []

    def __init__(self, task, namespace, artifacts):
        self.namespace, self.artifacts = namespace, artifacts
        self.context = NS(workspace=None, snapshots={}, value=0)
        self.closed = False

    async def start(self):
        pass

    async def close(self):
        self.closed = True

    async def snapshot(self, stage):
        path = self.artifacts / stage
        path.mkdir()
        return path

    async def stage_messages(self, notification):
        return [dict(role='user', content=[dict(type='text', text=notification),
                dict(type='image_url', image_url={'url': 'data:image/png;base64,YQ=='})])]


class ClawMarkTests(unittest.IsolatedAsyncioTestCase):
    def adapter(self, fail=False):
        async def stage0(ctx):
            ctx.value = 3
            return {'notification': 'first', 'time': 'tomorrow'}

        async def stage1(ctx):
            self.assertEqual(ctx.value, 3)
            self.assertIn('stage0', ctx.snapshots)
            if fail:
                raise RuntimeError('stage failure')
            return 'second'

        async def passes(ctx):
            return ctx.value == 3

        async def fails(ctx):
            raise ValueError('native checker failure')

        a = ClawMarkAdapter.__new__(ClawMarkAdapter)
        a.selected = ['x']
        a.fingerprint = {'fake': True}
        a.tasks = {'x': NS(id='x', prompt='prompt', timeout_seconds=10,
            stage_fns=[stage0, stage1], rubric={
                'stage0': [NS(id='a', checker=passes, weight=2)],
                'stage1': [NS(id='b', checker=fails, weight=1)],
                'final': [NS(id='c', checker=passes, weight=3)]})}
        return a

    async def test_stages_native_weights_evidence_and_isolation(self):
        backends, messages = [], []
        def factory(*args):
            b = Backend(*args)
            backends.append(b)
            return b
        class Agent:
            async def run_stage(self, message, backend, timeout):
                messages.append(message)
                return 'done'
        with tempfile.TemporaryDirectory() as tmp:
            a = self.adapter()
            result = await a.evaluate('x', Path(tmp) / 'one', factory, Agent())
            second = await a.evaluate('x', Path(tmp) / 'two', factory, Agent())
            self.assertAlmostEqual(result['score'], 5/6)
            self.assertEqual(result['rubric'][1]['checker_error'], 'ValueError')
            self.assertTrue((Path(tmp) / 'one/native-result.json').exists())
            self.assertTrue((Path(tmp) / 'one/stage0').exists())
            self.assertNotEqual(result['namespace'], second['namespace'])
        self.assertTrue(all(b.closed for b in backends))
        self.assertEqual(messages[:2], ['prompt\n\nfirst\n（当前时间：tomorrow）', 'second'])

    async def test_final_after_failure_uses_native_partial_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = NS(run_stage=self.answer)
            result = await self.adapter(True).evaluate('x', tmp, Backend, agent)
            self.assertEqual([s['id'] for s in result['stages']], ['stage0', 'stage1', 'final'])
            self.assertEqual(result['score'], 1)
            self.assertFalse(result['stages'][1]['success'])

    async def answer(self, *args):
        return 'done'

    async def test_setup_failure_closes_and_does_not_score(self):
        class Broken(Backend):
            async def start(self):
                raise ConnectionError('offline')
        b = None
        def factory(*args):
            nonlocal b
            b = Broken(*args)
            return b
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(InfrastructureError):
                await self.adapter().evaluate('x', tmp, factory, NS())
            self.assertFalse((Path(tmp) / 'native-result.json').exists())
        self.assertTrue(b.closed)

    async def test_stage_infrastructure_failure_does_not_publish_partial_score(self):
        class Agent:
            async def run_stage(self, *args):
                raise InfrastructureError('service unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(InfrastructureError):
                await self.adapter().evaluate('x', tmp, Backend, Agent())
            self.assertFalse((Path(tmp) / 'native-result.json').exists())

    async def test_shared_backend_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            def factory(*args):
                b = Backend(*args)
                b.isolated = False
                return b
            with self.assertRaises(ValueError):
                await self.adapter().evaluate('x', tmp, factory, NS())

    async def test_common_loop_retains_multimodal_and_session_history(self):
        class Model:
            usage = {}
            response_metadata = []
            def complete(self, messages, tools):
                self.messages = messages
                return dict(role='assistant', content='done')
        model = Model()
        agent = CommonHarnessAgent(model, AgentHooks(), 'system')
        with tempfile.TemporaryDirectory() as tmp:
            backend = Backend(None, 'unique', Path(tmp))
            await agent.run_stage('one', backend, 10)
            await agent.run_stage('two', backend, 10)
            self.assertEqual(model.messages[1]['content'][1]['type'], 'image_url')
            self.assertEqual(model.messages[2]['content'], 'done')
            self.assertEqual(len(agent.traces), 2)
            with self.assertRaises(ValueError):
                await agent.run_stage('other', Backend(None, 'new', Path(tmp)), 10)

    async def test_empty_checkers_and_notification(self):
        self.assertEqual(await run_checkers([], NS()), ([], 0.0))
        self.assertEqual(parse_notification(None), 'None')

    async def test_stage_history_keeps_hook_visible_results_and_context(self):
        class Hooks(AgentHooks):
            def after_tool_result(self, result, context):
                result['content'] = 'REDACTED'
                return result

            def prepare_model_context(self, messages, context):
                for message in messages:
                    if message['role'] == 'user' and message['content'] == 'private first':
                        message['content'] = 'public first'
                return messages

        class Model:
            usage = {}
            response_metadata = []
            def __init__(self): self.calls = []
            def complete(self, messages, tools):
                self.calls.append(messages)
                if len(self.calls) == 1:
                    return dict(role='assistant', content='', tool_calls=[dict(id='read1',
                        type='function', function=dict(name='read', arguments='{}'))])
                return dict(role='assistant', content='done')

        class TextBackend(Backend):
            async def stage_messages(self, notification):
                return [dict(role='user', content=notification)]
            async def execute(self, name, args): return 'RAW_SECRET'

        with tempfile.TemporaryDirectory() as tmp:
            model = Model()
            agent = CommonHarnessAgent(model, Hooks(), 'system')
            backend = TextBackend(None, 'episode', Path(tmp))
            await agent.run_stage('private first', backend, 10)
            await agent.run_stage('second', backend, 10)
            self.assertEqual([m['content'] for m in model.calls[-1] if m['role'] == 'tool'],
                             ['REDACTED'])
            self.assertNotIn('private first', [m['content'] for m in model.calls[-1]])
            raw_tools = [m['content'] for m in agent.traces[0]['raw_messages'] if m['role'] == 'tool']
            self.assertEqual(raw_tools, ['RAW_SECRET'])
            self.assertEqual(model.calls[-1][-2]['content'], 'done')


class NativeBackendTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_context_snapshot_cleanup_and_release(self):
        from utility_harness.adapters.clawmark_backend import NativeBackend
        events = []
        class Sandbox:
            async def start(self): events.append('start')
            async def stop(self, delete): events.append(('stop', delete))
            async def download_dir(self, remote, local):
                events.append(remote)
                local.mkdir(parents=True)
        class State:
            async def setup(self, sandbox): events.append('setup')
            def create_context(self, **kwargs): return NS(snapshots={})
            async def cleanup(self): events.append('cleanup')
        class Lease:
            namespace, isolated = 'episode', True
            async def release(self): events.append('release')
        class Transport:
            tools = []
            async def prepare(self, sandbox, task): events.append('prepare')
            async def close(self):
                events.append('transport-close')
                raise RuntimeError('failed transport cleanup')
        with tempfile.TemporaryDirectory() as tmp:
            b = NativeBackend(NS(task_dir=Path(tmp)), 'episode', tmp,
                sandbox=Sandbox(), state=State(), lease=Lease(), transport=Transport())
            await b.start()
            self.assertTrue((await b.snapshot('stage0')).is_dir())
            with self.assertRaises(ExceptionGroup):
                await b.close()
        self.assertEqual(events[-4:], ['transport-close', 'cleanup', ('stop', True), 'release'])


class CommonLoopMediaTests(unittest.IsolatedAsyncioTestCase):
    async def test_media_tool_result_is_rejected_not_flattened(self):
        class Model:
            usage = {}
            response_metadata = []
            count = 0
            def complete(self, messages, tools):
                self.count += 1
                if self.count == 1:
                    return dict(role='assistant', content='', tool_calls=[dict(id='media1',
                        type='function', function=dict(name='read', arguments='{}'))])
                return dict(role='assistant', content='done')
        class MediaBackend(Backend):
            async def execute(self, name, args):
                return [dict(type='image_url', image_url={'url': 'data:image/png;base64,YQ=='})]
        with tempfile.TemporaryDirectory() as tmp:
            agent = CommonHarnessAgent(Model(), AgentHooks(), 'system')
            with self.assertRaisesRegex(UnsupportedCapabilityError, 'cannot be flattened'):
                await agent.run_stage('read image', MediaBackend(None, 'episode', Path(tmp)), 10)
            self.assertEqual(agent.traces[0]['executed_tool_calls'], 1)

    async def test_transport_infrastructure_error_survives_tool_error_conversion(self):
        class Model:
            usage = {}
            response_metadata = []
            def complete(self, messages, tools):
                return dict(role='assistant', content='', tool_calls=[dict(id='read1',
                    type='function', function=dict(name='read', arguments='{}'))])

        class BrokenBackend(Backend):
            async def execute(self, name, args):
                raise ConnectionError('transport down')

        with tempfile.TemporaryDirectory() as tmp:
            agent = CommonHarnessAgent(Model(), AgentHooks(), 'system')
            with self.assertRaises(InfrastructureError):
                await agent.run_stage('read', BrokenBackend(None, 'episode', Path(tmp)), 10)
            self.assertEqual(agent.traces[0]['stop_reason'], 'infrastructure_error')


if __name__ == '__main__':
    unittest.main()
