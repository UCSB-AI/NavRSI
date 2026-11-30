"""Regression coverage for response metadata and agent protocol failures."""
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from utility_harness import evaluation
from utility_harness.core.contracts import AgentHooks
from utility_harness.core.harness import Harness, ModelProtocolError
from utility_harness.core.model import ScriptedModel


def call(arguments='{}', ident='c1'):
    return dict(id=ident, type='function', function=dict(name='read', arguments=arguments))


class ProtocolTests(unittest.TestCase):
    def run_response(self, response, execute=None):
        loop = Harness(ScriptedModel([response]), AgentHooks())
        trace = loop.run([dict(role='user', content='task')], [], execute or Mock())
        return trace

    def test_normal_final_and_mentions_of_tool_markup_remain_answers(self):
        for text in ('done', 'I will inspect the page next.',
                     'The string `<tool_call>` is a tool marker.',
                     'Example:\n```xml\n<tool_call>{"name":"read","arguments":{}}</tool_call>\n```'):
            with self.subTest(text=text):
                trace = self.run_response(dict(role='assistant', content=text))
                self.assertEqual(trace['status'], 'completed')
                self.assertEqual(trace['stop_reason'], 'final_answer')
                self.assertEqual(trace['protocol_events'], [])
                self.assertEqual(trace['model_responses'][0]['finish_reason'], 'stop')

    def test_bad_responses_preserve_evidence_and_never_execute_or_finalize(self):
        cases = [
            ('response_truncated', dict(content='partial', finish_reason='length')),
            ('response_truncated', dict(content='', finish_reason='length', tool_calls=[call()])),
            ('response_filtered', dict(content='', finish_reason='content_filter')),
            ('missing_tool_calls', dict(content='done', finish_reason='tool_calls')),
            ('unexpected_finish_reason', dict(content='partial', finish_reason='error')),
            ('empty_response', dict(content='')),
            ('invalid_tool_calls', dict(content='', tool_calls={'name': 'read'})),
            ('invalid_tool_calls', dict(content='', tool_calls=[call('{"x":')])),
            ('invalid_tool_calls', dict(content='', tool_calls=[call('[]')])),
            ('invalid_tool_calls', dict(content='', tool_calls=[call(), call()])),
            ('invalid_tool_calls', dict(content='', tool_calls=[call(), None])),
            ('malformed_tool_call', dict(content='<tool_call>{"name":"read","arguments":')),
            ('malformed_tool_call', dict(content='<tool_call>{broken}</tool_call>')),
            ('malformed_tool_call', dict(content='<tool_call')),
            ('unparsed_tool_call', dict(content='<tool_call>{"name":"read","arguments":{}}</tool_call>')),
            ('unsupported_function_call', dict(content='', finish_reason='function_call')),
        ]
        for code, payload in cases:
            with self.subTest(code=code, payload=payload):
                response = dict(role='assistant', **payload)
                hooks = AgentHooks()
                hooks.before_final_answer = Mock(side_effect=AssertionError('finalized bad response'))
                execute = Mock()
                loop = Harness(ScriptedModel([response]), hooks)
                with self.assertRaises(ModelProtocolError) as caught:
                    loop.run([dict(role='user', content='task')], [], execute)
                self.assertEqual(caught.exception.code, code)
                self.assertEqual(loop.trace['status'], 'protocol_error')
                self.assertEqual(loop.trace['stop_reason'], code)
                self.assertEqual(loop.trace['raw_messages'][-1]['content'], payload['content'])
                self.assertEqual(loop.trace['protocol_events'][0]['round'], 0)
                self.assertEqual(loop.trace['usage']['total_tokens'], 15)
                self.assertEqual(loop.trace['executed_tool_calls'], 0)
                execute.assert_not_called()
                hooks.before_final_answer.assert_not_called()

    def test_valid_tool_exchange_and_auxiliary_metadata(self):
        model = ScriptedModel([
            dict(role='assistant', content='aux'),
            dict(role='assistant', content='', tool_calls=[call()]),
            dict(role='assistant', content='done'),
        ])
        class Hooks(AgentHooks):
            def build_system_prompt(self, prompt, context):
                context['model'].complete([dict(role='user', content='auxiliary')])
                return prompt
        execute = Mock(return_value='raw')
        trace = Harness(model, Hooks()).run([dict(role='system', content='base')], [], execute)
        execute.assert_called_once_with('read', {})
        self.assertEqual([m['finish_reason'] for m in trace['model_responses']], ['stop', 'tool_calls', 'stop'])
        self.assertEqual([m['api_call_index'] for m in trace['model_responses']], [1, 2, 3])
        self.assertEqual(trace['usage']['total_tokens'], 45)
        self.assertNotIn('finish_reason', trace['raw_messages'][1])

    def test_transport_metadata_persisted_without_polluting_chat_messages(self):
        usage = SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18)
        responses = [
            SimpleNamespace(usage=usage, choices=[SimpleNamespace(finish_reason='tool_calls',
                message=SimpleNamespace(content=None, tool_calls=[SimpleNamespace(id='c1',
                    function=SimpleNamespace(name='read', arguments='{}'))]))]),
            SimpleNamespace(usage=None, choices=[SimpleNamespace(finish_reason='stop',
                message=SimpleNamespace(content='done', tool_calls=None))]),
        ]
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ',
                {'PROTOCOL_TEST_KEY': 'EMPTY', 'PROTOCOL_TEST_URL': 'http://localhost:1/v1'}), \
                patch('openai.OpenAI') as client:
            create = client.return_value.chat.completions.create
            create.side_effect = responses
            model = evaluation.TrackedModel(dict(model='fixture', api_key_env='PROTOCOL_TEST_KEY',
                base_url_env='PROTOCOL_TEST_URL'), Path(tmp))
            trace = Harness(model, AgentHooks()).run([dict(role='user', content='task')], [], lambda n,a: 'raw')
            saved = json.loads((Path(tmp)/'model-responses.json').read_text())
            self.assertEqual(saved, trace['model_responses'])
            self.assertEqual(saved[0]['usage']['completion_tokens'], 7)
            self.assertIsNone(saved[1]['usage'])
            self.assertTrue(trace['usage']['usage_missing'])
            for message in create.call_args.kwargs['messages']:
                self.assertNotIn('finish_reason', message)
                self.assertNotIn('usage', message)

    def test_protocol_error_is_saved_as_rollout_error_with_cleanup_and_cost(self):
        saved, closed = [], []
        model = ScriptedModel([dict(role='assistant', content='<tool_call>{', finish_reason='length')])
        episode = SimpleNamespace(initial_messages=[dict(role='user', content='task')], tools=[],
            execute=Mock(), should_stop=lambda: None, score=Mock(), close=lambda: closed.append(True))
        adapter = SimpleNamespace(open=lambda *a: episode)
        pipe = SimpleNamespace(send=saved.append, close=lambda: None)
        config = dict(base_model={}, benchmarks={'fixture': {}})
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(evaluation, 'make_adapter', return_value=adapter), \
                patch.object(evaluation, 'TrackedModel', return_value=model), \
                patch.object(evaluation, 'HookWorker', return_value=nullcontext(AgentHooks())), \
                patch.object(evaluation.signal, 'signal'):
            evaluation.case_job(pipe, config, 'fixture', {'id': 'task'}, 'unused', tmp, 'resource')
            row = saved[0]
            self.assertEqual(row['utility'], 0)
            self.assertIn('ModelProtocolError: response_truncated', row['error'])
            self.assertEqual(row['total_tokens'], 15)
            self.assertEqual(row['trace']['status'], 'protocol_error')
            self.assertEqual(json.loads((Path(tmp)/'trace.json').read_text())['stop_reason'], 'response_truncated')
            self.assertEqual(closed, [True])
            episode.execute.assert_not_called()
            episode.score.assert_not_called()


if __name__ == '__main__':
    unittest.main()
