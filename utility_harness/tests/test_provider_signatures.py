"""Opaque provider state must survive the complete tool round trip."""
import importlib.util
import unittest
from copy import deepcopy
from types import SimpleNamespace

from utility_harness.core.model import Model
from utility_harness.core.harness import Harness
from utility_harness.core.contracts import SafetyHooks


@unittest.skipUnless(importlib.util.find_spec('openai'), 'openai SDK unavailable')
class ProviderSignatureTests(unittest.TestCase):
    def test_parallel_then_sequential_tool_calls_keep_signatures(self):
        from openai.types.chat import ChatCompletion
        payload = {'google': {'thought_signature': 'opaque-signature-1'}}
        requests = []
        responses = iter([
            dict(content=None, extra_content={'google': {'thought_signature': 'message-signature'}},
                 tool_calls=[dict(id='a', type='function', extra_content=payload,
                                 function=dict(name='read', arguments='{}')),
                             dict(id='b', type='function', function=dict(name='read', arguments='{}'))]),
            dict(content=None, tool_calls=[dict(id='c', type='function', thinking_signature='gateway-signature',
                                               function=dict(name='read', arguments='{}'))]),
            dict(content='done')])

        def create(**kwargs):
            requests.append(deepcopy(kwargs))
            msg = next(responses)
            return ChatCompletion.model_validate(dict(id='test', object='chat.completion', created=0,
                model='test', choices=[dict(index=0, finish_reason='tool_calls' if msg.get('tool_calls') else 'stop',
                                           message=dict(role='assistant', **msg))],
                usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15)))

        model = Model.__new__(Model)
        model.config = dict(model='test', max_retries=0)
        model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        model.usage = dict(input_tokens=0, output_tokens=0, total_tokens=0,
                           model_api_call_count=0, usage_missing=False)
        model.response_metadata = []
        trace = Harness(model, SafetyHooks()).run([dict(role='user', content='read')], [], lambda call: 'ok')
        first = requests[1]['messages'][1]
        self.assertEqual(first['extra_content']['google']['thought_signature'], 'message-signature')
        self.assertEqual(first['tool_calls'][0]['extra_content'], payload)
        self.assertNotIn('extra_content', first['tool_calls'][1])
        self.assertEqual(requests[2]['messages'][-2]['tool_calls'][0]['thinking_signature'], 'gateway-signature')
        self.assertEqual(trace['raw_messages'][1]['tool_calls'][0]['extra_content'], payload)
        self.assertEqual(trace['executed_tool_calls'], 3)
        self.assertNotIn('finish_reason', first)
        self.assertNotIn('usage', first)
        self.assertEqual(model.usage['total_tokens'], 45)
