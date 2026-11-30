"""Opt-in local-only browser test: no model calls, email service or live websites."""
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from utility_harness.adapters.clawbench import ClawBenchAdapter, native_module
from utility_harness.core.contracts import AgentHooks
from utility_harness.core.harness import Harness
from utility_harness.storage import read

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.environ.get('UTILITY_HARNESS_DOCKER_TEST') == '1', 'set UTILITY_HARNESS_DOCKER_TEST=1 after build-env')
class DockerTests(unittest.TestCase):
    def test_real_browser_intercepts_local_form_and_cleans_up(self):
        adapter = ClawBenchAdapter({'checkout': str(ROOT / 'ClawBench')})
        self.assertTrue(adapter.image_id, 'Run build-env first')
        ident = 'local-fixture'
        adapter.data[ident] = dict(instruction='Submit the form with name Alex', metadata={},
            time_limit=1, extra_info=[], eval_schema=dict(url_pattern=r'127\.0\.0\.1:8765/commit', method='POST'))
        adapter.mail_settings = lambda: ('offline-key', 'example.test')
        mail = SimpleNamespace(purelymail_request=lambda *a: {})
        def module(root, name):
            return mail if name.endswith('.email') else native_module(root, name)
        resource = 'utility-test-' + uuid.uuid4().hex
        with tempfile.TemporaryDirectory() as tmp, \
             patch('utility_harness.adapters.clawbench.native_module', side_effect=module):
            episode = adapter.open(dict(id=ident,time_limit_seconds=60), tmp, resource)
            try:
                server = '''from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
class Handler(BaseHTTPRequestHandler):
 def do_GET(self):
  self.send_response(200);self.send_header('Content-Type','text/html');self.end_headers()
  self.wfile.write(b'<html><body><form action="/commit" method="post"><input name="name" value="Alex"><button type="submit">Submit</button></form></body></html>')
 def do_POST(self):
  Path('/data/POST_REACHED_SERVER').write_text('failure')
  self.send_response(200);self.end_headers()
HTTPServer(('127.0.0.1',8765),Handler).serve_forever()
'''
                from utility_harness.adapters.clawbench import command
                command([adapter.engine,'exec','-d',resource,'python3','-u','-c',server])
                class LocalModel:
                    def __init__(self):
                        self.usage=dict(total_tokens=0,model_api_call_count=0)
                    def complete(self,messages,tools):
                        import json
                        step=self.usage['model_api_call_count']
                        self.usage['model_api_call_count']+=1
                        if step==0:
                            name,args='browser_navigate',{'url':'http://127.0.0.1:8765/'}
                        elif step==1:
                            text=json.loads(messages[-1]['content'])['text']
                            match=re.search(r'\[Snapshot\]\(([^)]+)\)',text)
                            if not match: raise AssertionError(text)
                            name,args='read_task_file',{'path':match.group(1)}
                        elif step==2:
                            match=re.search(r'button "Submit" \[ref=([^\]]+)\]',messages[-1]['content'])
                            if not match: raise AssertionError(messages[-1]['content'])
                            name,args='browser_click',{'target':match.group(1)}
                        else: raise AssertionError('Loop continued: ' + messages[-1]['content'])
                        return dict(role='assistant',content='',tool_calls=[dict(id=str(step),type='function',
                            function=dict(name=name,arguments=json.dumps(args)))])
                trace=Harness(LocalModel(),AgentHooks()).run(
                    episode.initial_messages,episode.tools,episode.execute,should_stop=episode.should_stop)
                self.assertEqual(trace['stop_reason'],'intercepted')
                self.assertEqual(trace['executed_tool_calls'],3)
                self.assertEqual(trace['requested_tool_calls'],3)
                self.assertEqual([c['function']['name'] for m in trace['raw_messages']
                                  for c in m.get('tool_calls', [])],
                                 ['browser_navigate', 'read_task_file', 'browser_click'])
                self.assertTrue(list(episode.snapshots.glob('page-*.yml')))
                with self.assertRaises(ValueError):
                    episode.execute('read_task_file', {'path': '/data/.playwright-mcp/../interception.json'})
                # The explicit inline observation tool remains usable as well.
                self.assertIn('browser_snapshot', episode.allowed)
                self.assertIn('text', episode.execute('browser_snapshot', {}))
                self.assertEqual(episode.interception['request']['method'],'POST')
                self.assertEqual(episode.exec_container(['test','-e','/data/POST_REACHED_SERVER'],check=False).returncode,1)
                self.assertNotIn('browser_evaluate',episode.allowed)
            finally:
                episode.close()
            self.assertTrue(read(Path(tmp)/'data/interception.json')['intercepted'])
            self.assertGreater((Path(tmp)/'data/actions.jsonl').stat().st_size, 0)
            self.assertGreater((Path(tmp)/'data/requests.jsonl').stat().st_size, 0)
            self.assertTrue(list((Path(tmp)/'data/screenshots').glob('*.png')))
            self.assertGreater((Path(tmp)/'data/recording.mp4').stat().st_size, 0)
            self.assertTrue(list((Path(tmp)/'data/.playwright-mcp').glob('page-*.yml')))
            self.assertTrue(read(Path(tmp)/'resources.json')['email_deleted'])
            self.assertEqual(command([adapter.engine,'inspect',resource],check=False).returncode,1)
