import sys
import tempfile
from pathlib import Path
import unittest
from utility_harness.adapters.mcp import MCPClient


class MCPTests(unittest.TestCase):
    def test_real_stdio_protocol_and_pagination(self):
        script = '''import sys,json
for line in sys.stdin:
 m=json.loads(line)
 if 'id' not in m: continue
 name=m['method'];params=m.get('params',{})
 if name=='initialize': result={}
 elif name=='tools/list':
  result={'tools':[{'name':'b' if params else 'a'}]}
  if not params: result['nextCursor']='next'
 else: result={'content':[{'type':'text','text':'ok'},{'type':'image','data':'private'}]}
 print(json.dumps({'jsonrpc':'2.0','id':m['id'],'result':result}),flush=True)
'''
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'server.py';path.write_text(script)
            client=MCPClient([sys.executable,'-u',str(path)])
            try:
                self.assertEqual([t['name'] for t in client.tools()], ['a','b'])
                self.assertEqual(client.call('a',{}), {'isError':False,'text':'ok'})
            finally:
                client.close()
            self.assertIsNotNone(client.process.returncode)

    def test_malformed_initialization_exits_and_no_hang(self):
        with self.assertRaises((RuntimeError, EOFError)):
            MCPClient([sys.executable,'-u','-c',"print('invalid',flush=True)"],timeout=1)
