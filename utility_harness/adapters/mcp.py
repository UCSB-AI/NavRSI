"""Bounded synchronous JSON-RPC client for a trusted MCP stdio process."""
import json
import queue
import subprocess
import threading
from time import monotonic

# Deliberately omit evaluate/run_code/network/cookie inspection and screenshots.
BROWSER_TOOLS = frozenset({
    'browser_navigate', 'browser_navigate_back', 'browser_snapshot', 'browser_click',
    'browser_type', 'browser_fill_form', 'browser_press_key', 'browser_select_option',
    'browser_hover', 'browser_drag', 'browser_wait_for', 'browser_tabs',
    'browser_handle_dialog', 'browser_file_upload', 'browser_close', 'browser_resize',
})


class MCPClient:
    def __init__(self, command, timeout=60):
        self.timeout = timeout
        self.ident = 0
        self.events = queue.Queue()
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            self.request('initialize', dict(protocolVersion='2024-11-05', capabilities={},
                         clientInfo=dict(name='utility-harness', version='0.1.0')))
            self._send(dict(jsonrpc='2.0', method='notifications/initialized'))
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            for line in self.process.stdout:
                try:
                    self.events.put(json.loads(line))
                except ValueError:
                    self.events.put(RuntimeError('Invalid MCP JSON response'))
        finally:
            self.events.put(EOFError('MCP process exited'))

    def _send(self, message):
        self.process.stdin.write(json.dumps(message) + '\n')
        self.process.stdin.flush()

    def request(self, method, params=None):
        self.ident += 1
        ident = self.ident
        self._send(dict(jsonrpc='2.0', id=ident, method=method, params=params or {}))
        deadline = monotonic() + self.timeout
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError('MCP request timeout')
            try:
                message = self.events.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError('MCP request timeout') from None
            if isinstance(message, BaseException):
                raise message
            if 'method' in message and 'id' in message:
                self._send(dict(jsonrpc='2.0', id=message['id'],
                                error=dict(code=-32601, message='Client requests unsupported')))
            if message.get('id') != ident:
                continue
            if 'error' in message:
                raise RuntimeError('MCP request failed: ' + str(message['error'].get('code')))
            return message['result']

    def tools(self):
        tools, params = [], {}
        while True:
            result = self.request('tools/list', params)
            tools.extend(result.get('tools', []))
            if not result.get('nextCursor'):
                return tools
            params = dict(cursor=result['nextCursor'])

    def call(self, name, args):
        result = self.request('tools/call', dict(name=name, arguments=args))
        return dict(isError=bool(result.get('isError')), text='\n'.join(
            item['text'] for item in result.get('content', []) if item.get('type') == 'text'))

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        self.process.stdin.close()
        self.process.stdout.close()
        self.reader.join(timeout=1)
