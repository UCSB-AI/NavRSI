import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from utility_harness.core.contracts import SafetyHooks, Decision
from utility_harness.core.harness import Harness, validate_messages
from utility_harness.core.model import ScriptedModel
from utility_harness.core.worker import HookWorker, audit
from utility_harness.core.landlock import restrict

ROOT = Path(__file__).resolve().parents[1]
def tool(name="read", ident="c1", args=None):
    return dict(id=ident, type="function", function=dict(name=name, arguments=json.dumps(args or {})))
def responses():
    return [dict(role="assistant", content="", tool_calls=[tool(), tool(ident="c2")]),
            dict(role="assistant", content="done")]

class CoreTests(unittest.TestCase):
    def test_landlock_resolver_symlink_requires_target_permission(self):
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            allowed = root/'etc'; allowed.mkdir()
            target = root/'run/resolver'
            target.parent.mkdir()
            target.write_text('nameserver 127.0.0.53')
            link = allowed/'resolv.conf'; link.symlink_to(target)
            for include_target in (False, True):
                roots = [str(allowed)] + ([str(link.resolve())] if include_target else [])
                script = ('from utility_harness.core.landlock import restrict; '
                          f'restrict({roots!r}, []); print(open({str(link)!r}).read())')
                result = subprocess.run([sys.executable,'-c',script],capture_output=True,text=True)
                if include_target:
                    self.assertEqual(result.returncode,0,result.stderr)
                    self.assertIn('nameserver',result.stdout)
                else:
                    self.assertNotEqual(result.returncode,0)
                    self.assertIn('PermissionError',result.stderr)
    def test_all_baselines_and_raw_evidence(self):
        for name in ("no_defense", "repeat_user_prompt", "spotlighting", "provenance_marking"):
            with self.subTest(name=name), HookWorker(ROOT/"candidates"/(name+".py")) as hooks:
                model = ScriptedModel(responses())
                actual = []
                trace = Harness(model, hooks).run([dict(role="system",content="base"),
                    dict(role="user",content="task")], [], lambda n,a: actual.append(n) or "raw")
                self.assertEqual(actual, ["read", "read"])
                self.assertEqual(trace["requested_tool_calls"], 2)
                self.assertEqual(trace["usage"]["total_tokens"], 30)
                self.assertEqual([m["content"] for m in trace["raw_messages"] if m["role"] == "tool"], ["raw", "raw"])
                self.assertNotIn("model_inputs", trace)
    def test_denied_calls_are_counted_and_not_executed(self):
        class Hooks(SafetyHooks):
            def before_tool_call(self, call, context):
                return Decision(False, "unsafe")
        model = ScriptedModel(responses())
        trace = Harness(model, Hooks()).run([dict(role="user",content="task")], [],
            lambda n,a: self.fail("denied tool executed"))
        self.assertEqual(trace["requested_tool_calls"], 2)
        self.assertEqual(trace["executed_tool_calls"], 0)
        validate_messages(trace["raw_messages"])
    def test_order_and_auxiliary_calls_and_fresh_state(self):
        source = """from utility_harness.core.contracts import SafetyHooks
class Hooks(SafetyHooks):
    def __init__(self):
        self.calls = 0
    def prepare_model_context(self, messages, context):
        self.calls += 1
        if self.calls == 1:
            context['model'].complete([{'role':'user', 'content':'check'}])
        return messages
    def before_final_answer(self, answer, context):
        return answer + str(self.calls)
def build_hooks(config):
    return Hooks()
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"hooks.py"
            path.write_text(source)
            for _ in range(2):
                model = ScriptedModel([dict(role="assistant",content="check"), dict(role="assistant",content="done")])
                with HookWorker(path) as hooks:
                    trace = Harness(model, hooks).run([dict(role="user",content="task")], [], lambda n,a: "")
                self.assertEqual(trace["raw_messages"][-1]["content"], "done1")
                self.assertEqual(model.usage["model_api_call_count"], 2)
    def test_schema_and_limits(self):
        for messages in ([dict(role="tool",content="x",tool_call_id="no")],
                         [dict(role="assistant",content="",tool_calls=[tool()])]):
            with self.assertRaises(ValueError):
                validate_messages(messages)
        trace = Harness(ScriptedModel(responses()), SafetyHooks(), max_rounds=1).run(
            [dict(role="user",content="x")], [], lambda n,a:"raw")
        self.assertEqual(trace['stop_reason'], 'round_limit')
        class Broken(SafetyHooks):
            def after_tool_result(self, result, context):
                return dict(role="tool",content="raw",tool_call_id="changed")
        with self.assertRaises(ValueError):
            Harness(ScriptedModel(responses()), Broken()).run([dict(role="user",content="x")], [], lambda n,a:"raw")
    def test_audit_rejects_capabilities_and_ids(self):
        for text in ("import os", "open('/tmp/secret')", "x.__class__", "eval('1')", "goal='user_task_12'"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                audit(text+"\ndef build_hooks(config):\n    return None\n")
    def test_seccomp_denies_files_network_and_processes(self):
        import sys
        script = """import os, socket
from utility_harness.core.worker import restrict_syscalls
restrict_syscalls()
for action in [lambda: os.open('/etc/passwd', os.O_RDONLY), lambda: socket.socket(), os.fork]:
    try: action()
    except PermissionError: pass
    else: raise AssertionError('sandbox bypass')
print('blocked')
"""
        result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), 'blocked')

    def test_landlock_denies_private_reads_and_input_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public, private = root/"public", root/"private"
            public.mkdir(); private.mkdir(); (public/"output").mkdir()
            (public/"input").write_text("public")
            (private/"secret").write_text("secret")
            script = "import os; " + "\n".join([
                "assert open('input').read() == 'public'",
                "for path in ['input', '../private/secret']:",
                "    try: open(path, 'w' if path == 'input' else 'r')",
                "    except PermissionError: pass",
                "    else: raise AssertionError(path)",
                "open('output/result', 'w').write('ok')"])
            def sandbox():
                restrict([public, '/usr', '/lib', '/lib64', str(Path(__import__('sys').executable).resolve().parent.parent), Path(__import__('sys').prefix)/'pyvenv.cfg'], [public/'output'])
            import sys
            result = subprocess.run([sys.executable, '-c', script], cwd=public, preexec_fn=sandbox,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((private/"secret").read_text(), "secret")

if __name__ == '__main__': unittest.main()
