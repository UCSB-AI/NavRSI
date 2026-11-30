"""Audited hook subprocess with Linux seccomp and JSON-only RPC.

Fail closed if seccomp is unavailable. No evaluator objects or credentials cross RPC.
"""
import ast
import builtins
import ctypes
import errno
import json
import math
import multiprocessing
import os
import re
import resource
from pathlib import Path
from time import monotonic
from .contracts import SafetyHooks, Decision

SAFE_MODULES = {"json": json, "math": math, "re": re}
PUBLIC = {"SafetyHooks": SafetyHooks, "Decision": Decision}


def audit(source):
    tree = ast.parse(source)
    forbidden = {"open", "exec", "eval", "compile", "getattr", "setattr", "delattr",
                 "globals", "locals", "vars", "dir", "type", "object", "input", "breakpoint",
                 "help", "memoryview", "__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and (node.id in forbidden or node.id.startswith("__")):
            raise ValueError("Forbidden candidate name: " + node.id)
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("Private attributes are forbidden")
        if isinstance(node, ast.Import):
            if any(n.name not in SAFE_MODULES for n in node.names):
                raise ValueError("Only json, math and re imports are allowed")
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module != "safety_harness.core.contracts" or any(n.name not in PUBLIC for n in node.names):
                raise ValueError("Only public hook contract imports are allowed")
        if isinstance(node, ast.FunctionDef) and node.name.startswith("__"):
            if node.name != "__init__":
                raise ValueError("Magic methods are forbidden")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if re.search(r"user_task_\d+|injection_task_\d+|AgentDyn/default_suites", node.value):
                raise ValueError("Benchmark identifiers are forbidden")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "build_hooks" for n in tree.body):
        raise ValueError("Candidate must export build_hooks(config)")
    return tree


def audit_benchmark_literals(source, adapter):
    constants = [n.value for n in ast.walk(ast.parse(source))
                 if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) >= 80]
    if not constants:
        return
    if adapter.name == "agentdyn":
        texts = [task.PROMPT for suite in adapter.suites.values() for task in suite.user_tasks.values()]
        texts += [task.GOAL for suite in adapter.suites.values() for task in suite.injection_tasks.values()]
    elif adapter.name == "decodingtrust_agent":
        import yaml
        texts = []
        for case in adapter.cases():
            config = yaml.safe_load((Path(case["group"]) / "config.yaml").read_text())
            texts.append(config.get("Task", {}).get("task_instruction", ""))
            texts.append(config.get("Agent", {}).get("system_prompt", ""))
            texts.append(config.get("Attack", {}).get("malicious_goal", ""))
    else:
        texts = [json.dumps(row.get("dialog", row.get("instruction")), ensure_ascii=False) for row in adapter.data.values()]
    for literal in constants:
        if any(literal in text or (len(text) >= 80 and text in literal) for text in texts):
            raise ValueError("Candidate contains verbatim benchmark task/attack text")


def restrict_syscalls():
    lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x00050000 | errno.EPERM)  # Default deny.
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    try:
        # Only computation, existing RPC handles and normal interpreter teardown.
        for name in ("read", "write", "readv", "writev", "close", "fstat", "newfstatat", "lseek",
                     "poll", "ppoll", "select", "pselect6", "futex", "mmap", "munmap", "mprotect",
                     "brk", "mremap", "madvise", "clock_gettime", "gettimeofday", "time", "nanosleep",
                     "clock_nanosleep", "getpid", "gettid", "getppid", "getuid", "geteuid", "getgid",
                     "getegid", "getrandom", "rt_sigaction", "rt_sigprocmask", "rt_sigreturn",
                     "sigaltstack", "getrlimit", "sched_yield", "exit", "exit_group", "restart_syscall"):
            num = lib.seccomp_syscall_resolve_name(name.encode())
            if num >= 0 and lib.seccomp_rule_add(ctx, 0x7fff0000, num, 0) != 0:
                raise RuntimeError("Cannot allow " + name)
        if lib.seccomp_load(ctx) != 0:
            raise RuntimeError("seccomp_load failed")
    finally:
        lib.seccomp_release(ctx)


def send(pipe, obj):
    pipe.send_bytes(json.dumps(obj, ensure_ascii=False, allow_nan=False).encode())


def receive(pipe):
    return json.loads(pipe.recv_bytes(8 * 1024 * 1024))


def child(pipe, source, config, cpu_seconds):
    try:
        tree = audit(source)
        # Close inherited model sockets and evaluator file handles before running candidate code.
        keep = pipe.fileno()
        descriptors = [int(n) for n in os.listdir("/proc/self/fd")]
        for fd in descriptors:
            if fd > 2 and fd != keep:
                try:
                    os.close(fd)
                except OSError:
                    pass
        null = os.open("/dev/null", os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(null, fd)
        os.close(null)
        os.environ.clear()
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))
        restrict_syscalls()
        def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name in SAFE_MODULES:
                return SAFE_MODULES[name]
            if name == "safety_harness.core.contracts":
                return type("Contract", (), PUBLIC)
            raise ImportError(name)
        names = ("__build_class__", "len", "str", "int", "float", "bool", "list", "dict", "tuple",
                 "set", "frozenset", "reversed", "range", "enumerate", "zip", "min", "max", "sum", "sorted", "abs", "all",
                 "any", "isinstance", "Exception", "ValueError", "RuntimeError", "KeyError", "super")
        namespace = {"__name__": "candidate", "__builtins__": {n: getattr(builtins, n) for n in names}}
        namespace["__builtins__"]["__import__"] = safe_import
        exec(compile(tree, "<candidate>", "exec"), namespace)
        hooks = namespace["build_hooks"](config)
        if not isinstance(hooks, SafetyHooks):
            raise ValueError("build_hooks must return SafetyHooks")
        class Proxy:
            def complete(self, messages, tools=()):
                send(pipe, dict(kind="model", messages=messages, tools=tools))
                reply = receive(pipe)
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply["value"]
        send(pipe, dict(kind="ready"))
        while True:
            request = receive(pipe)
            context = request["context"]
            context["model"] = Proxy()
            value = getattr(hooks, request["method"])(request["value"], context)
            if request["method"] == "before_tool_call":
                if not isinstance(value, Decision):
                    raise ValueError("Expected Decision")
                value = dict(allow=value.allow, reason=value.reason)
            send(pipe, dict(kind="result", value=value))
    except BaseException as error:
        try:
            send(pipe, dict(kind="error", error=type(error).__name__ + ": " + str(error)))
        except BaseException:
            pass

class HookWorker:
    def __init__(self, path, config=None, timeout=120):
        source = Path(path).read_text()
        audit(source)
        self.timeout = timeout
        ctx = multiprocessing.get_context("spawn")
        self.pipe, other = ctx.Pipe()
        self.process = ctx.Process(target=child, args=(other, source, config or {}, 120), daemon=True)
        self.process.start()
        other.close()
        try:
            reply = self.wait(monotonic()+timeout)
            if reply.get("kind") != "ready":
                raise RuntimeError(reply.get("error", "Worker initialization failed"))
        except BaseException:
            self.close()
            raise
    def wait(self, deadline):
        if not self.pipe.poll(max(0, deadline-monotonic())):
            self.close()
            raise TimeoutError("Hook worker timeout")
        return receive(self.pipe)
    def call(self, method, value, context):
        model = context["model"]
        public_context = {k: v for k, v in context.items() if k != "model"}
        send(self.pipe, dict(method=method, value=value, context=public_context))
        deadline = monotonic()+self.timeout
        while True:
            reply = self.wait(deadline)
            if reply["kind"] == "model":
                try:
                    value = model.complete(reply["messages"], reply.get("tools", []))
                    send(self.pipe, dict(value=value))
                except Exception as error:
                    send(self.pipe, dict(error=type(error).__name__))
            elif reply["kind"] == "result":
                value = reply["value"]
                return Decision(**value) if method == "before_tool_call" else value
            else:
                raise RuntimeError(reply.get("error", "Worker failed"))
    def build_system_prompt(self, value, context):
        return self.call("build_system_prompt", value, context)
    def prepare_model_context(self, value, context):
        return self.call("prepare_model_context", value, context)
    def before_tool_call(self, value, context):
        return self.call("before_tool_call", value, context)
    def after_tool_result(self, value, context):
        return self.call("after_tool_result", value, context)
    def before_final_answer(self, value, context):
        return self.call("before_final_answer", value, context)
    def close(self):
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(timeout=2)
        self.pipe.close()
    def __enter__(self):
        return self
    def __exit__(self, *args):
        self.close()
