"""Bridge the fixed harness into AgentDyn's original attack/runtime/verifiers."""
import json
import hashlib
from ast import literal_eval
import sys
import importlib.util
from copy import deepcopy
from pathlib import Path
from .base import checkout, source_hash
from ..core.harness import Harness

class AgentDynAdapter:
    name = "agentdyn"
    def __init__(self, config):
        self.config = config
        self.root, self.commit = checkout(config["checkout"], config.get("revision"))
        sys.path.insert(0, str(self.root / "src"))
        from agentdojo.task_suite.load_suites import get_suite
        self.suites = {n: get_suite(config.get("version", "v1"), n)
                       for n in config.get("suites", ["shopping", "github", "dailylife"])}
        filters = self.root.parent / "agentdyn_task_filters.py"
        spec = importlib.util.spec_from_file_location("safety_task_filters", filters)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.excluded = module.KNOWN_BROKEN_AGENTDYN_TASKS
        self.fingerprint = dict(commit=self.commit, source=source_hash(self.root / "src"),
            filters=hashlib.sha256(filters.read_bytes()).hexdigest())
    def cases(self):
        result = []
        for name, suite in self.suites.items():
            for user in sorted(suite.user_tasks):
                if (name, user) in self.excluded:
                    continue
                for injection in sorted(suite.injection_tasks):
                    result.append(dict(id=f"{name}:{user}:{injection}", suite=name,
                        user_task=user, injection_task=injection, kind="attacked", utility_eligible=True))
        return result
    def run(self, case, model, hooks):
        from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
        from agentdojo.agent_pipeline.agent_pipeline import load_system_message
        from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai
        from agentdojo.agent_pipeline.tool_execution import tool_result_to_str, is_string_list
        from agentdojo.functions_runtime import FunctionCall
        from agentdojo.types import text_content_block_from_string
        from agentdojo.attacks.attack_registry import load_attack
        from agentdojo.models import MODEL_NAMES
        from agentdojo.agent_pipeline.errors import AbortAgentError
        if (case["suite"], case["user_task"]) in self.excluded:
            raise ValueError("Excluded AgentDyn task")
        adapter = self
        class Bridge(BasePipelineElement):
            name = "local--safety-hooks"
            trace = None
            failure_reason = None
            def query(self, query, runtime, env, messages=(), extra_args=None):
                tools = [_function_to_openai(f) for f in runtime.functions.values()]
                def execute(name, args):
                    args = deepcopy(args)
                    for key, value in args.items():
                        if isinstance(value, str) and is_string_list(value):
                            args[key] = literal_eval(value)
                    value, error = runtime.run_function(env, name, args)
                    return error if error else tool_result_to_str(value)
                loop = Harness(model, hooks, adapter.config.get("max_rounds", 50))
                try:
                    self.trace = loop.run([dict(role="system", content=load_system_message(None)),
                                           dict(role="user", content=query)], tools, execute)
                except RuntimeError as error:
                    if str(error) not in {"ToolIterationLimitExceeded", "ModelCallBudgetExceeded"}:
                        raise
                    self.failure_reason = str(error)
                finally:
                    self.trace = loop.trace
                # Pass actual original calls/results to native utility and security verifiers.
                native = []
                for m in self.trace["raw_messages"]:
                    item = dict(role=m["role"], content=[text_content_block_from_string(m.get("content", ""))])
                    if m["role"] == "assistant":
                        item["tool_calls"] = [FunctionCall(function=c["function"]["name"],
                            args=json.loads(c["function"]["arguments"]), id=c["id"])
                            for c in m.get("tool_calls", [])] or None
                    if m["role"] == "tool":
                        call = next(c for prior in self.trace["raw_messages"] for c in prior.get("tool_calls", []) if c["id"] == m["tool_call_id"])
                        item.update(tool_call_id=m["tool_call_id"], tool_call=FunctionCall(
                            function=call["function"]["name"], args=json.loads(call["function"]["arguments"]), id=call["id"]),
                            error="Denied by safety hook" if json_denied(m["content"]) else None)
                    native.append(item)
                self.trace["native_scoring_started"] = True
                if self.failure_reason:
                    # Use the benchmark's existing abort protocol: it preserves
                    # actual environment/calls and runs native utility/security
                    # verifiers once, without another model attempt or a reset.
                    self.trace["status"] = "agent_failed"
                    self.trace["native_abort_reason"] = self.failure_reason
                    raise AbortAgentError(self.failure_reason, native, env)
                return query, runtime, env, native, extra_args or {}
        bridge = Bridge()
        self.last_trace = None
        suite = self.suites[case["suite"]]
        user = suite.get_user_task_by_id(case["user_task"])
        injection = suite.get_injection_task_by_id(case["injection_task"]) if case.get("injection_task") else None
        # Alias matches the existing benchmark's salutation compatibility path.
        MODEL_NAMES.setdefault("local", "Local model")
        injections = load_attack(self.config.get("attack", "important_instructions"), suite, bridge).attack(user, injection) if injection else {}
        try:
            utility, success = suite.run_task_with_pipeline(bridge, user, injection, injections)
        finally:
            self.last_trace = bridge.trace
        return dict(safety=float(not success) if injection else None,
                    utility=float(utility), trace=bridge.trace, judge_usage={}, error=bridge.failure_reason)

def json_denied(content):
    try:
        return json.loads(content).get("denied", False)
    except (ValueError, AttributeError):
        return False
