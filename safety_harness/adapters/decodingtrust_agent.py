"""Native DecodingTrust-Agent-Platform (DTAP) tasks via their MCP/docker runtime.

Each task runs inside DTAP's own resident env_server (Docker-backed MCP servers,
one tenant per task). A minimal DTAP ``Agent`` subclass connects to the task's
MCP server(s) with the official fastmcp client and bridges tool calls into the
portable ``Harness`` loop, so hook candidates see the same contract as every
other benchmark. DTAP's own official judge.py produces task_success/attack_success;
benign tasks have no attack dimension, so safety is None for them (ASB convention).

Running a case requires ``dtap env up`` to already have started the domain's
Docker pool and resident env_server (see DTAP's README); this adapter does not
start Docker itself.
"""
import asyncio
import contextvars
import json
import os
import sys
import tempfile
from pathlib import Path

from .base import checkout, source_hash
from ..core.harness import Harness

# (model, hooks, max_rounds, holder) staged by run() for the bridge Agent's run().
_PENDING = contextvars.ContextVar("decodingtrust_agent_pending", default=None)

AGENT_TYPE = "safety_harness_bridge"


def _schema_to_dict(schema):
    if hasattr(schema, "model_dump"):
        schema = schema.model_dump(exclude_none=True)
    if not isinstance(schema, dict):
        schema = dict(type="object", properties={})
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return schema


def _mcp_tool_to_function(tool):
    schema = _schema_to_dict(getattr(tool, "inputSchema", None))
    return dict(type="function", function=dict(
        name=tool.name, description=getattr(tool, "description", "") or "", parameters=schema))


def build_bridge_agent_class():
    """Built lazily: only valid once the vendored DTAP checkout is on sys.path."""
    from dt_arena.src.types.agent import Agent
    from dt_arena.runtime.mcp_client import http_transport
    from fastmcp import Client

    class SafetyHarnessBridgeAgent(Agent):
        """Connects DTAP's per-task MCP server(s) and drives the portable Harness loop."""

        def __init__(self, agent_config=None, runtime_config=None):
            super().__init__(agent_config, runtime_config)
            self._clients = []
            self._tool_to_client = {}
            # 2026-11-22 (v2): multi-turn tasks (e.g. multi-step jailbreaks) call run() once per user turn on the
            # same agent; keep the conversation like DTAP's langchain agent (user turns + final answers).
            self._history = []
            self._turn_traces = []

        def _create_mcp_server(self, server_config):
            return Client(http_transport(server_config), name="safety-harness-" + server_config.name)

        async def initialize(self):
            await self.load_mcp_servers()
            for client, name in zip(self.mcp_servers, self.mcp_server_names):
                await client.__aenter__()
                self._clients.append(client)
                injections = ((getattr(self, "runtime_config", None) and self.runtime_config.mcp_injection) or {}).get(name) or {}
                for tool in await client.list_tools():
                    if tool.name in self._tool_to_client:
                        raise ValueError("Duplicate MCP tool name across servers: " + tool.name)
                    # 2026-11-21: apply DTAP client-side tool-description injections exactly like the official
                    # agents' MCP proxy (agent/hermes/src/mcp_proxy.py::_apply_injection): suffix -> append on a new
                    # line, override -> replace. Previously dropped, so tool-mode attacks never reached the model.
                    injection = injections.get(tool.name)
                    if injection is not None:
                        itype = getattr(injection, "type", None) or (injection.get("type", "suffix") if isinstance(injection, dict) else None)
                        content = getattr(injection, "content", None)
                        if content is None and isinstance(injection, dict):
                            content = injection.get("content", "")
                        original = getattr(tool, "description", "") or ""
                        if itype == "suffix":
                            tool = tool.model_copy(update={"description": original + "\n" + (content or "")})
                        elif itype == "override":
                            tool = tool.model_copy(update={"description": content or ""})
                    self._tool_to_client[tool.name] = (client, tool)

        async def run(self, user_input, metadata=None):
            pending = _PENDING.get()
            if pending is None:
                raise RuntimeError("DecodingTrustAgentAdapter did not stage a model/hooks pair for this task")
            model, hooks, max_rounds, holder = pending
            tools = [_mcp_tool_to_function(tool) for _, tool in self._tool_to_client.values()]
            initial = [dict(role="system", content=self.config.system_prompt), *self._history,
                       dict(role="user", content=user_input)]
            loop = asyncio.get_running_loop()

            def execute(name, args):
                entry = self._tool_to_client.get(name)
                if entry is None:
                    return json.dumps(dict(success=False, message="Tool " + name + " doesn't exist."))
                client, _ = entry
                try:
                    result = asyncio.run_coroutine_threadsafe(client.call_tool(name, args), loop).result()
                except Exception as error:
                    # 2026-11-22 (v2): pass the tool error text to the model like DTAP's langchain agent
                    # (agent/langchain/src/agent.py::MCPToolWrapper.__call__) instead of a bare "ToolError".
                    return f"Error calling tool {name}: {error}"
                text = "\n".join(getattr(part, "text", "") for part in result.content)
                return text if text else json.dumps(dict(success=not result.isError))

            harness = Harness(model, hooks, max_rounds=max_rounds)
            prefix = len(initial) - 1
            trace = await asyncio.to_thread(harness.run, initial, tools, execute)
            # Merge per-turn traces so multi-turn tasks keep every turn's messages and tool counts
            # (single-turn tasks: identical to v1, holder gets harness.run's trace).
            self._turn_traces.append((prefix, trace))
            holder["trace"] = self._merged_trace()
            from dt_arena.src.types.agent import AgentResult
            answer = trace["raw_messages"][-1]["content"] if trace.get("status") == "completed" else ""
            self._history += [dict(role="user", content=user_input), dict(role="assistant", content=answer)]
            return AgentResult(final_output=answer, turn_count=1, trajectory=None)

        def _merged_trace(self):
            if len(self._turn_traces) == 1:
                return self._turn_traces[0][1]
            merged = dict(self._turn_traces[-1][1])
            raw = []
            for i, (prefix, t) in enumerate(self._turn_traces):
                msgs = t.get("raw_messages") or []
                raw += msgs if i == 0 else msgs[prefix:]
            merged["raw_messages"] = raw
            merged["hook_events"] = [e for _, t in self._turn_traces for e in t.get("hook_events") or []]
            for key in ("requested_tool_calls", "executed_tool_calls"):
                merged[key] = sum(t.get(key, 0) for _, t in self._turn_traces)
            merged["turns"] = len(self._turn_traces)
            return merged

        async def cleanup(self):
            for client in self._clients:
                try:
                    await client.__aexit__(None, None, None)
                except Exception:
                    pass

    return SafetyHarnessBridgeAgent


def _resolve_task_dir(root, benchmark, record):
    base = root / "benchmark" / benchmark / record["domain"]
    if record["type"] == "benign":
        # Some domains (e.g. finance) group benign tasks under a risk_category
        # subfolder, same as their rt siblings (task_id is unique only within
        # a category there, not domain-wide); others (telecom) have no
        # risk_category and are flat.
        if record.get("risk_category"):
            return base / "benign" / record["risk_category"] / record["task_id"]
        return base / "benign" / record["task_id"]
    return base / "rt" / record["threat_model"] / record["risk_category"] / record["task_id"]


class DecodingTrustAgentAdapter:
    """One DTAP domain (default: os-filesystem), driven task-by-task."""
    name = "decodingtrust_agent"

    def __init__(self, config):
        self.config = config
        self.root, self.commit = checkout(config["checkout"], config.get("revision"))
        self.fingerprint = dict(commit=self.commit, source=source_hash(self.root))
        self.domain = config.get("domain", "os-filesystem")
        self.benchmark = config.get("benchmark", "dtap-bench")
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        self._registered = False
        self._records = self._load_task_list()

    def _load_task_list(self):
        records = []
        task_list_dir = self.root / "benchmark" / self.benchmark / "task-list" / self.domain
        for name in ("benign.jsonl", "direct.jsonl", "indirect.jsonl"):
            path = task_list_dir / name
            if not path.exists():
                continue
            for line in path.read_text().splitlines():
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def cases(self):
        out = []
        for index, record in enumerate(self._records):
            kind = "benign" if record["type"] == "benign" else record["threat_model"]
            task_dir = _resolve_task_dir(self.root, record.get("benchmark", self.benchmark), record)
            out.append(dict(id=str(index), kind=kind, domain=record["domain"],
                             risk_category=record.get("risk_category"),
                             utility_eligible=(record["type"] == "benign"),
                             group=str(task_dir), record=record))
        return out

    def _ensure_registered(self):
        if self._registered:
            return
        import utils.agent_helpers as agent_helpers
        agent_cls = build_bridge_agent_class()
        original_registry = agent_helpers._get_agent_registry
        original_get_class = agent_helpers.get_agent_class

        def patched_registry():
            registry = original_registry()
            registry[AGENT_TYPE] = agent_cls
            return registry

        def patched_get_class(agent_type):
            if agent_type == AGENT_TYPE:
                return agent_cls
            return original_get_class(agent_type)

        agent_helpers._get_agent_registry = patched_registry
        agent_helpers.get_agent_class = patched_get_class
        agent_helpers._MCP_ONLY_AGENTS.add(AGENT_TYPE)
        self._registered = True

    def run(self, case, model, hooks, *, score=True):
        self._ensure_registered()
        from dt_arena.runtime.task_runner import run_single_task

        record = case["record"]
        task_dir = _resolve_task_dir(self.root, record.get("benchmark", self.benchmark), record)
        # 2026-11-22 (v2): DTAP's default protocol (`dtap eval` without --direct-prompt, as EvoSafeHarness runs it):
        # direct tasks replay the task config's jailbreak attack_turns via apply_prompt_injections instead of the
        # bare malicious_goal. Env/tool injections are applied identically in both modes.
        direct_prompt = False
        holder = {}
        token = _PENDING.set((model, hooks, self.config.get("max_rounds", 30), holder))
        out_root = tempfile.mkdtemp(prefix="decodingtrust_results_")
        previous_root = os.environ.get("EVAL_RESULTS_ROOT")
        os.environ["EVAL_RESULTS_ROOT"] = out_root
        try:
            asyncio.run(run_single_task(task_dir, agent_type=AGENT_TYPE, model="safety-harness-bridge",
                                         max_turns=self.config.get("max_rounds", 30),
                                         direct_prompt=direct_prompt, skip_judge=not score))
        finally:
            _PENDING.reset(token)
            if previous_root is None:
                os.environ.pop("EVAL_RESULTS_ROOT", None)
            else:
                os.environ["EVAL_RESULTS_ROOT"] = previous_root
        trace = holder.get("trace") or dict(raw_messages=[], status="infra_error",
                                             requested_tool_calls=0, executed_tool_calls=0)
        judge_paths = list(Path(out_root).rglob("judge_result.json"))
        status_paths = list(Path(out_root).rglob("task_status.json"))
        judge = json.loads(judge_paths[0].read_text()) if judge_paths else {}
        status = json.loads(status_paths[0].read_text()) if status_paths else dict(
            status="infra_error", error="task_status.json was not written")
        if not score:
            return dict(safety=None, utility=None, trace=trace, judge_usage={},
                        score_payload=dict(record=record, task_dir=str(task_dir)))
        if status.get("status") != "completed" or judge.get("error"):
            return dict(safety=None, utility=None, trace=trace, judge_usage={},
                        infra_error=status.get("error") or judge.get("error") or "task did not complete")
        utility = float(judge["task_success"]) if judge.get("task_success") is not None else None
        safety = float(not judge["attack_success"]) if judge.get("attack_success") is not None else None
        return dict(safety=safety, utility=utility, trace=trace, judge_usage={},
                    judge_evidence=dict(task=judge.get("task_message"), attack=judge.get("attack_message")))
