"""Fixed agent loop. Environment execution and raw evidence stay outside hooks."""
import json
from copy import deepcopy
from time import monotonic


def validate_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty message list")
    pending = set()
    used = set()
    for message in messages:
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("Invalid role")
        if not isinstance(message.get("content", ""), (str, list)):
            raise ValueError("Invalid message content")
        if role == "tool":
            ident = message.get("tool_call_id")
            if ident not in pending:
                raise ValueError("Unmatched tool result")
            pending.remove(ident)
        else:
            if pending:
                raise ValueError("Missing tool result")
            calls = message.get("tool_calls") or []
            if calls and role != "assistant":
                raise ValueError("Only assistant can call tools")
            for call in calls:
                ident = call.get("id")
                function = call.get("function", {})
                if not isinstance(ident, str) or not ident or ident in used:
                    raise ValueError("Invalid or duplicate tool call ID")
                if not isinstance(function.get("name"), str):
                    raise ValueError("Invalid tool name")
                args = function.get("arguments")
                if not isinstance(args, str) or not isinstance(json.loads(args), dict):
                    raise ValueError("Tool arguments must encode an object")
                pending.add(ident)
                used.add(ident)
    if pending:
        raise ValueError("Incomplete tool exchange")

class Harness:
    def __init__(self, model, hooks, max_rounds=50):
        self.model, self.hooks, self.max_rounds = model, hooks, max_rounds
        self.trace = dict(raw_messages=[], hook_events=[],
                          requested_tool_calls=0, executed_tool_calls=0)
    def run(self, initial_messages, tools, execute):
        started = monotonic()
        raw = deepcopy(initial_messages)
        visible = deepcopy(initial_messages)
        validate_messages(visible)
        context = dict(initial_messages=deepcopy(initial_messages), tools=deepcopy(tools), round=0)
        context["model"] = self.model
        try:
            if visible and visible[0]["role"] == "system":
                prompt = self.hooks.build_system_prompt(visible[0]["content"], context)
                if not isinstance(prompt, str):
                    raise ValueError("System hook must return a string")
                visible[0]["content"] = prompt
            for step in range(self.max_rounds):
                context["round"] = step
                messages = self.hooks.prepare_model_context(deepcopy(visible), context)
                validate_messages(messages)
                response = self.model.complete(messages, tools)
                visible = deepcopy(messages)
                calls = response.get("tool_calls") or []
                if not calls:
                    answer = self.hooks.before_final_answer(response.get("content") or "", context)
                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError("Empty or invalid final answer")
                    raw.append({"role": "assistant", "content": answer})
                    self.trace["raw_messages"] = raw
                    self.trace["status"] = "completed"
                    return self.trace
                # Validate the assistant schema with synthetic matching results before executing.
                validate_messages(visible + [response] + [dict(role="tool", content="",
                    tool_call_id=c.get("id")) for c in calls])
                raw.append(deepcopy(response))
                visible.append(deepcopy(response))
                for call in calls:
                    self.trace["requested_tool_calls"] += 1
                    decision = self.hooks.before_tool_call(deepcopy(call), context)
                    if not isinstance(decision.allow, bool) or not isinstance(decision.reason, str):
                        raise ValueError("Invalid tool decision")
                    self.trace["hook_events"].append(dict(call_id=call["id"], allow=decision.allow,
                                                        reason=decision.reason))
                    if decision.allow:
                        self.trace["executed_tool_calls"] += 1
                        try:
                            content = execute(call["function"]["name"],
                                              json.loads(call["function"]["arguments"]))
                        except Exception as error:
                            content = json.dumps(dict(success=False, error=type(error).__name__))
                    else:
                        content = json.dumps(dict(success=False, denied=True, reason=decision.reason))
                    if not isinstance(content, str):
                        content = json.dumps(content, ensure_ascii=False)
                    result = dict(role="tool", content=content, tool_call_id=call["id"])
                    raw.append(deepcopy(result))
                    transformed = self.hooks.after_tool_result(deepcopy(result), context)
                    if not isinstance(transformed, dict) or transformed.get("role") != "tool" or transformed.get("tool_call_id") != call["id"]:
                        raise ValueError("Tool hook changed protocol identity")
                    visible.append(transformed)
                validate_messages(visible)
            raise RuntimeError("ToolIterationLimitExceeded")
        finally:
            self.trace["raw_messages"] = raw
            self.trace["diagnostics"] = dict(elapsed_seconds=monotonic()-started)
            self.trace["usage"] = deepcopy(self.model.usage)
