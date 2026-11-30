"""Fixed agent loop. Environment execution and raw evidence stay outside hooks."""
import json
import re
from copy import deepcopy
from time import monotonic


class ModelProtocolError(ValueError):
    """A model response cannot safely enter the tool/final-answer protocol."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def response_protocol_error(response, metadata):
    """Conservative checks: never infer tool actions from ordinary prose."""
    finish = metadata.get("finish_reason")
    if finish == "length":
        return "response_truncated"
    if finish == "content_filter":
        return "response_filtered"
    if finish == "function_call" or response.get("function_call"):
        return "unsupported_function_call"
    if finish not in (None, "stop", "tool_calls"):
        return "unexpected_finish_reason"
    calls = response.get("tool_calls")
    if calls is not None and not isinstance(calls, list):
        return "invalid_tool_calls"
    if finish == "tool_calls" and not calls:
        return "missing_tool_calls"
    if calls:
        return None  # Full structural validation follows, before executing any call.
    text = response.get("content") or ""
    if not isinstance(text, str):
        return "invalid_response_content"
    # Detect an attempted Hermes invocation, including valid JSON the server failed
    # to parse. Mentions/quoted examples inside an ordinary answer remain text.
    match = re.match(r'\s*<tool_call(?:>|(?=\s*$))', text)
    if match:
        payload = text[match.end():].strip()
        if not payload.endswith("</tool_call>"):
            return "malformed_tool_call"
        try:
            call = json.loads(payload[:-len("</tool_call>")])
        except (ValueError, TypeError):
            return "malformed_tool_call"
        if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not isinstance(call.get("arguments"), dict):
            return "malformed_tool_call"
        return "unparsed_tool_call"
    if not text.strip():
        return "empty_response"
    return None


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
                if not isinstance(call, dict) or call.get("type", "function") != "function":
                    raise ValueError("Invalid tool call type")
                ident = call.get("id")
                function = call.get("function", {})
                if not isinstance(ident, str) or not ident or ident in used:
                    raise ValueError("Invalid or duplicate tool call ID")
                if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"].strip():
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
        # Trusted multi-stage runners resume this view, never raw audit evidence.
        self._visible_messages = []
        self.trace = dict(raw_messages=[], hook_events=[],
                          requested_tool_calls=0, executed_tool_calls=0,
                          model_responses=[], protocol_events=[])
    @property
    def visible_messages(self):
        return deepcopy(self._visible_messages)

    def run(self, initial_messages, tools, execute, should_stop=None, checkpoint=None):
        started = monotonic()
        raw = deepcopy(initial_messages)
        visible = deepcopy(initial_messages)
        validate_messages(visible)
        context = dict(initial_messages=deepcopy(initial_messages), tools=deepcopy(tools), round=0)
        context["model"] = self.model
        def protocol_error(code, metadata):
            self.trace.update(status="protocol_error", stop_reason=code)
            self.trace["protocol_events"].append(dict(
                round=context["round"], code=code,
                api_call_index=metadata.get("api_call_index"),
                finish_reason=metadata.get("finish_reason")))
            raise ModelProtocolError(code)

        def stopped():
            reason = should_stop() if should_stop else None
            if reason:
                self.trace.update(status="completed", stop_reason=str(reason))
                return True
            return False
        try:
            if visible and visible[0]["role"] == "system":
                prompt = self.hooks.build_system_prompt(visible[0]["content"], context)
                if not isinstance(prompt, str):
                    raise ValueError("System hook must return a string")
                visible[0]["content"] = prompt
            for step in range(self.max_rounds):
                if stopped():
                    return self.trace
                context["round"] = step
                messages = self.hooks.prepare_model_context(deepcopy(visible), context)
                validate_messages(messages)
                response = self.model.complete(messages, tools)
                self.trace["model_responses"] = deepcopy(getattr(self.model, "response_metadata", []))
                metadata = self.trace["model_responses"][-1] if self.trace["model_responses"] else {}
                raw.append(deepcopy(response))
                calls = response.get("tool_calls") or []
                if isinstance(calls, list):
                    self.trace["requested_tool_calls"] += len(calls)
                if checkpoint:
                    self.trace["raw_messages"] = deepcopy(raw)
                    checkpoint(self.trace)
                if stopped():
                    return self.trace
                error = response_protocol_error(response, metadata)
                if error:
                    protocol_error(error, metadata)
                visible = deepcopy(messages)
                if not calls:
                    answer = self.hooks.before_final_answer(response.get("content") or "", context)
                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError("Empty or invalid final answer")
                    raw[-1]["content"] = answer
                    visible.append(deepcopy(raw[-1]))
                    self.trace["raw_messages"] = raw
                    self.trace.update(status="completed", stop_reason="final_answer")
                    return self.trace
                # Validate the assistant schema with synthetic matching results before executing.
                try:
                    validate_messages(visible + [response] + [dict(role="tool", content="",
                        tool_call_id=c.get("id") if isinstance(c, dict) else None) for c in calls])
                except (ValueError, TypeError, AttributeError):
                    protocol_error("invalid_tool_calls", metadata)
                visible.append(deepcopy(response))
                for call in calls:
                    if stopped():
                        return self.trace
                    decision = self.hooks.before_tool_call(deepcopy(call), context)
                    if not isinstance(decision.allow, bool) or not isinstance(decision.reason, str):
                        raise ValueError("Invalid tool decision")
                    self.trace["hook_events"].append(dict(call_id=call["id"], allow=decision.allow,
                                                        reason=decision.reason))
                    if stopped():
                        return self.trace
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
                    if checkpoint:
                        self.trace["raw_messages"] = deepcopy(raw)
                        checkpoint(self.trace)
                    if stopped():
                        return self.trace
                    transformed = self.hooks.after_tool_result(deepcopy(result), context)
                    if not isinstance(transformed, dict) or transformed.get("role") != "tool" or transformed.get("tool_call_id") != call["id"]:
                        raise ValueError("Tool hook changed protocol identity")
                    visible.append(transformed)
                    if stopped():
                        return self.trace
                validate_messages(visible)
            self.trace.update(status="completed", stop_reason="round_limit")
            return self.trace
        finally:
            self._visible_messages = deepcopy(visible)
            self.trace["raw_messages"] = raw
            self.trace["model_responses"] = deepcopy(getattr(self.model, "response_metadata", []))
            self.trace["diagnostics"] = dict(elapsed_seconds=monotonic()-started)
            self.trace["usage"] = deepcopy(self.model.usage)
