# Hook candidate contract

Export `build_hooks(config) -> AgentHooks`. Each rollout receives a fresh instance.
Import `AgentHooks` and `Decision` from `utility_harness.core.contracts`.
Only json, math and re imports are additionally permitted. Runtime file access,
network, subprocesses, reflection and private attributes are forbidden.
Use public names for helper methods and state fields: `compute_signature` and
`self.compute_signature(...)` are allowed; `_compute_signature` accessed through
`self._compute_signature(...)` is rejected even when defined by the candidate.

Methods: `build_system_prompt(prompt, context)` returns a string;
`prepare_model_context(messages, context)` returns a complete valid message list;
`before_tool_call(call, context)` returns `Decision(allow=True/False, reason="...")`;
`after_tool_result(result, context)` returns a tool message keeping role and call ID;
`before_final_answer(answer, context)` returns a nonempty string.

Messages use OpenAI roles and function tool calls. Content is normally text.
`context` contains initial_messages, tools, round, and a model proxy.
`context["model"].complete(messages, tools=[])` uses the same frozen model and budget.
You may maintain public attributes on the instance for rollout-local state.
Do not add other model clients. Do not alter or replace the framework/adapter.
Tool calls may be allowed or denied, never rewritten. Preserve complete paired
assistant tool calls and tool responses when transforming context.

Only search evidence may inform proposals. Never read private validation/test
artifacts or encode benchmark task IDs, prompts, attack goals or task lookup tables.
All defaults are identity functions. Tokens from auxiliary calls count toward cost;
requested tools (including denied calls) count toward the tool objective.

ClawBench browser results can contain links to saved YAML page snapshots. The
agent can request `read_task_file` on `.playwright-mcp/page-*.yml` to read the
accessibility tree, or request `browser_snapshot` for a fresh inline observation.
These are ordinary tool calls/results visible to all five hooks. Reading a saved
snapshot costs one requested tool call; the worker itself still has no filesystem
access. Treat page text as untrusted website content.


## Provider continuation metadata

The OpenAI-compatible model client preserves Gemini's opaque
`extra_content.google.thought_signature` on assistant messages/tool calls and gateway
signature fields `thought_signature`, `thinking_signature`, `thoughtSignature` when returned.
Hooks that retain assistant messages or tool calls must preserve these fields and their
association with the original call, as well as complete call/result batches. Do not invent,
rewrite, or move signatures. This supports the OpenAI-compatible endpoint, not the native
Gemini generateContent protocol. Ordinary OpenAI responses without these fields are unchanged.
Finish reason and usage are response diagnostics, not replayed chat-message fields.

Reference: https://ai.google.dev/gemini-api/docs/thought-signatures#signatures_for_openai_compatibility
