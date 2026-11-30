# ClawMark adapter

Status: experimental offline integration. It is intentionally not registered for
CLI execution: the live transport, exclusive external-service provisioner,
typed media tools, parent cleanup and release fingerprints are still required.

Source: https://github.com/evolvent-ai/ClawMark at
`d1b641b3171e584e69a3763c269069f32a13b574` (inspected 2026-11-06).
This is distinct from ClawBench. The inspected corpus has 100 tasks and 290 stages.
The adapter rejects another revision, dirty checkout, duplicate IDs and selection
outside its explicit case manifest. Source, corpus and skills hashes identify the
trusted evaluation inputs. No dependencies are installed by the adapter.

`ClawMarkAdapter.evaluate(case_id, artifacts, backend_factory, agent)` is an async
whole-task entrypoint. It runs native stage functions on one persistent native
TaskContext, prepends PROMPT only at stage0, retains logical time notifications,
snapshots /workspace after each agent response, runs native checker callables,
and runs final checkers even after a stage failure. The native score is the
weighted fraction of passed *executed* checker items across all stages and final.
A checker exception is a failed item. A stage exception stops progression; missing
stages do not contribute weight, matching pinned main.py. Consequently a partial
episode can score 1.0: retain stage status alongside quality, do not repair the
native denominator. There is no LLM judge.

Use `NativeBackend` with fresh native sandbox/managers and an exclusive externally
provisioned service lease. It calls setup/create_context/download_dir/cleanup and
always attempts transport close, manager cleanup, sandbox stop and lease release.
The stock Notion manager cleans its whole evaluation hub on copy_page: a unique
Docker project alone is insufficient. Its environment-based configuration must
be supplied in isolated worker processes, never by changing host-global env during
concurrent episodes. The provisioner must reconcile resources after hard worker
failure and after native managers swallow cleanup errors. Construction must not
allocate resources before start. No default unsafe shared backend is provided.

`CommonHarnessAgent` calls the existing fixed Harness with the supplied hooks,
model and trusted backend tool schemas/executor. Each stage reuses the episode's
message history and model accounting. Create a new agent object per episode.
Stage continuation uses the hook-visible session, preserving filtered tool results
and context edits. Raw traces remain separate audit evidence and are never used to
reconstruct a later stage's model input. Infrastructure and unsupported-modality
failures propagate unscored rather than producing a partial native task score.
Stage inputs preserve typed content blocks; assets remain native bytes/paths in
the backend. Do not OCR images, transcribe audio, substitute a vision model, or
flatten typed media into JSON text. Native stage functions upload task assets and
inject later assets; the trusted transport must provide access to those files
and the upstream role/skills prompts. This module does not launch OpenClaw or
supply a replacement agent. Current common Harness cannot return multimodal tool
results: the bridge fails that stage explicitly. Typed media tool support is an
integration requirement, not an assertion of live multimodal parity.

Raw stage outcomes, checker results, native score, and common-agent traces are
saved under the provided artifacts directory. Workspace snapshots survive grading.
Use a private per-attempt directory; do not stage raw checker schemas/snapshots or
credentials to optimizer hooks. Agent execution only receives its transport,
notification and tool outputs, never TaskContext/managers or checker functions.
Setup failures propagate as unscored infrastructure failures. Cleanup failures
propagate and prohibit treating an evaluation as complete. Timeout cancellation
joins the common loop thread before backend teardown; model and tool transports
must bound in-flight calls. Hard-kill cleanup belongs to the parent/provisioner.

See root HANDOFF.md for exact pending framework wiring and reproducible tests.
