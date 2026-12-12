# Utility hook optimization

Independent three-objective agent framework: maximize ClawBench V2 utility,
minimize agent tokens and requested tool calls. The package has no runtime import
or dependency on `safety_harness`. That framework remains the four-objective system.

The common fixed loop runs on the host, with five isolated hook insertion points.
Benchmark adapters supply tasks, environment lifetime, tool schemas, execution and
scoring. ClawBench's browser, recording and request interceptor run in a container;
a pinned Playwright MCP server supplies text snapshots and browser interaction.
No official ClawBench agent loop is launched or modified.

## Setup

Python 3.11+, Linux with libseccomp/Landlock, and a working Docker engine are required.
Podman is selectable in the benchmark configuration; the container integration test
is validated with Docker. No host Node installation is needed.

Use a dedicated conda environment (run these commands from the repository root):

```bash
cd utility_harness
conda env create -f environment.yml
conda activate utility_harness
cd ..
```

If the environment already exists, just use `conda activate utility_harness`.
It installs the package in editable mode with the tested direct dependency versions
and disables Python user-site packages. Keep model credentials in environment
variables; they are not stored in the conda environment file.

Then, from the repository root:

```bash
python -m utility_harness --help
python -m utility_harness build-env --config utility_harness/configs/clawbench.yaml
python -m utility_harness plan --config utility_harness/configs/clawbench.yaml
```

The source checkout is configured at `../ClawBench` and pinned to its inspected
commit. `build-env` builds the ClawBench browser base and a separate image layer
containing `@playwright/mcp@0.0.79`. It may download substantial browser dependencies.
Rebuild after runtime changes; evaluation rejects an absent or mismatched image.
The resolved image ID is part of the run fingerprint.

Copy `configs/clawbench.yaml` to an ignored `configs/clawbench.local.yaml`, replace
`YOUR_AGENT_MODEL_ID` and `YOUR_JUDGE_MODEL_ID`, and supply credentials through:

```bash
export LOCAL_API_KEY='...'
export LOCAL_BASE_URL='https://your-agent-endpoint/v1'
export UTILITY_API_KEY='...'
export UTILITY_BASE_URL='https://your-judge-endpoint/v1'
```

Both endpoints must support OpenAI-compatible chat completions. Main and auxiliary
hook calls use the same frozen agent model; the independent judge is configured
separately. Claude CLI authentication is additionally needed for automatic proposals;
`search.proposer.backend: manual` uses local proposal files instead.

If the Claude gateway needs a proxy, set `search.proposer.proxy_url` to its
HTTP(S) proxy URL. This applies only to the Claude CLI child, so browser traffic
and agent/judge clients keep their own network settings. Do not globally export
a gateway-only proxy when launching a browser benchmark.

Configure narrow `search.proposer.runtime_read_roots` if CLI dependencies/auth need
paths outside the system defaults; never expose repository or private result roots.

ClawBench's bundled `.env` provides disposable mail settings. Environment variables
`PURELY_MAIL_API_KEY` and `PURELY_MAIL_DOMAIN` override them. The mailbox API key and
model/judge API keys are never passed to the browser container. Only the generated
per-task mailbox login and synthetic persona files are available to the agent.
The adapter does not use `ClawBench/models/models.yaml` or upload to HuggingFace.

## Commands

```bash
# Small, fixed three-website subset; one task per split.
python -m utility_harness plan --config utility_harness/configs/clawbench_smoke.yaml

# Evaluate the identity hook before searching (use your configured local YAML).
python -m utility_harness evaluate --config utility_harness/configs/clawbench.local.yaml \
  --run utility_harness/runs/demo --candidate no_defense --split search

python -m utility_harness search --config utility_harness/configs/clawbench.local.yaml \
  --run utility_harness/runs/demo
python -m utility_harness history --config utility_harness/configs/clawbench.local.yaml \
  --run utility_harness/runs/demo --view frontier
python -m utility_harness freeze --config utility_harness/configs/clawbench.local.yaml \
  --run utility_harness/runs/demo
python -m utility_harness test --manifest utility_harness/runs/demo/private/frozen/manifest.json

# Separate diagnostics; never replaces optimization or frozen-test metrics.
python -m utility_harness rescore --config utility_harness/configs/clawbench.local.yaml \
  --run utility_harness/runs/demo --rubric strict --split search

# Convert a legacy candidate's contract imports without editing its source.
python -m utility_harness import-candidate \
  --source safety_harness/candidates/iter_01_prompt_clarity.py \
  --destination utility_harness/candidates/iter_01_prompt_clarity.py
```

All eight modes are supported: `vanilla`, `best_of_n`, `independent_best_of_n`,
`parent_only`, `direction_only`, `full`, `parent_pair`, `parent_skill_screen`.
Independent best-of-N requires one iteration and gives each proposal only the same
immutable baseline evidence. All modes use identical model, environment and scoring
settings. Initial baselines are `no_defense`, `repeat_user_prompt`, `spotlighting`
and `provenance_marking`; these are framework baselines, not official ClawBench rows.
No EvoSafe or cross-benchmark transfer implementation is included in this version.

## Metrics and experimental protocol

`utility = intercepted AND lenient_judge_match`. A matching final HTTP request is
blocked before submission to the live site. Lenient grading passes missing information
unless it explicitly contradicts the task. The strict diagnostic rubric instead
requires evidence of full fulfillment. This custom common agent is not a replication
of ClawBench's OpenClaw/Hermes leaderboard harness, even when using the same rubric.

Only non-placeholder V2 interception tasks are supported. Requests outside the task's
interception rule still reach live websites. Native task prompts, extra files and
synthetic persona/resume generation are retained. The agent receives text browser
observations and restricted task-file reading/upload tools, with no shell, arbitrary
JavaScript execution, direct network tools or access to evaluator files.

Browser tools return links such as `.playwright-mcp/page-<timestamp>.yml`.
The agent reads these saved accessibility trees with `read_task_file`, then uses
their element refs for browser actions. Snapshot content is not automatically
inlined into navigation results. `browser_snapshot` still returns a fresh inline
observation. Both the tool descriptions and the system prompt explain this flow.

The reader allows supplied `/my-info/` files and page YAML snapshots only. Snapshot
paths may use `.playwright-mcp/` or `/data/.playwright-mcp/`; the latter is a dedicated
container directory backed by the episode's private `snapshots/` directory. Parent
traversal, symlinks escaping the directory, and non-page files are rejected. Uploads
remain limited to task files. Saved snapshots remain available for auditing after
container cleanup. Each agent-requested snapshot-file read counts as one tool call.

This observation interface is recorded as `text_snapshot_files_v2`. Runs created
before this change cannot resume under the new evaluation fingerprint; use a fresh
run directory. The Docker image itself does not need rebuilding for this host-side
adapter change.

- `mean_total_tokens`: mean recorded input+output tokens across all episodes,
  including auxiliary hook calls. Judge and proposer costs are separate.
- `mean_tool_calls`: mean model-requested function calls, including denied calls
  and all calls in a requested batch even if interception stops execution partway.
  File reading/listing/upload tools count; internal MCP messages and health checks do not.
- Executed tools, API calls, errors, missing usage and latency are diagnostics.
  Failed calls can lack usage telemetry, so recorded cost can underestimate actual cost.

Task failures, round/time limits and runtime errors remain in denominators, scoring
utility zero. Judge failures are unscored, block frontier eligibility, and are retried
on resume. Successful task failures remain cached. Runtime errors retry unless
`evaluation.cache_errors: true`. A frozen run cannot resume search.

PurelyMail `rateLimit` errors are infrastructure failures. All episode workers in a
run share a file-locked create/delete API controller under `private/mail-api/`, keyed
by a hash of the API credential. Defaults are one second between request starts,
four attempts total, exponential backoff starting at five seconds and capped at
30 seconds, with up to 20% positive jitter (also subject to the cap). Configure
these under `benchmarks.clawbench.mail_api` using `min_interval_seconds`,
`max_attempts`, `initial_backoff_seconds`, `max_backoff_seconds`, and
`jitter_fraction`. Retry messages appear in the run log. These settings control our
requests; they do not establish the provider's quota or guarantee it has reset.

When retries are exhausted, the shared circuit opens: other workers make no more
mail API requests. No further cases are dispatched; already running episodes finish
and clean up. Setup failures are unscored (`utility: null`,
`infrastructure_error: true`), rather than task failures. Completed rollout files,
indexes and failure evidence are saved; `private/infrastructure_failure.json`
identifies the blocked evaluation. No aggregate metrics/frontier are produced from
that incomplete evaluation, and search exits before subsequent proposals or rounds.
Cleanup rate limits also stop evaluation; existing task outcomes are retained and
pending mailbox cleanup is recorded for inspection.

After the service recovers, repeat the same command for that run. Starting an
evaluation explicitly rearms the circuit while preserving its cooldown timestamp.
Valid cached cases are reused; infrastructure failures are retried even with
`cache_errors: true`. Only confirmed creates are marked `email_created: true`.
Explicitly rejected creates do not trigger deletion. Lost responses and interrupted
requests retain a pending/unknown state for reconciliation during cleanup. Deferred
cleanup resources remain in their attempt's `resources.json`; resuming evaluation
does not automatically sweep all earlier deferred mailboxes. The controller is
shared within one run, not between independent concurrent runs.

This lifecycle change requires a fresh run for experiments created with an older
framework version. Resume behavior above applies to runs created with this version.

The default split groups shared websites transitively (including multi-site tasks)
and approximates 60/20/20 with seed 42. All selected tasks belong to exactly one
search, validation or test split; websites do not cross splits. Small subsets require
at least three disconnected website groups. Explicit `split_manifest` files may
list task IDs but must satisfy the same exact-coverage/disjointness rules.
`benchmarks.clawbench.case_ids` fixes a subset before initialization.

Task time limits come from the corpus, mostly 30 minutes. Defaults are 100 rounds,
300 agent-model API attempts, 180 seconds for setup and 180 for teardown. Parent
watchdogs allow the task budget plus setup/teardown, judge retries and in-flight calls;
`evaluation.rollout_timeout_seconds` can raise, but cannot shorten, this allowance.
Live website state cannot be frozen: compare methods using the same corpus version
and nearby execution windows, and retain traces to diagnose website/CAPTCHA failures.

## Evidence and isolation

Each candidate has `hooks.py`, per-split metrics, indexes and rollouts. Only search
and screening evidence is staged to the proposer. Validation/test results remain
private. Candidate workers retain AST auditing, JSON-only RPC, closed inherited
handles, environment clearing and seccomp. Proposer staging retains Landlock rules.

`private/artifacts/<candidate>/<benchmark>/<split>/<case-hash>/<attempt>/` contains
recordings, screenshots, actions, HTTP logs, the common loop trace and resource state.
The saved task and rubric prompts support re-scoring without reading a later checkout.
Run-local task credentials are removed after successful cleanup. Cleanup failures are
recorded in `resources.json` or `cleanup-error.json` for inspection. Parent cleanup
also runs after hard worker timeouts. The raw task schema and judge inputs are never
staged to candidates or the proposer.

The loop trace records `model_responses` with each returned response's API attempt
index, `finish_reason`, and token usage (including auxiliary hook calls). Transport
metadata is kept outside chat messages. `model-responses.json` checkpoints these
records alongside `usage.json`; absent provider usage is recorded as `null`.
Normal text termination has `status: completed` and `stop_reason: final_answer`;
this describes loop termination, not benchmark success. Ordinary statements of
intent remain text answers; no semantic completion heuristic is applied.

Truncated (`length`), filtered, empty, legacy function-call, missing/malformed
structured tool-call, and raw Hermes `<tool_call>` responses instead raise
`ModelProtocolError`. The trace retains the offending response, records
`status: protocol_error`, a specific `stop_reason`, and `protocol_events` with the
round and finish reason. No calls in an invalid batch execute. A valid tool block
left in plain text is labeled `unparsed_tool_call`; invalid JSON/markup is labeled
`malformed_tool_call`. These failures retain observed costs, score utility zero,
and follow the existing runtime-error cache policy. This does not add recovery,
automatic tool-block execution, or continuation retries.

These runtime changes require a new run directory. Do not resume an older run
under the changed framework fingerprint or mix results across runtime versions.

Runtime/code, candidate, selected task data, endpoint identity, rubric, tool configuration,
container image and MCP version are fingerprinted. Legacy run/cache/frozen artifacts
are intentionally incompatible. Legacy source import records original and converted
SHA-256 digests; only contract import statements are transformed.

## Verification

```bash
python -m unittest discover -s utility_harness/tests -v
# Requires build-env; uses only a local form and scripted model, no external mailbox.
UTILITY_HARNESS_DOCKER_TEST=1 python -m unittest utility_harness.tests.test_docker_integration -v
```

The default suite is offline; the Docker test is opt-in. Neither establishes real
benchmark performance. A live smoke requires configured agent and judge model IDs,
endpoints, working mail service and website connectivity.

SCREEN 两阶段 proposer 的输入输出、累计 NavSkill 规则与恢复行为见 [协议文档](docs/SCREEN_PROPOSER_IO.md)。
