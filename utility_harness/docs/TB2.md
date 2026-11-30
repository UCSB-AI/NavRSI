# Terminal-Bench 2 adapter

`adapters.tb2.TB2Adapter` supplies native Harbor Docker environments, one shell
function, and native verifier rewards. The existing `core.harness.Harness` owns
all model calls, rounds and five hook insertion points. No Harbor Trial, Job,
Terminus, oracle or other agent is instantiated. The reference example's custom
agents are intentionally not used: each contains its own agent loop.

The provider is registered in the common CLI. Provisioning, pinned corpus/image
manifests and real environment acceptance scripts live in
[`experiments/tb2`](../../experiments/tb2/README.md). Model acceptance and release
readiness are reported separately in the unique parallel-workstream handoff. No
leaderboard equivalence is claimed.

## Dependencies and source audit

Production binding requires `harbor==0.3.0` and Python 3.12+. The worktree-local
provisioner fixes Python 3.12.16 and records all resolved packages; it does not change
shared Conda. Run `experiments/tb2/bootstrap.sh` inside a Slurm allocation and use
`experiments/tb2/.venv/bin/python`. The manifest was generated from public metadata
before target-model outcomes: 50 search, 17 validation, 17 held-out text tasks.
This is a custom family/category-grouped split, not a full official-test claim.

All 84 eligible task images have immutable linux/amd64 references in
`experiments/tb2/image_manifest.json`. Supply `pinned_images` mapping the selected
task IDs to those `repository@sha256:digest` strings and set
`require_image_pins: true` for release. The adapter fingerprints selected task source
files, effective image pins, actual Python/architecture, installed package versions
and installed Harbor Python source hashes. The nonsecret acquisition record is
`experiments/tb2/runtime_identity.json`. Native checker downloads remain exactly as declared in the pinned
official task and their raw logs stay private.

Official source inspected: the [Harbor 0.3.0 release](https://pypi.org/project/harbor/0.3.0/)
sdist, SHA256 `19532c651cabc82787f1ce8683e5296401117091dfb668128b947a01b607df00`.
Relevant files in `src/harbor`: `models/task/task.py`, `models/task/config.py`,
`models/trial/paths.py`, `environments/base.py`, `environments/factory.py`,
`environments/docker/docker.py`, `verifier/verifier.py`, `trial/trial.py`.
The official [Harbor source repository](https://github.com/harbor-framework/harbor)
is authoritative; current main has different interfaces, so upgrading requires
reauditing these bindings. `Task` strips instruction canaries; the verifier uploads
`tests/` only after the agent phase, executes native `test.sh`, and parses native
reward files. The adapter delegates these operations rather than rewriting tests.

## Direct use

```python
from utility_harness.adapters.tb2 import TB2Adapter
from utility_harness.core.harness import Harness
from utility_harness.core.worker import HookWorker

adapter = TB2Adapter({
    'tasks_root': '/absolute/path/to/pinned-tb2-tasks',
    'case_ids': ['task-selected-by-precommitted-split'],
})
adapter.preflight()  # Docker info and Compose availability
case = adapter.cases()[0]
episode = adapter.open(case, '/private/unique-attempt', 'unique-compose-project')
try:
    with HookWorker('/path/to/hooks.py') as hooks:
        trace = Harness(model, hooks, max_rounds=100).run(
            episode.initial_messages, episode.tools,
            episode.execute, episode.should_stop)
    result = episode.score(trace)
finally:
    episode.close()
```

`model` is the common framework model client; it is never passed to Harbor.
Only the isolated HookWorker should host untrusted hooks. Do not expose the adapter,
backend, host artifact paths or task objects in hook context. Only the selected case
instruction is sent to the agent. `case_ids` is required and never inferred from
siblings. Selection across search/validation/test remains the caller's responsibility;
`task_texts()` contains the selected instructions, so do not stage its entire output
to a proposer. Final grading evidence remains private.

`terminal_exec(command, timeout_seconds=60)` runs `bash -c` through native environment
`exec`, under the native agent user. Commands do not share a shell session; use `cd`
in each command or absolute paths. Files/container state persist throughout an episode.
There is no PTY, keystroke/poll tool, automatic agent installer or implicit command.
This deliberately differs from Terminus's interactive-terminal interface and must be
recorded in experiment protocols. Full stdout/stderr and exit codes are observations;
observation hooks can transform model-visible text while the loop retains raw evidence.
Requested/denied calls and auxiliary model usage keep existing common-loop accounting.

Native agent, build, verifier and teardown timeouts must be finite and positive.
`rollout_timeout_seconds(case, model_config)` supplies the parent watchdog budget:
build + agent + verifier + teardown + one in-flight model request/retry allowance
and 180 seconds of scheduling/IPC grace. The agent budget starts after environment startup;
each command is bounded by its requested timeout and remaining task time. Native build
and verifier timeouts are honored separately. The common loop checks the deadline
between operations; an in-flight model request still requires the host watchdog.

`score(trace)` ends command access and invokes the native verifier once. Quality is
the exact finite numeric `reward`, without clamping, Boolean conversion, averaging,
or a substitute judge. Additional native reward keys are retained. Missing, malformed,
nonfinite rewards and verifier exceptions yield `utility=None, scoring_error=True`.
A normal native zero remains zero. `grade_after_agent_error=True` requests native
verification of the resulting environment even after an agent/protocol exception;
the shared evaluator must preserve that exception and measured cost separately.
Only scalar utility is returned as search feedback; additional native reward keys
remain in evaluator-private artifacts and must not enter proposer rollouts.
Private artifacts include native logs under
`harbor/verifier/`, `tb2-native-result.json`, invalid-result repr evidence if needed,
`tb2-scoring-error.json`, and `tb2-resource.json`. Native Docker mounts determine which
logs are container-visible; this preserves Harbor's protocol and is not an extra
container security boundary. Tests/solutions are never copied by the adapter into the
agent phase. Native images/task environments must independently satisfy benchmark rules.

`close()` deletes the native environment; a failure leaves the resource manifest open
for parent cleanup. `cleanup(artifacts, resource_id)` reconstructs the same Compose
project identity and stops it without running tests or starting an environment.
Both close and parent fallback stop calls are bounded by `teardown_timeout_seconds`
(default 60). Harbor 0.3.0 suppresses some stop errors, so the production backend also
queries Docker (bounded to 30 seconds) and requires all project containers, networks and volumes absent
before marking state closed. Timeout or a failed confirmation leaves the manifest
open for resource reconciliation.
Use a unique artifact directory and resource ID for every attempt, on one filesystem.
Keep that corpus and Docker context available until cleanup completes.
