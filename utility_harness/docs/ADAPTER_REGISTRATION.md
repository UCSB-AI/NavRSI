# Adapter integration contract

Adapters remain trusted environment/scoring code; hooks remain isolated in
`HookWorker` and never receive private scorer state. See
[integration status](INTEGRATION_STATUS.md) for native adapters and live requirements.

## Registration and lifecycle

Implement a module under `utility_harness/adapters/` and register its factory with
`register_adapter(name, factory)` from `adapters.base`. Import that module from
`adapters/__init__.py` so registration occurs in every fresh Python interpreter,
including multiprocessing **spawn** workers. Registering only in a parent process
or a CLI's `__main__` is insufficient. Duplicate registration and replacing
`clawbench` are rejected. The factory accepts the benchmark config mapping.

The concrete adapter must provide:

- `fingerprint`: JSON-compatible identity covering corpus selection, pinned source
  revision, runtime/image/tool versions and scoring protocol. Include hashes for
  dependencies outside the framework's hashed adapter tree.
- `cases()`: deterministic JSON-compatible rows with unique string `id` values.
- `task_texts()`: task descriptions for proposer overlap checks; no private answers.
- `preflight()`: validate local dependencies and protocol without running tasks.
- `open(case, artifacts, resource_id)`: create a fresh episode with exclusive
  resources and write evaluator-private evidence below `artifacts`.
- `cleanup(artifacts, resource_id)`: idempotent cleanup, including after child exit
  or timeout. It may be called after `episode.close()`.
- `build()`: required only if supporting the CLI `build-env` command.

Episodes provide `initial_messages`, tool schemas in `tools`, `execute(name,args)`,
`should_stop()`, `score(trace)` and `close()`. Use the common agent loop and hook
contract; do not invoke another benchmark agent. Tool results and the original
model responses remain raw evaluator evidence. Never expose native private tests
or scorer answers in model/proposer feedback.

## Native quality

Set benchmark `scoring: native` explicitly to omit the independent utility judge.
Default `scoring: judge` retains the existing requirement. ClawBench always requires
its existing lenient utility judge and cannot opt into native mode.

`episode.score(trace)` returns a mapping with finite numeric `utility` in the
benchmark's declared native scale (no automatic normalization), plus raw verdict
and evidence references as appropriate. Keep native task failures in the denominator.
Scorer failures must raise: the evaluator records `utility: null` and
`scoring_error`, keeping incomplete scores off the frontier. Missing infrastructure
must raise `core.infrastructure.InfrastructureError`, rather than returning a task
failure. Scoring is still executed in the private evaluation child. Costs are
measured by the common loop/model, not supplied by a replacement benchmark agent.
No artificial safety objective is added. Document the benchmark-specific native
score reduction before experiments and include its revision in the fingerprint.

## Split policy

ClawBench defaults remain `website_components_60_20_20`, using each case's `sites`.
Other benchmarks may configure `split_policy: group_components_60_20_20` and
provide nonempty `split_groups` lists, such as repository or scenario-family IDs.
A case with multiple groups connects them transitively; connected groups never
cross partitions. The new policy is included in split identity. Generated splits
use the existing deterministic 60/20/20 assignment and require at least three
independent components.

For pre-registered task splits without website fields, use
`split_policy: explicit_manifest` and a required `split_manifest`. All three
partitions must be nonempty, disjoint and cover the selected corpus. Declared
per-case partitions and optional split_groups are enforced. This is an explicit
protocol choice, not automatic certification of an official split.

For official benchmark splits, supply `split_manifest` with `partitions` mapping
`search`, `validation`, `test` to case IDs. The same group-disjointness, complete
corpus coverage, nonempty split and unique-ID checks apply. Explicit official
splits are recommended whenever the benchmark defines a held-out protocol; the
framework's generated split is not a claim of official benchmark compliance.
Never derive grouping or tune selection from held-out results. `plan` uses the same
manifest logic as initialization.

Adapters needing official overlaps, separate training/test corpora, stage-aware
budgets, or another scoring reduction should report that integration requirement;
do not weaken these checks or silently reinterpret the benchmark protocol.
