# Overnight integration status

The four workstreams are integrated. Their original handoffs are preserved under
`docs/handoffs/` at the repository root. This release changes evaluation hashes:
create new runs and baseline bundles; do not resume older runs under this code.

| Component | Integrated behavior | Remaining acceptance work |
|---|---|---|
| Parallel search | Sample/candidate concurrency, coordinator locks, ordered aggregation/resume | Real throughput and global resource scheduler |
| TB2 | Factory, relative tasks_root, explicit manifests, native verification after agent errors, phase watchdog and cleanup | Python 3.12/Harbor 0.3.0 environment, pinned corpus/images/dependencies, real container smoke |
| SWE-bench | Trusted factory, public/private export consistency, isolated repo tools, native scorer, phase budgets | Single-partition provider: independent training source and full split protocol, audited images, native CLI smoke |
| ClawMark | Pinned task loading, staged driver, common-loop bridge, preserved filtered history | Live transport, exclusive backends, media tools, parent cleanup and whole-task evaluator wiring |

SWE-bench's factory permits direct adapter evaluation. It does not turn a single
partition into three optimization partitions: shared plan/search rejects an
incompatible manifest. Do not relabel official Verified test data as training.
ClawMark's CLI factory rejects execution with a readiness message, rather than
pretending to implement the single-stage Episode interface.

## Parallel settings

```yaml
search:
  sample_concurrency: 4       # independent_best_of_n generation only
  candidate_concurrency: 2    # same-round full candidate evaluations
evaluation:
  concurrency: 8             # episodes within each candidate
```

Defaults remain 1. Candidate concurrency multiplies episode demand. Screen
pilots, baselines, validation and adaptive rounds remain sequential. Utility
ClawBench requires candidate_concurrency: 1 until its mail circuit is coordinated
across candidate evaluators. Episode and independent-sample concurrency remain.

Parallel utility candidates own failure markers under
`private/infrastructure_failures/<candidate>/<benchmark>/<split>.json`; a
successful peer cannot erase them. Serial evaluation keeps the existing
`private/infrastructure_failure.json`. A successful retry clears its own marker.

## Native configuration and splits

TB2 requires scoring: native, tasks_root, explicit case_ids, split_policy:
explicit_manifest and a split_manifest with this structure:

```json
{"partitions": {"search": ["task-a"], "validation": ["task-b"], "test": ["task-c"]}}
```

IDs must cover the selected corpus exactly, be disjoint and nonempty, and agree
with any per-case partition. Declared split_groups cannot cross partitions.
This policy does not invent websites or random official splits. Pre-register
task selection; stages of one task are never split.

Run `python -m utility_harness plan --config <yaml>` to check factory/partitions
without model credentials. Native dependencies must be installed separately.
See TB2.md, SWEBENCH.md and CLAWMARK.md for runtime setup and limitations.

Native episodes may opt into grading the environment/patch after an agent error.
The original error and costs remain recorded. Grader failures and killed native
workers stay unscored; native zero rewards remain task failures. Additional
checker diagnostics stay evaluator-private.

## Validation boundary

Offline tests exercise fake runtimes, actual hook subprocesses, configuration,
split/factory wiring, concurrent failure ownership and filtered stage history.
They do not establish performance or real container compatibility. Full utility
discovery also needs the pinned ClawBench V2 corpus for its corpus test, plus
optional Docker and ClawMark source integration prerequisites.

Integration validation:

- Safety discovery: 87 tests, OK, 4 skipped.
- Utility discovery: 125 tests, 122 passed, 2 skipped, 1 error. The error is
  `test_v2_corpus_and_grouped_partitions`, because the ClawBench V2 corpus is
  absent. The test was retained; no skip or assertion change hides this blocker.
- Pinned ClawMark source parity: 1 additional opt-in test passed using
  `/tmp/clawmark-upstream` at the required revision.
- Both CLIs' help commands and `git diff --check` passed.

No paid search or real benchmark/container evaluation was launched during integration.
