# Bounded independent work

Both harness search engines accept these optional positive integer settings:

```yaml
search:
  sample_concurrency: 1
  candidate_concurrency: 1
```

Omitting them retains serial execution. `sample_concurrency` applies only to
`independent_best_of_n`: each sample receives the same fixed baseline snapshot
and its own proposer workspace, authentication/session directories and usage
attempt files. All samples must finish before any candidate rollout begins.
`candidate_concurrency` runs full evaluations of winners from a single search
round in parallel. Proposal order determines progress updates, independent of
completion order. Adaptive rounds, pilot selection, baseline evaluation,
validation and EvoSafe slots remain sequential. The EvoSafe CLI uses the same run
lock but does not consume these concurrency settings.

A candidate worker writes only its candidate's evaluator artifacts. The coordinator
alone commits progress, round completion, frontier and aggregate proposer usage.
Failure drains already-submitted worker work before releasing the lock. Resume
reuses accepted independent samples and the evaluator's existing per-case cache;
failed/incomplete cases continue to follow the existing retry/cache policy. This
is not exactly-once remote billing: process death after an API call but before its
artifact is durable can require a repeated call. No paid retries were tested.

The search API, freeze API, frozen test API, mutating CLI evaluate/rescore/summary
commands and EvoSafe search/freeze CLI take a nonblocking advisory POSIX lock.
The persistent `.coordinator.lock` inode must never be deleted to unlock a run;
process exit releases ownership automatically. Frozen testing locks its separate
`results` tree. Low-level `initialize`, `evaluate`, `rescore`, and custom service
API callers must hold `scheduling.run_lock(run)` for their entire transaction;
these functions also serve internal candidate workers and cannot take the run
lock themselves. Read-only reporting is not a transactional snapshot while a
coordinator writes.

Use a local filesystem with working `flock`; this is not a distributed lease or
multi-host resource scheduler. The product of candidate concurrency and existing
`evaluation.concurrency` bounds potential episode fanout per run. Provision global
model/container limits separately before increasing either setting. Custom
proposer/evaluator callbacks must be safe for concurrent calls on disjoint artifact
directories. Threads only dispatch work: hook and episode process isolation remains
unchanged.

Configuration equality and evaluation fingerprints are still checked. New limits
must be chosen before creating a run, not changed to resume it. These code changes
produce a new evaluation release identity through the existing code hashes; old
runs and baseline bundles are not silently migrated. The default ClawBench split
fingerprint formula and scoring semantics are unchanged, but this release's code
fingerprint changes. Freeze a release before formal experiments.
