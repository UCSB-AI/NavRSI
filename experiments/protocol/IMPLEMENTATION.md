# Coordinator controls

Protocol v1 decisions remain unchanged. `.venv311` is a worktree-local Python 3.11
venv made from the existing interpreter; do not install into the shared environment.
All load/testing occurs in the existing compute allocation.

`python scripts/protocol_control.py --help` exposes offline matrix, ledger,
calibrate, prefix, test-report and report operations and a gated Slurm DAG submitter.
Matrix emits 180 required cells in seed42/43/44 order (144 main + 36 ablations).
EvoSafe retains its native configuration/dispatch and must not pass through generic
search. Base Harness uses vanilla with zero optimization rounds and exactly four
initial hooks: its search frontier is validated, frozen and tested by the same commands.

Every actual rollout and CLI attempt produces a private immutable accounting event.
Cache reuse returns before charging. Independent sessions' nested ledgers are included.
Failed calls with no usage are retained as unknown, never counted as zero complete cost.
Raw usage is retained. Canonical count is input + output; cache/reasoning subsets and
per-model duplicates do not add cost. Native target total_tokens already includes
input/output; native judge totals are recorded independently. Baselines, validation,
test and transfer are separate excluded phases. Legacy headline proposer_usage is
not additional cost. Formal execution must not use an older uninstrumented provider.

`calibrate` consumes actual events from all five complete Screen reference rounds,
search-only, identified by benchmark/model. No calibration numbers are invented.
It freezes B, evidence digest and maximum observed atomic-round estimate. Runtime
`search.optimization_budget` requires cap_tokens, atomic_stage_estimate_tokens and
calibration_id. Admission occurs before a complete round; in-flight costs are retained
and checkpoints show overshoot. Estimates are not hard ceilings. Missing usage blocks
the next round. `prefix` selects only complete checkpoints <= common B and reports
observed overshoot. Pilot losers, rejected proposals and role calls remain in cost.

`test-report` reads the frozen manifest, verifies its hash and normalization hash,
checks selection against validation frontier, then requires every expected candidate's
full heldout denominator, native scoring and complete cost telemetry. Only then emits
main-table test HV. 3D utility uses utility_harness normalization; 4D uses safety_harness.
`report` aggregates per-run HV with completed R and sample std; duplicate runs/seeds
and repeated shared Base results are rejected. No cross-seed frontier pooling.

DAG JSON: {capacity: {pool: measured_integer}, jobs: [{id, status, depends,
resources: {pool: integer}, seed, priority, formal, gates, script}]}.
Statuses: pending/submitting/submitted/running/complete/failed/blocked. Only dependencies
with complete status release successors. Active jobs reserve resource pools (including
API pools). Formal gates require live_acceptance, frozen_budget, split_isolation,
immutable_release, measured_capacity, usage_complete. They must reflect actual evidence.
The submitter journals submitting before sbatch; uncertain submissions remain submitting
for manual reconciliation, preventing accidental retries. Registry is supplied separately
as coordination/submitted_jobs.json; launcher batch.json is never written.

Recovery: `squeue -j <ids>`; `sacct -j <ids> --format=JobID,State,ExitCode,Elapsed`;
`python scripts/protocol_control.py ready --state <state.json>` is read-only.
Reconcile submitting against sacct/squeue and Slurm stdout before editing controller
state. Never blindly rerun a submission or cancel unrelated work. Formal scripts must
point at a separate frozen release and measured resource requests. No formal launch
is allowed while any live acceptance, budget usage or manifest gate is unresolved.

`refresh --state <state.json>` reconciles registered Slurm IDs using read-only
sacct. A submitting state reserves capacity even if sbatch's response was lost.
Recover the exact Slurm ID before retrying; missing accounting entries remain unresolved.
Shared accounting code hashes are included in utility runtime/evaluation fingerprints.
Failed intermediate API retries keep usage_missing=true even if a later call succeeds;
known input/output spend remains available as a lower bound. Retry delays honor
Retry-After and the protocol's 2/8 second default backoff. Formal freeze refuses unknown
optimization usage, and baseline normalization requires complete scores and telemetry
when a frozen optimization budget is configured.

Provider semantics: Claude's native `input_tokens` excludes cache creation/read;
`usage_schema: anthropic_disjoint_cache` folds those disjoint buckets into canonical
input exactly once. Generic usage treats cache/reasoning as subsets. Top-level and
per-model totals remain alternatives. See Anthropic's primary usage definition:
https://platform.claude.com/docs/en/build-with-claude/prompt-caching . This was
resolved against live CLI telemetry before any formal budget calibration.
