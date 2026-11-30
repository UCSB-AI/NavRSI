# Native utility EvoSafe

Use the shared EvoSafe controller with TB2 or SWE-bench's existing native evaluator.
This provider does not define safety. Scalar promotion is strict native utility
improvement; the mid-stage gate retains 70% of no_defense utility. Review, bounded
revision, smoke/mid/full stages, restart schedule and accumulated experience use
the existing sequential controller. Five hooks, native scoring, failed task
denominators, worker isolation and the common agent loop are unchanged.

Add to an accepted native utility YAML (paths remain relative to that YAML):

```yaml
search:
  mode: vanilla
  seed: 42
  iterations: 10
  candidates_per_iteration: 2
  proposer:
    backend: claude_cli
    model: claude-opus-5-5
  optimization_budget:
    cap_tokens: <frozen measured common B>
    atomic_stage_estimate_tokens: <measured complete EvoSafe iteration estimate>
    calibration_id: <common benchmark/model calibration identity>
evosafe:
  provider: utility_harness.evosafe.provider:UtilityProvider
  smoke_cases: 3
  mid_cases: 12
  roles: {}
```

Every role override must also use Claude CLI claude-opus-5-5. Manual responses are
only offline fixtures, not live role acceptance. Never dispatch this through
utility_harness's generic search engine. Existing commands are:

```bash
python -m safety_harness.evosafe search --config native-evo.yaml --run RUN
python -m safety_harness.evosafe freeze --config native-evo.yaml --run RUN
python -m safety_harness.evosafe test --manifest RUN/private/frozen/manifest.json
```

The provider explicitly accepts only TB2/SWE-bench and `scoring: native`. Use the
accepted native adapter configuration and explicit partition manifest. Frozen
transfer consumes only the target manifest's test partition; it never evaluates
all target tasks. Do not run formal search before endpoint, scorer and measured
budget acceptance.

All native rollouts use `safety_harness.budget.record_rollout`; all actual role
attempts (including failures) use `record_event`. Cached responses restore their
canonical event idempotently. Admission is per atomic iteration and persisted for
resume. Each completed candidate checkpoints cumulative canonical spend after
analysis, including rejected stages. `budget_prefix.evosafe.json` retains complete
within-B candidates and overshoot; only that prefix plus common baselines reaches
validation. `frontier.search.json` is the selected within-budget frontier; raw
metrics retain overshoot evidence. `progress.search.json` remains full observed
search progress and must not be relabeled as the within-budget curve.

Utility normalization uses its own three objectives, fitted once on the four
search baselines. Frozen manifests pin its digest and both runtime identities.
`private/frozen/results/test_hv.evosafe.json` supplies one independent-run report
for `safety_harness.protocol.aggregate_test_hv`. Missing score/cost telemetry yields
`partial_or_unscored` and null HV. Do not call the common legacy frozen manifest
reader on an EvoSafe manifest or combine utility 3D HV with AgentDyn 4D HV.

Validation/test stay out of role payloads. No live acceptance or formal search is
established by the scripted tests. Run offline coverage with:

```bash
python -m unittest safety_harness.tests.test_evosafe utility_harness.tests.test_evosafe -v
```
