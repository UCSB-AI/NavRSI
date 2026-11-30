# SWE development acceptance artifacts

Current protocol: **Verified-only v3**, seed 42, targets 100 search / 100 validation
/ 300 heldout test. [verified_seed42.json](verified_seed42.json) freezes all public
IDs, connected groups, repo distributions, source hashes and the two explicitly
authorized official-v5 PASS_TO_PASS updates. `prepare_verified_v3.py` exports
public/private partition artifacts without using model outcomes. Explicit
manifest opt-in is required; see [SWEBENCH.md](../../utility_harness/docs/SWEBENCH.md).
The existing Gym runs are historical diagnostics and do not establish v3 results.

## Historical v1/v2 acceptance

2026-11-07 recovery: use the explicitly named `swegym-dev-verified-v2` training
source described in [SWEBENCH.md](../../utility_harness/docs/SWEBENCH.md).
`prepare_swegym.py` exports the pinned executable training corpus;
`audit_legacy_support.py` independently checks original raw exports against the
official v4.1.0 generator. The original raw-train manifest remains an audit record.
Missing v5 packages must not be generalized into missing official benchmark test
environments. Native gold/empty scoring and an actual agent pilot are still gates.

Implementation: `utility_harness/adapters/swebench*.py`.
Protocol, trust boundaries and reproduction commands:
[SWEBENCH.md](../../utility_harness/docs/SWEBENCH.md).

- `data/manifest.json`: pre-model full train/dev/Verified IDs, pinned revisions,
  source file hashes, cross-source overlap and within-source duplicate audit.
- `requirements.lock.txt`: actual worktree-local scorer/client environment pins;
  evaluator source is the protocol commit. Linux/Python 3.11 environment.
- `images/Dockerfile`: dependency-only synthetic acceptance image build recipe.
- `images/packages.accepted.txt`: installed dependency image package identities.
- `acceptance.json`: real Docker/scripted common-loop patch, official CLI parity,
  timeout cleanup, task reset and image audit results. Synthetic fixture only.
- `native-export-check.json`: actual official-train empty-patch result and the
  nonempty-patch v5 schema blocker; no native private logs or patches included.
- `model_smoke.py` / `model-smoke.json`: paid exact Gemini target-model synthetic
  smoke and observed gateway schema blocker, with missing usage explicitly retained.
- `integration.patch`: exact coordinator-owned glue, not applied in this worktree.
  Check/apply in the coordinator integration worktree after cherry-picking the SWE
  implementation: `git apply --check experiments/swebench/integration.patch`, then
  `git apply experiments/swebench/integration.patch`. This adds source factory
  dispatch and nested path normalization, preserving virtualenv Python symlinks.

All `.runtime/` content and generated public projections are ignored. Native rows,
patches, hidden tests, evaluator images' fixture contexts and logs stay below the
mode-0700 `.runtime/private/` directory. Keep that entire directory outside
proposer/candidate roots. Synthetic evaluator images are private grading assets;
the agent image contains dependencies only.

Real benchmark release remains blocked: original pinned task exports have no v5
image/script/parser/eval-type assets. The exact official scorer requires them.
Source assets must be obtained from an audited official preparation path and bound
to original public/private row identity; do not fabricate evaluation scripts,
replace official versions or use dev/Verified as train. Historical dependencies
and base checkouts need per-task preparation. The published Gemini gateway reached protocol-ready status. Actual SWE tool
schemas then failed HTTP400 because its native schema translation rejects
`additionalProperties`. The model owner has the exact blocker; no retry until
that conversion is fixed. No three-task real model smoke or throughput pilot ran. Formal optimization is forbidden from this checkout.
