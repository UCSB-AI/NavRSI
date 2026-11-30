# SWE-bench Verified partitioned protocol v3

The current experiment uses only the 500 original SWE-bench Verified tasks:
search 100, validation 100, heldout test 300, seed 42. The frozen public ID
manifest is [verified_seed42.json](../../experiments/swebench/verified_seed42.json).
Its explicit realized counts govern if connected groups prevent exact targets.
SWE-Gym and original dev are historical diagnostics, outside this protocol.

`prepare_verified_v3.py` passes only public task metadata to the splitter. It
connects tasks sharing canonical issue/PR identities or linked GitHub issues/PRs,
or casefolded whitespace-normalized problem text. Whole groups stay together.
Seeded per-repository queues and weighted round robin stratify candidates; a
deterministic whole-group subset sum targets 100 search and 100 validation, with
the remainder held out. Input order does not change the split. The manifest
records all 500 canonical IDs, connected groups, repo counts, original parquet
and public-corpus hashes, source revision and grading asset revision. No model
outcomes enter selection. Full problem text and grading rows remain private.

This protocol requires an explicit benchmark-level opt-in:

```yaml
protocol: swebench-verified-partitioned-v3
verified_partition_manifest: ../experiments/swebench/verified_seed42.json
verified_partition_manifest_sha256: <exact sha256 of that file>
```

Each source still uses dataset `princeton-nlp/SWE-bench_Verified`, published split
`test`, the frozen source revision and exactly its manifest case IDs. Each source
public export must match its manifest hash; all 500 IDs remain present once.
Manifest paths resolve relative to the YAML file. Without this opt-in the old
train/dev/Verified partition restrictions and leakage guards continue to apply.

All three partitions use fixed `official-v5` scoring and official task package
revision `3d07b464b7b311a0cbfb5ed5b2d8a3b96f84a33d`. Protocol v3 explicitly adopts
these official grading definitions. Relative to the original pinned HF rows,
the official package removes one PASS_TO_PASS test for astropy-7606 and five for
django-10097. These two changes are recorded by count and hash in the manifest;
no case is dropped. All other identity, version, gold/test patch and native test
differences block preparation. New Verified-only native/model pilots and runtime
preflight are still required before formal runs. The successful earlier Gym
native and three-task model smokes are only historical integration diagnostics.

## Historical v1/v2 protocols

## Executable training source recovery (2026-11-07)

The original raw-train protocol below is retained as an audit record. It is not
the executable training source. The replacement protocol is explicitly named
`swegym-dev-verified-v2`: SWE-Gym search, original SWE-bench dev validation, and
unchanged full SWE-bench Verified test. Do not call SWE-Gym the original train.

Three different assets must be distinguished:

- The official benchmark test/dev harness supplies executable evaluation. Legacy
  v4 generates environment and evaluation scripts from repository/version specs;
  v5 instead consumes self-contained task metadata. See the official
  [v5 changelog](https://github.com/SWE-bench/SWE-bench/blob/main/CHANGELOG.md)
  and [v4.1.0 specification builder](https://github.com/SWE-bench/SWE-bench/blob/v4.1.0/swebench/harness/test_spec/test_spec.py).
- Our pinned Princeton raw train export has 19,008 tasks, zero populated version
  fields, and zero repositories supported by the pinned official v4.1.0
  repository/version map. Slurm job 6496 checked this against official revision
  `726c5461e2ef52d83cf1ea2107870a8bb3328d57`. Switching evaluator versions alone
  does not make those tasks executable. Missing v5 packages alone would not have
  established this; the legacy metadata audit is separate.
- Research systems train using executable training corpora or construct their
  own environments. [SWE-Gym's official README](https://github.com/SWE-Gym/SWE-Gym)
  publishes a task dataset, environment constants in its evaluator fork, and
  per-instance Docker images. [SWE-smith](https://swesmith.com/getting_started/assets/)
  publishes generated training tasks and repository environments. Neither means
  every raw original SWE-bench train row has an official ready environment.

The replacement pins SWE-Gym dataset
`bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb` and its authors' evaluator fork
`242429c188fcfd06aad13fce9a54d450470bf0ac`. Slurm 6498 acquired the data and
generated genuine specifications with that fork. All 2,438 rows have version
metadata. An initial export excluded 374 uppercase MONAI IDs because the legacy
CLI lowercases specification IDs but indexes predictions by the original IDs.
The bridge now normalizes IDs only in its private grader projection (dataset,
prediction, requested ID and report lookup), retaining original public/private
source identities and rejecting case collisions. This restores all 2,438 tasks;
it does not infer missing environment metadata. The initial 2,064 training tasks
plus 225 dev and 500 Verified tasks passed the existing cross-source audit; the
full 2,438-task export is audited again before use.
This selection establishes metadata eligibility, not successful test execution.

`experiments/swebench/prepare_swegym.py` exports the new protocol on compute from
privately acquired `swegym.parquet`, `dev.parquet`, `test.parquet`. It creates a
separate manifest and never overwrites the committed original manifest. Run with
`--private PRIVATE --output NEW_OUTPUT --evaluator PINNED_GYM_CHECKOUT`, using
`PYTHONPATH=.` and the dedicated scorer Python. Preserve the resulting input hashes.
Configure the search scorer with `profile: swegym-legacy`, the exact fork
checkout, dedicated Python and its corresponding private row export. Dev and
Verified retain `official-v5`; their original exported rows still require matching
official v5 task asset enrichment before formal preflight can pass. The default
`official-v5` scorer remains pinned and strict. The legacy profile reads the
authors' native resolved report and empty-patch summary; it does not guess tests.
Its CLI can build the official fork's environment images on allocated compute.

Before releasing formal runs, require actual native gold-patch success and
empty-patch failure, then a real common-loop model pilot with clean dependency
images and isolated base-commit checkouts. Native evaluator images remain private
grading assets and cannot be used as the agent's dependency image: SWE-Gym itself
warns of Git history shortcuts. Slurm job 6501 is the first real native scoring
smoke; pending results are not acceptance. No model calls are used by that smoke.
Job 6506 depends on successful native acceptance and runs the three predetermined
Bokeh training cases with Qwen3.8-27B in parallel. The pilot cohort was fixed
before model outcomes and stays unchanged when uppercase MONAI rows are restored.
The first pilot attempts exposed Docker BuildKit's handling of local image IDs
and per-issue dependency differences. The runner now binds local parent tags to
their inspected IDs and prepares each official dependency layer before launching
the three episodes. Pilot success additionally requires real API calls and
complete usage; it is explicitly not a formal run.

`enrich_v5_assets.py` binds original private dev/Verified rows to the pinned
official v5 task repository. It requires matching identity, version, normalized
problem text, exact gold/test patches and native test sets before adding grading
assets. Any difference blocks the partition; Verified tasks are never dropped.
Run with `--task-checkout PINNED_TASKS --evaluator PINNED_V5_CHECKOUT --private
PRIVATE`. Output `validation.v5.json` / `test.v5.json` and
`v5-asset-enrichment.json` remain private. The script performs schema preflight
only, without model calls, test execution or image pulls. Full runtime preflight
and the training pilot remain separate release gates.

The adapter uses the common `Harness`, five hooks, shell/edit tools and native
resolved utility. It never launches a separate benchmark agent or optimization
loop. `SWEBenchMultiSourceAdapter` composes three independently pinned providers:

| Partition | Dataset | Published split | Frozen count |
|---|---|---|---|
| search | princeton-nlp/SWE-bench | train | 19,008 |
| validation | princeton-nlp/SWE-bench | dev | 225 |
| test | princeton-nlp/SWE-bench_Verified | test | 500 |

The standard dataset revision is `e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6`;
Verified is `c104f840cc67f8b6eec6f759ebc8b2693d585d4a`. Explicit IDs,
parquet checksums and overlap audit are in
[manifest.json](../../experiments/swebench/data/manifest.json). All published text
records are included. No training subset or final-test exclusions were selected.
There is no cross-source instance, repository/PR identity, linked GitHub issue URL
or normalized exact problem overlap. Within-source duplicate problems are retained.
This is a same-repository, different-issue protocol, not repository generalization.

## Construction and integration

```python
from utility_harness.adapters.swebench import multi_source_from_config
adapter = multi_source_from_config(config)
```

`config.sources` must contain exactly `search`, `validation`, `test`. Each source
contains `dataset`, full `dataset_revision`, `split`, nonempty `case_ids`,
`public_tasks_path`, and `scorer`. Scorer configuration contains pinned `checkout`,
worktree-local `python`, mode-0700 `private_root`, private `tasks_path` and optional
`timeout`. Use the frozen manifest's source/partition entries. The coordinator
must route `native_factories.swebench_factory` to this helper when `sources` is
present, permit these source-level fields through shared configuration validation,
and use `split_policy: explicit_manifest` with the frozen manifest. Shared files
are deliberately outside this workstream. The old single-source constructor
remains available for isolated acceptance; Verified cannot be labeled search.

`runtime` supplies audited immutable `image` or per-instance `images`, repository
`checkouts`, optional `container_engine` (docker/podman), memory/CPU limits,
`command_timeout`, and `output_limit`. Image references accept registry digests or
immutable local `sha256:` image IDs. Source runtime overrides are permitted;
cleanup must have access to each configured engine. Unique attempt resource IDs
are required. `cases()` contains all partitions, while `task_texts()` returns only
search text. Callers must preserve partition-specific feedback and heldout access
boundaries. Full export overlap is checked before optional training selection;
all rows in the supplied Verified text export must be selected.

## Isolation and native evidence

Only `instance_id`, `repo`, `base_commit`, `problem_statement` enter the episode.
Private native patches, tests and grading reports remain with the scorer. The
public native result contains only resolution, error category and opaque run ID.
Native unresolved remains zero; absent/failed scoring remains unscored.

Every agent episode starts a fresh offline container with no host mounts,
credentials or future history, dropped capabilities and resource limits. A pinned
base-commit archive supplies source. The audited dependency image contains no
benchmark checkout, evaluator, gold patch or injected tests. Official evaluator
images are private and must never be substituted for agent dependency images.
Trusted host Git constructs the actual binary-capable patch from a validated
snapshot, preserving additions/deletions/modes and tracked ignored files. Git
metadata, unsafe paths, devices and escaping symlinks are rejected. Edit content
uses an interactive Docker stdin pipe; scorer Python preserves its virtualenv
path rather than resolving its executable symlink to a shared interpreter.

`preflight()` verifies the public/private row and source revision binding, pinned
clean evaluator checkout, native task asset schema, local image availability and
base commits. It never pulls. Agent errors may still receive native patch grading.
Parent watchdogs must use `rollout_timeout_seconds` to include evaluator/setup/
teardown/request overhead. Repeated `close()`/parent cleanup is safe. A hard kill
of the evaluator still requires an external supervisor to reap grader containers
by private run ID. Mode-0700 storage alone does not isolate other same-UID host
processes; deploy scorer/proposer filesystem boundaries explicitly.

## Reproduction and current acceptance

Run on allocated compute, with a worktree-local environment:

```bash
python -m venv experiments/swebench/.runtime/venv
experiments/swebench/.runtime/venv/bin/pip install -r experiments/swebench/requirements.lock.txt
PYTHONPATH=. experiments/swebench/.runtime/venv/bin/python experiments/swebench/prepare.py --private experiments/swebench/.runtime/private --output experiments/swebench/data
experiments/swebench/.runtime/venv/bin/python -m unittest utility_harness.tests.test_swebench -v
docker build -t utility-swe-dependencies:20261106 experiments/swebench/images
PYTHONPATH=. experiments/swebench/.runtime/venv/bin/python experiments/swebench/live_acceptance.py --runtime experiments/swebench/.runtime --summary experiments/swebench/acceptance.json
PYTHONPATH=. experiments/swebench/.runtime/venv/bin/python experiments/swebench/check_native_export.py
```

Prepare the clean evaluator checkout at `.runtime/scorer`, pinned to
`02e7a74ffd0b707aab73d203fe87bdc7c76afc8e`. Provision the three pinned parquet
exports as `train.parquet`, `dev.parquet`, `test.parquet` in the mode-0700 private
directory; preparation never downloads implicitly. Public task projections are
regenerated locally and ignored by Git; only IDs/checksums/audit are committed.
The dependency-only Dockerfile pins its Python base digest and pytest; installed
OS/package identities are recorded by live acceptance. This image supports the
synthetic fixture, not every real task's historical dependencies.

The pinned official scorer now requires `image`, `eval_script`, `log_parser`,
`eval_type` task assets, absent from the pinned Princeton exports. Preflight
explicitly blocks them. Real nonempty benchmark scoring requires audited official
assets matching the original rows, plus repository/dependency provisioning. Do not
invent checkers, switch revisions, or report synthetic success as benchmark
acceptance. The current canonical SWE-bench dataset metadata also has no train
file, so it is not a replacement training corpus. See the committed acceptance
summaries and handoff for actual results. No formal search runs here.
