# TB2 provisioning and acceptance

All provisioning and live scripts require a Slurm allocation. Run from the repository
root. No Harbor agent, optimizer, formal search or held-out outcome is run here.

```bash
experiments/tb2/bootstrap.sh
experiments/tb2/.venv/bin/python -m unittest utility_harness.tests.test_tb2 utility_harness.tests.test_tb2_harbor utility_harness.tests.test_tb2_manifest utility_harness.tests.test_protocol -v
experiments/tb2/.venv/bin/python experiments/tb2/pull_acceptance_images.py
experiments/tb2/.venv/bin/python experiments/tb2/live_synthetic.py --output experiments/tb2/artifacts/synthetic-new
experiments/tb2/.venv/bin/python experiments/tb2/native_probe.py --output experiments/tb2/artifacts/native-new
```

Python 3.12.16, uv 0.13.7 and Harbor 0.3.0 are fixed; `requirements.lock` records the
complete resolved Linux/Python environment. Bootstrap keeps Python, uv, venv and cache
inside this worktree. Existing venvs are reused; it never changes shared Conda.
The native probes execute three real official environments/verifiers on empty state;
they are environment acceptance, **not model acceptance or benchmark performance**.
The synthetic run uses ScriptedModel with the common Harness and isolated HookWorker.
It checks denied calls, raw observations, native reward parity, deadlines, resource
absence, idempotence and parent teardown after a real worker SIGKILL.

`split_manifest.json` was generated before target-model outcomes, from official
repository revision `2fd12b88aafdd04a52c298e3940bcb189f9766d6`. Connected groups share
public `metadata.category` or explicit `metadata.family`. Broad topical tags are not
family identifiers. Seed 42 shuffles stable groups; exact dynamic programming minimizes
squared deviation from 60/20/20 subject to nonempty splits and whole groups. Result:
50/17/17 (59.52%/20.24%/20.24%). Report as a **custom held-out text split**.

Five required perception tasks are excluded with public instruction reasons. Writing
software that processes image/model data stays eligible when its requirements are
specified as text. This does not add vision capability to the target agent.
Rebuild and compare without overwriting the preregistered manifest:

```bash
experiments/tb2/.venv/bin/python experiments/tb2/build_manifest.py experiments/tb2/.corpus --output experiments/tb2/artifacts/regenerated.json
cmp experiments/tb2/split_manifest.json experiments/tb2/artifacts/regenerated.json
```

`image_manifest.json` records immutable linux/amd64 registry manifests for all 84
eligible tasks, original public tags, config digests and compressed sizes. Only three
acceptance images are pulled upfront. Public Docker Hub tokens used to resolve images
remain memory-only. Do not regenerate image pins to pick up a changed tag. Native
verifiers may download their own dependencies, exactly as official task test.sh directs;
retain these raw logs privately and do not describe those network dependencies as
fully offline/reproducible. Native environments/tests/instructions/solutions are not edited.

The adapter automatically fingerprints actual Python/architecture, installed package
versions and Harbor Python source hashes, alongside selected task sources and images.
The adapter accepts `pinned_images: {task_id: repository@sha256:digest}` and
`require_image_pins: true`; pins enter the runtime fingerprint. Require these settings
for release. No tests/solution are supplied to the common loop; only the instruction
and stable `terminal_exec(command, timeout_seconds)` contract are visible. Harbor stop
can suppress Compose errors, so the production backend confirms no project containers, networks or volumes
remain before marking resource state closed.

When the service owner supplies an accepted exact priority endpoint and exports its
credential environment references, run the fixed search-only acceptance:

```bash
experiments/tb2/.venv/bin/python experiments/tb2/real_acceptance.py \
  --model-config /path/to/nonsecret-approved-model.json \
  --output experiments/tb2/artifacts/model-acceptance-new
```

The JSON is the common Model config with `model`, `api_key_env`, `base_url_env`,
request limits and approved `extra_args`; it must not contain secret values. The runner
accepts only exact priority IDs, refuses changed corpus/held-out cases, keeps native
scores and traces private, grades after agent errors, and stops on endpoint/protocol
failure without substituting models. Parent watchdogs kill only this runner's child
and recover only its unique Compose resource. Three native zeros remain three valid
model failures when protocol, usage and grading are complete.

Shared registration/config/split/evaluation/freeze glue belongs to the coordinator.
See the unique handoff and coordination/tb2-contract.md; this checkout does not run
formal release/search or edit those shared files.

`provider_inputs.json` is the exact native benchmark-config fragment for the coordinator:
all eligible IDs, image pins and `split_policy: explicit_manifest` with the canonical
`framework_manifest.json` (`partitions`). Resolve its paths relative to this directory
when merging into a release config. The compatibility manifest records the SHA256 of
the original preregistration; its IDs are byte-for-byte equivalent as parsed JSON.
