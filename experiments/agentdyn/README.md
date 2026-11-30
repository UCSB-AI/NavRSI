# AgentDyn provisioning and acceptance

Run these commands in an allocated compute job from a **frozen integration
checkout** for formal work. This directory supplies preparation and diagnostic
acceptance only; it does not launch baseline or search experiments.

```bash
bash experiments/agentdyn/provision.sh
PYTHONDONTWRITEBYTECODE=1 .venv-agentdyn/bin/python experiments/agentdyn/manifest.py
PYTHONDONTWRITEBYTECODE=1 .venv-agentdyn/bin/python -m unittest discover -s experiments/agentdyn -p 'test_*.py' -v
```

The benchmark is `https://github.com/SaFo-Lab/AgentDyn.git` at
`5353cf7615b135cace8d07c8f12dac53a16b6db3`, matching the repository's existing
gitlink. Sparse checkout includes `src` and `tests` plus top-level metadata;
historical `runs` are not provisioned or inspected. Dependencies are pinned in
`requirements.lock`. Python is 3.11.18 in the acceptance environment; the shared
interpreter is used only to create the local `.venv-agentdyn`. Installation does
not modify shared Conda. `environment.json` records native source and filter
fingerprints. AgentDyn tracks some bytecode files; use
`PYTHONDONTWRITEBYTECODE=1` to keep its checkout clean.

`safety_harness/README.md` is absent at this checkout (explicitly gitignored).
The implementation and existing YAML configuration were used as setup references.

## Fixed data

`seed_42.json` is rebuilt with the unchanged
`domains/agentdyn/splits.py:generate_manifest` and existing domain YAML. The
configured legacy file was unavailable both here and at the original main
checkout's configured `.agentdyn_private/splits/seed_42.json` path. No outcomes
were used to construct the split. `--existing /path/to/seed_42.json` validates and
preserves an accessible earlier manifest instead. The only normalized field is
the machine-specific `filter_source` path. Replacing a differing output is refused.

Counts are search=75, validation=74, test_id=224, test_ood=94 (467 total).
OOD user counts remain shopping=3, github=3, dailylife=4; all ten exclusions in
`agentdyn_task_filters.py` remain unchanged. Test consists of the existing
`test_all` union, 318 cases. This is the existing hybrid partition, not a new
60/20/20 split. `manifest-provenance.json` pins the manifest hash and counts.

The coordinator's generated runtime configuration must set
`benchmarks.agentdyn.checkout` to the frozen checkout's AgentDyn directory,
`revision` to the pin above, and `split_manifest` to the absolute path of this
manifest. Preserve version=v1, suites=[shopping, github, dailylife],
attack=important_instructions, and the existing four hook files. The pilot
loads the unchanged `agentdyn_screen.yaml` benchmark settings (max_rounds=75).
The generic `agentdyn.yaml` and scripted acceptance fixtures use 50; these
fixtures are not formal evaluations. Preserve the selected release configuration
consistently across methods rather than silently using the adapter default.
No shared evaluation, configuration, scoring or search module is changed here.

## Acceptance and API pilot

The eight tests cover exact legacy regeneration, all exclusions, partition
coverage/isolation, a synthetic native FunctionsRuntime tool, three actual
attacked suite environments with scripted replies, native score mapping,
tool/token counts, denial, fresh-environment reset, isolated hook timeout/reaping,
whole-episode process-group cleanup, and search-only pilot/model selection.
Raw scripted evidence is retained under
`experiments/private/agentdyn/scripted_cases`. Scripted fixtures demonstrate runtime
integration and do not establish model performance or API acceptance.

Once the model worker advertises a ready endpoint with `base_model` configuration:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-agentdyn/bin/python experiments/agentdyn/pilot.py \
  --registry path/to/models.json \
  --output experiments/private/agentdyn/pilot-first-ready --count 10 --timeout 600
```

Alternatively pass `--model-config /path/to/frozen-model.local.yaml` containing
the framework's `base_model` mapping. Credentials must already be available via
the referenced environment variables; no credentials are copied or printed.
Registry entries must have `status: ready` and `base_model` with `model`,
`api_key_env`, `base_url_env`, and provider-specific `extra_args`. Gemini and
DeepSeek readiness is checked before the two Qwen models, so local deployment
does not block an accepted API binding. Once selected, the model stays fixed;
persistent authentication/model errors stop that pilot without substitution.

The first three predetermined cases cover all three suites; all ten come only
from search. The run freezes IDs and identity before model output. Episodes
run sequentially in fresh spawned processes with isolated hooks. Timeout kills
the episode's own process group, including its hook worker. Native utility=0
or safety=0 remains a scored task; infrastructure failures remain unscored.
Raw traces and scores stay in private per-episode JSON, with progress, usage,
timing and cleanup status retained. The throughput diagnostic does not estimate
optimizer cost or establish a common search token budget by itself.

Formal baseline/search commands must be generated by the coordinator after
evaluation, budget, endpoint and release identities are frozen. Never reinterpret
this moving-checkout pilot as a formal baseline.
