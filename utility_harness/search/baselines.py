"""Import an immutable, compatible baseline search starting point."""
from pathlib import Path
from ..evaluation import evaluation_inputs
from ..metrics import aggregate_rollouts
from ..storage import read, write, digest, framework_hash, evaluation_hash
from .pareto import load_normalization_profile


def import_baselines(config, run, origin, split, adapter, names):
    run, origin = Path(run), Path(origin).resolve()
    if run.resolve() == origin:
        raise ValueError("Baseline source must be a different run")
    marker = run/"private/baseline_import.json"
    if marker.exists():
        record = read(marker)
        if record["source_run"] != str(origin):
            raise ValueError("Baseline import source changed")
        for name, checksum in record["files"].items():
            if digest((run/name).read_text()) != checksum:
                raise ValueError("Imported baseline artifact changed: " + name)
        return
    signature = read(origin/"private/run.json")
    old = signature["config"]
    source = config["experiment"]["source"]
    if signature.get("evaluation", signature["framework"]) != evaluation_hash():
        raise ValueError("Baseline source framework differs; generate baselines with the current framework")
    if old["experiment"]["source"] != source or old["base_model"] != config["base_model"]:
        raise ValueError("Baseline benchmark or model configuration differs")
    for key in ("evaluation", "candidate_defaults"):
        if old.get(key, {}) != config.get(key, {}):
            raise ValueError("Baseline " + key + " configuration differs")
    if old["benchmarks"][source] != config["benchmarks"][source]:
        raise ValueError("Baseline benchmark/scorer configuration differs")
    if read(origin/"private/splits.json") != split:
        raise ValueError("Baseline dataset or partitions differ")
    if old["search"].get("baselines", names) != names:
        raise ValueError("Baseline candidate lists differ")
    profile = load_normalization_profile(origin/"normalization.search.json")
    if set(profile.baseline_candidates) != set(names):
        raise ValueError("Normalization does not describe the selected baselines")
    files = {"normalization.search.json": (origin/"normalization.search.json").read_text()}
    for name in names:
        relative = Path("candidates")/name
        hooks = origin/relative/"hooks.py"
        if hooks.read_text() != (Path(config["candidates"])/(name+".py")).read_text():
            raise ValueError("Baseline hook code differs: " + name)
        files[str(relative/"hooks.py")] = hooks.read_text()
        inputs = evaluation_inputs(signature.get('evaluation_config', old), source, hooks, adapter)
        rows = []
        for case in split["partitions"]["search"]:
            filename = relative/source/"rollouts/search"/(digest(case["id"])+".json")
            row = read(origin/filename)
            expected = digest(dict(inputs=inputs, case=case, split="search"))
            if row.get("evaluation_fingerprint") != expected:
                raise ValueError("Baseline fingerprint differs (endpoint, code, data or scorer): " + name)
            rows.append(row)
            files[str(filename)] = (origin/filename).read_text()
        metrics_path = relative/source/"metrics.search.json"
        metrics = read(origin/metrics_path)
        actual = aggregate_rollouts(rows, split="search", candidate=name)
        if any(metrics.get(k) != v for k, v in actual.items()):
            raise ValueError("Baseline metrics do not match saved rollouts: " + name)
        files[str(metrics_path)] = (origin/metrics_path).read_text()
        index = origin/relative/source/"index.search.json"
        if index.exists():
            files[str(relative/source/"index.search.json")] = index.read_text()
    # Validate everything before writing. Failed copies can be retried; marker is last.
    for name, content in files.items():
        target = run/name
        if target.exists() and target.read_text() != content:
            raise ValueError("Baseline import would overwrite existing results: " + name)
    for name, content in files.items():
        target = run/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    write(marker, dict(source_run=str(origin), files={name:digest(content) for name,content in files.items()}))
