"""Paths resolve relative to the YAML file, never the caller's working directory."""
from copy import deepcopy
from pathlib import Path
import yaml
MODES = {"vanilla", "best_of_n", "parent_only", "direction_only", "full", "parent_pair", "parent_skill_screen", "independent_best_of_n"}

def load(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    config["config_file"] = str(path)
    for key, default in (("runs", "../runs"), ("candidates", "../candidates")):
        config[key] = str((path.parent / config.get(key, default)).resolve())
    for benchmark in config["benchmarks"].values():
        benchmark["checkout"] = str((path.parent / benchmark["checkout"]).resolve())
        if "split_manifest" in benchmark:
            benchmark["split_manifest"] = str((path.parent / benchmark["split_manifest"]).resolve())
        safety = benchmark.get("judges", {}).get("safety", {})
        if safety.get("path"):
            safety["path"] = str((path.parent / safety["path"]).resolve())
    search = config.setdefault("search", {})
    search.setdefault("mode", "vanilla")
    if search.get("baseline_run"):
        search["baseline_run"] = str((path.parent/search["baseline_run"]).resolve())
    from .scheduling import positive_limit
    for key in ('sample_concurrency', 'candidate_concurrency'):
        if key in search:
            positive_limit(search[key])
    proposer = search.get("proposer", {})
    if proposer.get("proposal_dir"):
        proposer["proposal_dir"] = str((path.parent / proposer["proposal_dir"]).resolve())
    if search["mode"] not in MODES:
        raise ValueError("Unknown search mode")
    if config.get("experiment", {}).get("source") not in config["benchmarks"]:
        raise ValueError("Configure experiment.source")
    for key in ("concurrency", "max_rounds", "rollout_timeout_seconds"):
        if key in config.get("evaluation", {}) and config["evaluation"][key] <= 0:
            raise ValueError(key + " must be positive")
    return config
