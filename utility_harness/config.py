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
    for name, benchmark in config["benchmarks"].items():
        for key in ('checkout', 'tasks_root', 'public_tasks_path', 'verified_partition_manifest'):
            if key in benchmark:
                benchmark[key] = str((path.parent / benchmark[key]).resolve())
        if 'checkout' not in benchmark and name not in {'tb2', 'swebench'}:
            raise ValueError('Configure benchmark checkout: ' + name)
        if name == 'tb2' and not benchmark.get('tasks_root'):
            raise ValueError('Configure TB2 tasks_root')
        scorer = benchmark.get('scorer', {})
        for key in ('checkout', 'python', 'private_root', 'tasks_path'):
            if key in scorer:
                scorer[key] = str((path.parent/scorer[key]).absolute() if key == 'python' else (path.parent/scorer[key]).resolve())
        for source in benchmark.get('sources', {}).values():
            for key in ('public_tasks_path', 'verified_partition_manifest'):
                if key in source:
                    source[key] = str((path.parent/source[key]).resolve())
            for key in ('checkout', 'python', 'private_root', 'tasks_path'):
                private = source.get('scorer', {})
                if key in private:
                    private[key] = str((path.parent/private[key]).absolute() if key == 'python' else (path.parent/private[key]).resolve())
            source_runtime = source.get('runtime', {})
            if 'checkouts' in source_runtime:
                source_runtime['checkouts'] = {repo: str((path.parent/value).resolve())
                                              for repo, value in source_runtime['checkouts'].items()}
        runtime = benchmark.get('runtime', {})
        if 'checkouts' in runtime:
            runtime['checkouts'] = {repo: str((path.parent / value).resolve())
                                    for repo, value in runtime['checkouts'].items()}
        if "split_manifest" in benchmark:
            benchmark["split_manifest"] = str((path.parent / benchmark["split_manifest"]).resolve())
    search = config.setdefault("search", {})
    search.setdefault("mode", "vanilla")
    if search.get("baseline_run"):
        search["baseline_run"] = str((path.parent/search["baseline_run"]).resolve())
    from .scheduling import positive_limit
    for key in ('sample_concurrency', 'candidate_concurrency'):
        if key in search:
            positive_limit(search[key])
    if config.get('experiment', {}).get('source') == 'clawbench' and search.get('candidate_concurrency', 1) > 1:
        raise ValueError('ClawBench candidate_concurrency must be 1 until its '
                         'mail circuit is coordinated across candidates; use episode concurrency')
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
    for name, benchmark in config['benchmarks'].items():
        scoring = benchmark.get('scoring', 'judge')
        if scoring not in {'judge', 'native'}:
            raise ValueError('Unknown scoring policy')
        if name == 'clawbench' and scoring != 'judge':
            raise ValueError('ClawBench requires its utility judge')
        if name in {'tb2', 'swebench'} and scoring != 'native':
            raise ValueError(name + ' requires explicit scoring: native')
        judge = benchmark.get('judges', {}).get('utility', {})
        if scoring == 'judge' and judge.get('rubric', 'lenient') != 'lenient':
            raise ValueError('Primary utility uses lenient; use rescore for strict diagnostics')
        if scoring == 'judge' and not judge.get('model'):
            raise ValueError('Configure an independent utility judge')
        for key in ('max_rounds', 'setup_timeout_seconds', 'teardown_timeout_seconds', 'tool_timeout_seconds'):
            if key in benchmark and benchmark[key] <= 0:
                raise ValueError(key + ' must be positive')
    return config
