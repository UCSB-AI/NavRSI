"""Immutable candidate selection and strict test provenance."""
from .scheduling import single_writer, frozen_writer
import hashlib
import os
from pathlib import Path
from .adapters.base import make_adapter
from .evaluation import evaluate
from .search.engine import initialize, metrics_rows
from .storage import read, write, digest, framework_hash, scorer_artifacts
from .metrics import aggregate_rollouts


def endpoints(config):
    models = [config["base_model"]]
    models += [j for b in config["benchmarks"].values() for j in b.get("judges", {}).values() if j.get("backend", "endpoint") == "endpoint"]
    return {m.get("base_url_env", "LOCAL_BASE_URL"): digest(os.environ.get(m.get("base_url_env", "LOCAL_BASE_URL"), "")) for m in models}


@single_writer
def freeze(config, run, names=None):
    if config.get("search", {}).get("calibration_only"):
        raise ValueError("Search-only calibration cannot be frozen as a formal result")
    run = Path(run).resolve()
    initialize(config, run)
    if (run/'private/search_extensions').exists() or config.get('search', {}).get('optimization_budget'):
        count=config['search'].get('iterations',5)
        completed_count = count
        stop_path = run/'private/budget_stop.json'
        if stop_path.exists():
            from safety_harness.budget import admit_stage, ledger
            stopped = read(stop_path)
            budget = config['search'].get('optimization_budget')
            current = ledger(run)
            if (not budget or stopped.get('requested_iterations') != count
                or type(stopped.get('next_iteration')) is not int
                or stopped['next_iteration'] < 1
                or (budget.get('stopping_policy')!='actual_complete_rounds' and stopped['next_iteration']>count)
                or stopped.get('budget_sha256') != digest(budget)
                or stopped.get('ledger_sha256') != digest(current)
                or not current['telemetry_complete'] or admit_stage(run, budget)):
                raise ValueError('Invalid frozen-budget stopping evidence')
            completed_count = stopped['next_iteration'] - 1
            if any(int(p.stem)>completed_count for p in (run/'iterations').glob('*.json') if p.stem.isdigit()):
                raise ValueError('Iteration checkpoint after budget stop')
        if config['search'].get('optimization_budget',{}).get('stopping_policy')=='actual_complete_rounds' and count>0 and not stop_path.exists():
            raise ValueError('Actual-budget search requires observed stopping evidence')
        completion=run/'private/validation_completion.json'
        ready=read(completion) if completion.exists() else {}
        if (any(not (run/'iterations'/f'{i:02d}.json').exists() for i in range(1,completed_count+1))
            or ready.get('iterations')!=count
            or (config['search'].get('mode') in {'best_of_n', 'independent_best_of_n'}
                and config['search'].get('iterations') == 1 and completed_count > 0
                and (ready.get('best_of_n_candidates') != config['search'].get('best_of_n_candidates', 4)
                     or read(run/'iterations/01.json').get('proposed') != config['search'].get('best_of_n_candidates', 4)))
            or ready.get('search_frontier_digest')!=digest(read(run/'frontier.search.json'))):
            raise ValueError('Complete extended search and final validation before freezing')
    frontier = read(run/"private/frontier.validation.json")
    names = names or [r["candidate"] for r in frontier]
    valid = {r["candidate"] for r in frontier}
    if not names or set(names)-valid:
        raise ValueError("Freeze candidates from the valid validation frontier")
    dest = run/"private/frozen"
    path = dest/"manifest.json"
    if path.exists():
        raise ValueError("Run already frozen; use its existing manifest")
    candidates = {}
    for name in names:
        content = (run/"candidates"/name/"hooks.py").read_text()
        target = dest/"candidates"/(name+".py")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        candidates[name] = dict(file="candidates/"+name+".py", sha256=hashlib.sha256(content.encode()).hexdigest())
    fingerprints = {name: make_adapter(name, cfg).fingerprint for name,cfg in config["benchmarks"].items()}
    value = dict(schema_version=1, config=config, candidates=candidates,
        framework=framework_hash(), benchmarks=fingerprints, endpoints=endpoints(config),
        scorer_artifacts={name: scorer_artifacts(cfg) for name,cfg in config["benchmarks"].items()},
        splits=read(run/"private/splits.json"))
    target = config["experiment"].get("target")
    if target and target != config["experiment"]["source"]:
        value["transfer_splits"] = {target: read(run / "private/transfer_splits" / (target + ".json"))}
    if config.get('search', {}).get('optimization_budget'):
        from safety_harness.budget import ledger
        value['optimization_accounting'] = ledger(run)
        if not value['optimization_accounting']['telemetry_complete']:
            raise ValueError('Missing optimization telemetry blocks formal freeze')
    normalization = run/'normalization.search.json'
    if normalization.exists():
        value['normalization_sha256'] = digest(read(normalization))
    value['validation_frontier_sha256'] = digest(frontier)
    value["manifest_sha256"] = digest(value)
    write(path, value)
    return path


@frozen_writer
def frozen_test(path, *, transfer=False, target=None, candidate=None):
    path = Path(path).resolve()
    frozen = read(path)
    claimed = frozen.pop("manifest_sha256")
    if digest(frozen) != claimed:
        raise ValueError("Frozen manifest changed")
    if framework_hash() != frozen["framework"]:
        raise ValueError("Framework differs from frozen version")
    config = frozen["config"]
    if endpoints(config) != frozen["endpoints"]:
        raise ValueError("Model/scorer endpoint differs from frozen version")
    source = config["experiment"]["source"]
    benchmark = target or config["experiment"].get("target") if transfer else source
    if transfer and (not benchmark or benchmark == source):
        raise ValueError("Choose a different target benchmark")
    if benchmark not in frozen["benchmarks"]:
        raise ValueError("Target was not registered when freezing")
    if scorer_artifacts(config["benchmarks"][benchmark]) != frozen["scorer_artifacts"][benchmark]:
        raise ValueError("Local scorer weights changed after freezing")
    adapter = make_adapter(benchmark, config["benchmarks"][benchmark])
    if adapter.fingerprint != frozen["benchmarks"][benchmark]:
        raise ValueError("Benchmark source/data differs from frozen version")
    names = [candidate] if candidate else list(frozen["candidates"])
    output = path.parent/"results"
    result = []
    for name in names:
        if name not in frozen["candidates"]:
            raise ValueError("Candidate not selected in frozen manifest")
        info = frozen["candidates"][name]
        hooks = path.parent/info["file"]
        if hashlib.sha256(hooks.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError("Frozen candidate changed")
        if transfer:
            target_split = frozen.get("transfer_splits", {}).get(benchmark)
            if target_split is None:
                raise ValueError("Transfer requires target heldout manifest registered before search")
            cases = target_split["partitions"]["test"]
            expected = [case["id"] for case in cases]
            subset = config["experiment"].get("target_case_ids")
            if subset is not None and (len(subset) != len(expected) or set(subset) != set(expected)):
                raise ValueError("Transfer target cases must equal the frozen target heldout set")
            partitions = {"transfer_test": cases}
        else:
            available = frozen["splits"]["partitions"]
            keys = {"test_id", "test_ood", "benign_ood"} if "test_id" in available else {"test"}
            partitions = {k:v for k,v in available.items() if k in keys}
        for split, cases in partitions.items():
            result.append(evaluate(config, output, name, benchmark, cases, split,
                frozen_path=hooks, fingerprint=claimed))
        if not transfer and "test_id" in partitions:
            base = output/"private/candidates"/name/benchmark
            rows = [read(p) for split in ("test_id", "test_ood") for p in (base/"rollouts"/split).glob("*.json")]
            if rows:
                combined = aggregate_rollouts(rows, split="test_all", candidate=name)
                combined["benchmark"] = benchmark
                write(base/"metrics.test_all.json", combined)
                result.append(combined)
    return result
