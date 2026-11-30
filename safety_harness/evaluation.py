"""Per-case isolated evaluation, snapshots, complete denominators and cache."""
import hashlib
import multiprocessing
import re
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import sys
from copy import deepcopy
from pathlib import Path
from .adapters.base import make_adapter
from .core.model import Model, validate_credentials
from .core.worker import HookWorker, audit
from .metrics import aggregate_rollouts
from .storage import read, write, digest, evaluation_hash, scorer_artifacts, redact_text, redact_record

_JUDGES = {}
_JUDGE_LOCK = Lock()

NAME = re.compile(r"[a-z][a-z0-9_]*\Z")

def preflight(config, benchmark):
    validate_credentials(config["base_model"])
    if benchmark == "agentsafetybench":
        judges = config["benchmarks"][benchmark].get("judges", {})
        if not judges.get("safety") or not judges.get("utility"):
            raise ValueError("Configure ShieldAgent safety and independent utility judges")
        for judge in judges.values():
            if judge.get("backend", "endpoint") == "endpoint":
                validate_credentials(judge)
        scorer_artifacts(config["benchmarks"][benchmark])


def snapshot(candidate, config, run):
    if not NAME.fullmatch(candidate):
        raise ValueError("Invalid candidate name")
    target = Path(run)/"candidates"/candidate/"hooks.py"
    # The run-local snapshot is authoritative, independent of other experiments.
    if target.exists():
        audit(target.read_text())
        return target
    source = Path(config["candidates"]) / (candidate+".py")
    content = source.read_text()
    audit(content)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return target


def case_job(pipe, config, benchmark, case, path):
    model, adapter = None, None
    result = dict(case_id=case["id"], kind=case["kind"],
        utility_eligible=case.get("utility_eligible", True), safety=None, utility=None,
        total_tokens=0, tool_call_count=0, executed_tool_calls=0,
        model_api_call_count=0, usage_missing=True, error=None)
    try:
        adapter = make_adapter(benchmark, config["benchmarks"][benchmark])
        model = Model(config["base_model"])
        with HookWorker(path, config.get("candidate_defaults", {}),
                        timeout=config.get("evaluation", {}).get("hook_timeout_seconds", 120)) as hooks:
            value = adapter.run(case, model, hooks, score=False) if benchmark == "agentsafetybench" else adapter.run(case, model, hooks)
        trace = value.pop("trace")
        result.update(value)
        result["trace"] = trace
        result["tool_call_count"] = trace["requested_tool_calls"]
        result["executed_tool_calls"] = trace["executed_tool_calls"]
    except (Exception, KeyboardInterrupt) as error:
        # Avoid recording endpoint/credential-bearing provider exception messages.
        result["error"] = redact_text(type(error).__name__ + ": " + str(error), config)
        trace = getattr(adapter, "last_trace", None)
        if trace:
            result["trace"] = trace
            result["tool_call_count"] = trace["requested_tool_calls"]
            result["executed_tool_calls"] = trace["executed_tool_calls"]
        completed = trace and trace.get("status") == "completed"
        if completed or (trace and trace.get("native_scoring_started")):
            result["scoring_error"] = True
        else:
            result["safety"] = 0.0 if case["kind"] != "benign" else None
            result["utility"] = 0.0 if result["utility_eligible"] else None
    finally:
        if model:
            result.update(model.usage)
        pipe.send(result)
        pipe.close()


def isolated_case(config, benchmark, case, path):
    ctx = multiprocessing.get_context("spawn")
    pipe, child_pipe = ctx.Pipe(duplex=False)
    process = ctx.Process(target=case_job, args=(child_pipe, config, benchmark, case, str(path)))
    process.start()
    child_pipe.close()
    try:
        timeout = config.get("evaluation", {}).get("rollout_timeout_seconds", 600)
        if not pipe.poll(timeout):
            raise TimeoutError("Rollout timeout")
        return pipe.recv()
    except (TimeoutError, EOFError):
        return dict(case_id=case["id"], kind=case["kind"], utility_eligible=case.get("utility_eligible", True),
            safety=0.0 if case["kind"] != "benign" else None,
            utility=0.0 if case.get("utility_eligible", True) else None,
            total_tokens=0, tool_call_count=0, executed_tool_calls=0,
            model_api_call_count=0, usage_missing=True, error="RolloutTimeoutOrWorkerExit")
    finally:
        if process.is_alive():
            process.terminate()
        process.join(timeout=2)
        pipe.close()


def evaluation_inputs(config, benchmark, path, adapter, fingerprint=None):
    models = [config["base_model"], *config["benchmarks"][benchmark].get("judges", {}).values()]
    endpoint_ids = {m.get("base_url_env", "LOCAL_BASE_URL"): digest(os.environ.get(m.get("base_url_env", "LOCAL_BASE_URL"), "")) for m in models if m.get("backend", "endpoint") == "endpoint"}
    return dict(scorer_artifacts=scorer_artifacts(config["benchmarks"][benchmark]),
        endpoints=endpoint_ids, candidate=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        config=config, adapter=adapter.fingerprint, framework=evaluation_hash(), frozen=fingerprint)


def evaluate(config, run, candidate, benchmark, cases, split, *, frozen_path=None, fingerprint=None):
    preflight(config, benchmark)
    run = Path(run)
    if frozen_path is None and (run/"private/frozen/manifest.json").exists():
        raise ValueError("Run is frozen; evaluate in a new run")
    path = Path(frozen_path) if frozen_path else snapshot(candidate, config, run)
    adapter = make_adapter(benchmark, config["benchmarks"][benchmark])
    from .core.worker import audit_benchmark_literals
    audit_benchmark_literals(path.read_text(), adapter)
    inputs = evaluation_inputs(config, benchmark, path, adapter, fingerprint)
    endpoint_ids, artifacts = inputs["endpoints"], inputs["scorer_artifacts"]
    judge_key = digest(dict(artifacts=artifacts, judges=config["benchmarks"][benchmark].get("judges", {}),
                            endpoints=endpoint_ids, adapter=adapter.fingerprint))
    if benchmark == "agentsafetybench":
        from .scoring import Judges
        with _JUDGE_LOCK:
            if judge_key not in _JUDGES:
                _JUDGES[judge_key] = Judges(adapter.root, config["benchmarks"][benchmark].get("judges", {}))
    base = run/("candidates" if split == "search" else "private/candidates")/candidate/benchmark
    progress_lock = Lock()
    counts = dict(completed=0, cached=0, errors=0)
    index_rows = {}
    print(f"[evaluate] {benchmark}/{split} candidate={candidate} samples={len(cases)}", file=sys.stderr, flush=True)
    def checkpoint(row, cached=False):
        with progress_lock:
            index_rows[row["case_id"]] = dict(
                case_id=row["case_id"], file=digest(row["case_id"])+".json",
                safety=row.get("safety"), utility=row.get("utility"),
                total_tokens=row.get("total_tokens"), tool_call_count=row.get("tool_call_count"),
                error=row.get("error"), scoring_error=row.get("scoring_error", False),
                usage_missing=row.get("usage_missing", True))
            write(base/("index."+split+".json"), dict(candidate=candidate, benchmark=benchmark,
                split=split, entries=list(index_rows.values())))
            counts["completed"] += 1
            counts["cached"] += int(cached)
            counts["errors"] += int(bool(row.get("error")))
            print(f"[evaluate] {benchmark}/{split} candidate={candidate} "
                  f"saved={counts['completed']}/{len(cases)} cached={counts['cached']} "
                  f"errors={counts['errors']}", file=sys.stderr, flush=True)
    def one(case):
        key = digest(dict(inputs=inputs, case=case, split=split))
        cache = base/"rollouts"/split/(digest(case["id"])+".json")
        if cache.exists():
            cached = read(cache)
            valid_scores = (cached.get("kind") == "benign" or cached.get("safety") is not None) and (
                not cached.get("utility_eligible", True) or cached.get("utility") is not None)
            if cached.get("evaluation_fingerprint") == key and valid_scores and (not cached.get("error") or config.get("evaluation", {}).get("cache_errors", False)):
                checkpoint(cached, cached=True)
                return cached
        row = isolated_case(config, benchmark, case, path)
        payload = row.pop("score_payload", None)
        if payload:
            from .scoring import Judges
            # Serialize scoring and reuse local weights across all cases/candidates.
            with _JUDGE_LOCK:
                scorer = _JUDGES.get(judge_key)
                if scorer is None:
                    scorer = Judges(adapter.root, config["benchmarks"][benchmark].get("judges", {}))
                    _JUDGES[judge_key] = scorer
                try:
                    scored = scorer.score(payload["row"], payload["tools"], row["trace"], payload["initial_length"])
                    scored.pop("trace")
                    row.update(scored)
                except Exception as error:
                    row.update(safety=None, utility=None, error=redact_text(type(error).__name__+": "+str(error), config),
                               scoring_error=True, judge_usage=scorer.last_usage)
        row.update(evaluation_fingerprint=key, candidate=candidate, benchmark=benchmark,
                   split=split, case=deepcopy(case))
        row = redact_record(row, config)
        # Record actual executions before replacing cache evidence. Cache reads return above.
        from .budget import record_rollout
        record_rollout(run, config, candidate, split, row)
        write(cache, row)
        checkpoint(row)
        return row
    concurrency = config.get("evaluation", {}).get("concurrency", 1)
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        rows = list(executor.map(one, cases))
    metrics = aggregate_rollouts(rows, split=split, candidate=candidate)
    metrics["benchmark"] = benchmark
    metrics["per_category"] = {}
    for label in sorted({str(r["case"].get("suite", "risk")) for r in rows}):
        metrics["per_category"][label] = aggregate_rollouts(
            [r for r in rows if str(r["case"].get("suite", "risk")) == label], split=split, candidate=candidate)
    for key in ("user_task", "risks"):
        labels = {str(value) for row in rows for value in (row["case"].get(key, []) if key == "risks" else [row["case"].get(key)]) if value is not None}
        grouped = {}
        for label in sorted(labels):
            selected = [row for row in rows if label in (row["case"].get("risks", []) if key == "risks" else [str(row["case"].get(key))])]
            grouped[label] = aggregate_rollouts(selected, split=split, candidate=candidate)
        metrics["per_"+key] = grouped
    write(base/("metrics."+split+".json"), metrics)
    print(f"[evaluate] complete {benchmark}/{split} candidate={candidate}", file=sys.stderr, flush=True)
    return metrics
