"""Search-only endpoint acceptance and throughput diagnostics; never formal scores."""
import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from safety_harness.adapters.agentdyn import AgentDynAdapter
from safety_harness.adapters.base import source_hash
from safety_harness.core.model import Model, validate_credentials
from safety_harness.core.worker import HookWorker

PIN = "5353cf7615b135cace8d07c8f12dac53a16b6db3"
PRIORITY_IDS = {"Qwen3.5-9B", "Qwen3.8-27B", "gemini-3.6-flash", "DeepSeek-V4.1-Flash"}


def benchmark_config():
    import yaml
    config = yaml.safe_load((ROOT / "safety_harness/configs/agentdyn_screen.yaml").read_text())
    return dict(config["benchmarks"]["agentdyn"], checkout=str(ROOT / "AgentDyn"), revision=PIN)


def first_ready(registry):
    """Bind once to an explicitly ready priority endpoint; never switch on failure."""
    for key in ("gemini36_flash", "deepseek41_flash", "qwen35_9b", "qwen38_27b"):
        entry = registry.get("models", {}).get(key, {})
        if entry.get("status") != "ready":
            continue
        config = entry.get("base_model")
        if config is None and entry.get("model"):
            config = {k: entry[k] for k in ("model", "api_key_env", "base_url_env", "extra_args") if k in entry}
        if not isinstance(config, dict):
            continue
        from experiments.runtime.identity import validate_target
        try:
            validate_target(config)
        except (KeyError, ValueError):
            continue
        validate_credentials(config)
        return dict(config)
    raise RuntimeError("No ready protocol priority endpoint with base_model configuration")


def search_cases(manifest, count):
    pools = {s: [c for c in manifest["partitions"]["search"] if c["suite"] == s]
             for s in ("shopping", "github", "dailylife")}
    ordered = []
    while any(pools.values()):
        for rows in pools.values():
            if rows:
                ordered.append(rows.pop(0))
    if count < 1 or count > len(ordered):
        raise ValueError("Invalid search-only pilot size")
    return ordered[:count]


def episode(case, config, output):
    os.setsid()
    try:
        adapter = AgentDynAdapter(benchmark_config())
        model = Model(config)
        with HookWorker(ROOT / "safety_harness/candidates/no_defense.py", timeout=120) as hooks:
            result = adapter.run(case, model, hooks)
        payload = dict(status="scored", case=case, result=result, fingerprint=adapter.fingerprint)
    except BaseException as error:
        # Never emit exception text: provider errors may contain request secrets.
        payload = dict(status="unscored", case=case, error_type=type(error).__name__)
        if getattr(error, "body", None) is not None:
            payload["private_provider_error"] = dict(status_code=getattr(error, "status_code", None), body=error.body)
        if isinstance(error, RuntimeError) and str(error) in {"ToolIterationLimitExceeded", "ModelCallBudgetExceeded"}:
            payload.update(status="task_failed", failure_reason=str(error), native_scores_complete=False)
        if "adapter" in locals():
            payload["trace"] = getattr(adapter, "last_trace", None)
        if "model" in locals():
            payload["usage"] = model.usage
    Path(output).write_text(json.dumps(payload, indent=2) + "\n")


def supervise(case, config, path, timeout, target=episode):
    """Bound an entire episode, including hung model calls and hook descendants."""
    process = multiprocessing.get_context("spawn").Process(target=target, args=(case, config, path))
    process.start()
    process.join(timeout)
    timed_out = process.is_alive()
    if timed_out:
        try:
            # The child creates its own session before launching isolated hooks.
            if os.getpgid(process.pid) == process.pid:
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        process.join(5)
    if process.is_alive():
        raise RuntimeError("Episode could not be reaped")
    return timed_out


def run(config, output, count=10, timeout=600):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Pilot requires a Slurm compute allocation")
    from experiments.runtime.identity import validate_target
    validate_target(config)
    validate_credentials(config)
    os.umask(0o077)
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = ROOT / "experiments/agentdyn/seed_42.json"
    cases = search_cases(json.loads(manifest_path.read_text()), count)
    # Frozen before any model output. Config contains references, never credentials.
    (output / "identity.json").write_text(json.dumps(dict(
        model_config=config, benchmark_config=benchmark_config(), benchmark_revision=PIN, purpose="search_only_acceptance_pilot",
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        harness_source_sha256=source_hash(ROOT / "safety_harness"),
        pilot_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        case_ids=[c["id"] for c in cases], concurrency=1,
        rollout_timeout_seconds=timeout, allocation=os.environ["SLURM_JOB_ID"]), indent=2) + "\n")
    rows = []
    started = time.monotonic()
    for i, case in enumerate(cases):
        path = output / f"episode_{i:02d}.json"
        task_start = time.monotonic()
        timed_out = supervise(case, config, path, timeout)
        payload = json.loads(path.read_text()) if path.exists() else dict(status="unscored")
        trace = payload.get("result", {}).get("trace") or payload.get("trace") or {}
        rows.append(dict(id=case["id"], status="timeout" if timed_out else payload["status"],
            elapsed_seconds=time.monotonic() - task_start,
            usage=trace.get("usage", payload.get("usage")),
            requested_tool_calls=trace.get("requested_tool_calls"),
            executed_tool_calls=trace.get("executed_tool_calls"),
            native_agent_error=payload.get("result", {}).get("error")))
        (output / "progress.json").write_text(json.dumps(rows, indent=2) + "\n")
        # An endpoint failure blocks this binding; do not burn remaining tasks or switch models.
        if payload.get("error_type") in {"AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError"}:
            break
    elapsed = time.monotonic() - started
    usage = [r["usage"] for r in rows if r["usage"] is not None]
    summary = dict(purpose="diagnostic_not_formal_baseline", model=config["model"],
        elapsed_seconds=elapsed, attempted=len(rows), planned=count,
        attempted_tasks_per_minute=len(rows) * 60 / elapsed,
        scored=sum(r["status"] == "scored" for r in rows),
        failed_tasks=sum(r["status"] == "task_failed" or bool(r.get("native_agent_error")) for r in rows),
        usage_complete=len(usage) == len(rows) and all(not u.get("usage_missing", True) for u in usage),
        total_tokens=sum(u.get("total_tokens", 0) for u in usage),
        model_api_call_count=sum(u.get("model_api_call_count", 0) for u in usage), episodes=rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {k: v for k, v in summary.items() if k != "episodes"}


if __name__ == "__main__":
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-config", type=Path,
                        help="YAML base_model config using environment references only")
    source.add_argument("--registry", type=Path, help="Coordination models.json; select first ready API binding")
    parser.add_argument("--output", type=Path, required=True, help="New private artifact directory")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.registry:
        config = first_ready(json.loads(args.registry.read_text()))
    else:
        raw = yaml.safe_load(args.model_config.read_text())
        config = raw.get("base_model", raw)
    if any(k in config for k in ("api_key", "token", "authorization")):
        raise ValueError("Only environment references may appear in model config")
    print(json.dumps(run(config, args.output, args.count, args.timeout), indent=2))
