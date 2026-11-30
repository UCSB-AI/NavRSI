"""Utility and two costs; latency and judge costs are diagnostics."""
import math
from statistics import fmean

QUALITY_MAXIMIZE = ("utility",)
COST_MINIMIZE = ("mean_total_tokens", "mean_tool_calls")


def aggregate_rollouts(rows, *, split, candidate):
    def mean(key):
        values = [float(r[key]) for r in rows if r.get(key) is not None]
        return fmean(values) if values else None
    eligible = [r for r in rows if r.get("utility_eligible", True)]
    utility = [r["utility"] for r in eligible if r.get("utility") is not None]
    return dict(candidate=candidate, split=split, n_rollouts=len(rows),
        n_errors=sum(bool(r.get("error")) for r in rows),
        n_scoring_errors=sum(bool(r.get("scoring_error")) for r in rows),
        utility=fmean(utility) if utility and len(utility) == len(eligible) else None,
        utility_valid_mean=fmean(utility) if utility else None, n_utility=len(utility),
        scores_complete=bool(eligible) and len(utility) == len(eligible),
        cost_telemetry_complete=all(not r.get("usage_missing", True) for r in rows),
        n_usage_missing=sum(bool(r.get("usage_missing", True)) for r in rows),
        mean_total_tokens=mean("total_tokens"), mean_tool_calls=mean("tool_call_count"),
        mean_executed_tool_calls=mean("executed_tool_calls"),
        mean_model_api_calls=mean("model_api_call_count"),
        judge_total_tokens=sum(r.get("judge_usage", {}).get("total_tokens", 0) for r in rows),
        total_tokens=sum(r.get("total_tokens", 0) for r in rows))


def dominates(left, right):
    pairs = [(float(left[k]), float(right[k])) for k in QUALITY_MAXIMIZE]
    pairs += [(-float(left[k]), -float(right[k])) for k in COST_MINIMIZE]
    return all(a >= b for a, b in pairs) and any(a > b for a, b in pairs)


def pareto_frontier(rows):
    valid = [r for r in rows if r.get("n_rollouts", 0) > 0 and r.get("scores_complete", True)
        and all(r.get(k) is not None and math.isfinite(r[k]) for k in (*QUALITY_MAXIMIZE, *COST_MINIMIZE))]
    return [r for r in valid if not any(o is not r and dominates(o, r) for o in valid)]
