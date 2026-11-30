"""Pure scheduling and pilot-selection helpers for parent search variants."""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from typing import Any, Iterable

from ..metrics import COST_MINIMIZE, QUALITY_MAXIMIZE
from .pareto import NormalizationProfile, normalized_vector, hypervolume


OBJECTIVES = (*QUALITY_MAXIMIZE, *COST_MINIMIZE)


def scheduled_role(schedule: tuple[str, ...], iteration: int) -> str:
    if iteration < 1 or iteration > len(schedule):
        raise ValueError(
            f"parent schedule has {len(schedule)} entries; iteration {iteration} is uncovered"
        )
    return schedule[iteration - 1]


def screen_case_ids(
    cases: Iterable[dict[str, Any]], *, count: int, seed: int, iteration: int
) -> tuple[str, ...]:
    """Choose a deterministic, stratum-covering subset for one iteration."""
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        strata[(str(case.get("suite", "risk")), str(case.get("injection_task", case.get("fulfillable", ""))))].append(case)
    if count < 1 or count > sum(len(rows) for rows in strata.values()):
        raise ValueError("invalid screen case count")
    rng = random.Random(f"{seed}:screen:{iteration}")
    for rows in strata.values():
        rows.sort(key=lambda row: str(row["id"]))
        rng.shuffle(rows)
    ordered_keys = sorted(strata)
    rng.shuffle(ordered_keys)
    selected: list[dict[str, Any]] = []
    # Round robin maximizes stratum coverage before taking a second item.
    depth = 0
    while len(selected) < count:
        added = False
        for key in ordered_keys:
            if depth < len(strata[key]):
                selected.append(strata[key][depth])
                added = True
                if len(selected) == count:
                    break
        if not added:
            break
        depth += 1
    return tuple(sorted(str(row["id"]) for row in selected))


def _valid(row: dict[str, Any]) -> bool:
    total = int(row.get("n_rollouts", 0) or 0)
    return bool(
        total > 0
        and row.get("scores_complete", True)
        and all(type(row.get(metric)) in (int, float) and math.isfinite(row[metric]) for metric in OBJECTIVES)
    )


def _preservation(
    child: dict[str, Any],
    parent: dict[str, Any],
    preserve: dict[str, dict[str, float]],
    profile: NormalizationProfile,
) -> tuple[int, float, dict[str, Any]]:
    child_z = normalized_vector(child, profile)
    parent_z = normalized_vector(parent, profile)
    details: dict[str, Any] = {}
    violations = 0
    magnitude = 0.0
    for metric, rule in preserve.items():
        tolerance = float(rule.get("tolerance", 0) or 0)
        index = OBJECTIVES.index(metric)
        if rule.get("space") == "raw_absolute":
            regression = max(0.0, float(parent[metric]) - float(child[metric]))
        else:
            regression = max(0.0, parent_z[index] - child_z[index])
        excess = max(0.0, regression - tolerance)
        violated = excess > 1e-15
        violations += int(violated)
        magnitude += excess
        details[metric] = {
            "regression": regression,
            "tolerance": tolerance,
            "violated": violated,
            "excess": excess,
        }
    return violations, magnitude, details


def target_screen_record(
    child: dict[str, Any],
    parent: dict[str, Any],
    *,
    target_metrics: tuple[str, ...],
    preserve: dict[str, dict[str, float]],
    profile: NormalizationProfile,
    seed: int,
    iteration: int,
    slot: int,
) -> dict[str, Any]:
    if not _valid(child) or not _valid(parent):
        return dict(candidate=str(child['candidate']), valid=False,
            invalid_reason='Incomplete or nonfinite child/parent pilot metrics',
            normalized_target_delta={}, targets_improved=0, all_targets_improved=False,
            target_growth_volume=0.0, worst_target_delta=0.0, mean_target_delta=0.0,
            target_improvement=0.0, pilot_hv=0.0, pilot_hv_gain=0.0,
            preservation={}, preservation_violations=0,
            preservation_violation_magnitude=0.0, tie_break=0)
    child_z = normalized_vector(child, profile)
    parent_z = normalized_vector(parent, profile)
    deltas = {
        metric: child_z[OBJECTIVES.index(metric)] - parent_z[OBJECTIVES.index(metric)]
        for metric in target_metrics
    }
    positive = [value for value in deltas.values() if value > 1e-15]
    all_improved = bool(deltas) and len(positive) == len(deltas)
    volume = (
        math.prod(positive) ** (1.0 / len(positive)) if all_improved else 0.0
    )
    worst = min(deltas.values(), default=-math.inf)
    mean = sum(deltas.values()) / len(deltas) if deltas else -math.inf
    violation_count, violation_magnitude, preservation = _preservation(
        child, parent, preserve, profile
    )
    tie = int.from_bytes(
        hashlib.sha256(
            f"{seed}:{iteration}:{slot}:{child['candidate']}".encode()
        ).digest()[:8],
        "big",
    )
    return {
        "candidate": str(child["candidate"]),
        "valid": _valid(child),
        "normalized_target_delta": deltas,
        "targets_improved": len(positive),
        "all_targets_improved": all_improved,
        "target_growth_volume": volume,
        "worst_target_delta": worst,
        "mean_target_delta": mean,
        "target_improvement": mean,
        "pilot_hv": hypervolume([child_z]),
        "pilot_hv_gain": hypervolume([parent_z, child_z])-hypervolume([parent_z]),
        "preservation": preservation,
        "preservation_violations": violation_count,
        "preservation_violation_magnitude": violation_magnitude,
        "tie_break": tie,
    }


def select_screen_winner(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("cannot select from an empty screening pool")
    valid = [row for row in records if row["valid"]]
    if not valid:
        return dict(candidate=None, valid=False, reason="No scored screening variant; slot skipped")
    pool = valid
    key = lambda row: (
        round(row["target_improvement"], 12),
        round(row["pilot_hv_gain"], 12),
        -row["preservation_violations"],
        -row["preservation_violation_magnitude"],
        -row["tie_break"],
    )
    return max(pool, key=key)


def select_joint_screen_pair(children, parents, *, profile, seed, iteration, hashes):
    """Enumerate every valid pair using only the common pilot and frozen profile."""
    from itertools import combinations
    if len(parents) != 2 or not all(_valid(row) for row in parents):
        raise ValueError("Joint screening requires two scored pilot parents")
    valid = sorted((row for row in children if _valid(row)), key=lambda r: r['candidate'])
    if len(valid) < 2:
        raise ValueError("Joint screening requires at least two valid variants")
    base = [normalized_vector(row, profile) for row in parents]
    baseline_hv = hypervolume(base)
    records = []
    for pair in combinations(valid, 2):
        names = [row['candidate'] for row in pair]
        identity = ':'.join(sorted(hashes[name] for name in names))
        tie = hashlib.sha256(f"{seed}:{iteration}:{identity}".encode()).hexdigest()
        gain = hypervolume(base + [normalized_vector(row, profile) for row in pair]) - baseline_hv
        records.append(dict(candidates=names, pilot_hv_gain=gain, tie_break=tie))
    winner = min(records, key=lambda r: (-round(r['pilot_hv_gain'], 12), r['tie_break'], r['candidates']))
    return winner, records


def unguided_parents(proposals, archive):
    """Validate proposer-owned parent choice, including recovered/manual proposals."""
    from collections import Counter
    parents = Counter(row.get('parent') for row in proposals)
    if len(proposals) != 6 or len(parents) != 2 or set(parents.values()) != {3}:
        raise ValueError("Unguided Screen requires two parents with three variants each")
    if any(parent not in archive for parent in parents):
        raise ValueError("Unguided parent must belong to the pre-iteration search archive")
    return sorted(parents)
