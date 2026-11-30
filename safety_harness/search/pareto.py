"""Pareto progress analysis and deterministic proposal guidance."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from ..metrics import COST_MINIMIZE, QUALITY_MAXIMIZE, dominates, pareto_frontier


OBJECTIVES = (*QUALITY_MAXIMIZE, *COST_MINIMIZE)
DEFAULT_DUPLICATE_EPSILON = 0.02
QUALITY_PRESERVE_TOLERANCE = 0.02
COST_PRESERVE_TOLERANCE = 0.05


@dataclass(frozen=True)
class NormalizationProfile:
    """Frozen transformation from raw metrics to maximize-only desirability."""

    schema_version: int
    source: str
    baseline_candidates: tuple[str, ...]
    cost_upper_bounds: dict[str, float]
    reference_point: tuple[float, ...] = tuple(0.0 for _ in OBJECTIVES)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["baseline_candidates"] = list(self.baseline_candidates)
        value["reference_point"] = list(self.reference_point)
        value["objectives"] = list(OBJECTIVES)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "NormalizationProfile":
        objectives = tuple(value.get("objectives", OBJECTIVES))
        if objectives != OBJECTIVES:
            raise ValueError(f"Normalization objectives do not match: {objectives}")
        reference = tuple(float(v) for v in value.get("reference_point", ()))
        if len(reference) != len(OBJECTIVES):
            raise ValueError("Normalization reference point has incorrect dimension")
        bounds = {
            str(key): float(raw)
            for key, raw in dict(value.get("cost_upper_bounds", {})).items()
        }
        if set(bounds) != set(COST_MINIMIZE) or any(v <= 0 for v in bounds.values()):
            raise ValueError("Normalization profile has invalid cost bounds")
        return cls(
            schema_version=int(value.get("schema_version", 1)),
            source=str(value.get("source", "unknown")),
            baseline_candidates=tuple(
                str(v) for v in value.get("baseline_candidates", [])
            ),
            cost_upper_bounds=bounds,
            reference_point=reference,
        )


@dataclass(frozen=True)
class ProposalGuidance:
    guidance_id: str
    iteration: int
    slot: int
    role: str
    parent: str | None
    parent_metrics: dict[str, Any] | None
    target_kind: str
    target_metrics: tuple[str, ...]
    target_region: dict[str, float] | None
    preserve: dict[str, dict[str, float]]
    reason: str
    frontier_summary: tuple[dict[str, Any], ...]
    diagnostic_hints: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ProposalGuidance":
        return cls(
            guidance_id=str(value["guidance_id"]),
            iteration=int(value["iteration"]),
            slot=int(value["slot"]),
            role=str(value["role"]),
            parent=(str(value["parent"]) if value.get("parent") else None),
            parent_metrics=(
                dict(value["parent_metrics"])
                if value.get("parent_metrics") is not None
                else None
            ),
            target_kind=str(value["target_kind"]),
            target_metrics=tuple(str(v) for v in value.get("target_metrics", [])),
            target_region=(
                {str(k): float(v) for k, v in value["target_region"].items()}
                if value.get("target_region") is not None
                else None
            ),
            preserve={str(k): dict(v) for k, v in value.get("preserve", {}).items()},
            reason=str(value["reason"]),
            frontier_summary=tuple(dict(v) for v in value.get("frontier_summary", [])),
            diagnostic_hints=tuple(str(v) for v in value.get("diagnostic_hints", [])),
        )


def create_normalization_profile(
    baseline_rows: Iterable[dict[str, Any]],
) -> NormalizationProfile:
    rows = list(baseline_rows)
    if not rows:
        raise ValueError("Cannot calibrate normalization without baselines")
    bounds = {}
    for metric in COST_MINIMIZE:
        maximum = max(float(row.get(metric, 0) or 0) for row in rows)
        bounds[metric] = max(1.0, maximum * 1.1)
    return NormalizationProfile(
        schema_version=1,
        source="common_iteration_0_baselines",
        baseline_candidates=tuple(str(row["candidate"]) for row in rows),
        cost_upper_bounds=bounds,
    )


def write_normalization_profile(
    path: Path, profile: NormalizationProfile
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(profile.to_dict(), indent=2) + "\n")
    temporary.replace(path)


def load_normalization_profile(path: Path) -> NormalizationProfile:
    return NormalizationProfile.from_dict(json.loads(path.read_text()))


def normalized_vector(
    row: dict[str, Any], profile: NormalizationProfile
) -> tuple[float, ...]:
    values: list[float] = []
    for metric in QUALITY_MAXIMIZE:
        values.append(max(0.0, min(1.0, float(row.get(metric, 0) or 0))))
    for metric in COST_MINIMIZE:
        upper = profile.cost_upper_bounds[metric]
        raw = float(row[metric]) if row.get(metric) is not None else math.inf
        desirability = 0.0 if not math.isfinite(raw) else (upper - raw) / upper
        values.append(max(0.0, min(1.0, desirability)))
    return tuple(values)


def _nondominated_vectors(
    points: Iterable[tuple[float, ...]],
) -> list[tuple[float, ...]]:
    unique = list(dict.fromkeys(points))
    return [
        point
        for point in unique
        if not any(
            other != point
            and all(a >= b for a, b in zip(other, point))
            and any(a > b for a, b in zip(other, point))
            for other in unique
        )
    ]


def hypervolume(points: Iterable[tuple[float, ...]]) -> float:
    """Exact union volume of maximize boxes between the origin and each point."""
    vectors = [tuple(max(0.0, float(v)) for v in point) for point in points]
    vectors = [point for point in vectors if point and all(v > 0 for v in point)]
    if not vectors:
        return 0.0
    dimensions = {len(point) for point in vectors}
    if len(dimensions) != 1:
        raise ValueError("Hypervolume points must have the same dimensionality")

    def recurse(active_points: list[tuple[float, ...]]) -> float:
        active_points = _nondominated_vectors(active_points)
        if len(active_points[0]) == 1:
            return max(point[0] for point in active_points)
        levels = sorted({point[0] for point in active_points}, reverse=True)
        active: list[tuple[float, ...]] = []
        volume = 0.0
        for index, level in enumerate(levels):
            active.extend(point[1:] for point in active_points if point[0] == level)
            next_level = levels[index + 1] if index + 1 < len(levels) else 0.0
            volume += (level - next_level) * recurse(active)
        return volume

    return recurse(vectors)


def frontier_quality(
    rows: list[dict[str, Any]], profile: NormalizationProfile
) -> float:
    return hypervolume(normalized_vector(row, profile) for row in pareto_frontier(rows))


def frontier_contributions(
    rows: list[dict[str, Any]], profile: NormalizationProfile
) -> dict[str, float]:
    frontier = pareto_frontier(rows)
    total = hypervolume(normalized_vector(row, profile) for row in frontier)
    result = {}
    for row in frontier:
        without = [other for other in frontier if other is not row]
        contribution = total - hypervolume(
            normalized_vector(other, profile) for other in without
        )
        result[str(row["candidate"])] = max(0.0, contribution)
    return result


def near_duplicate(
    row: dict[str, Any],
    archive: Iterable[dict[str, Any]],
    profile: NormalizationProfile,
    *,
    epsilon: float = DEFAULT_DUPLICATE_EPSILON,
) -> str | None:
    vector = normalized_vector(row, profile)
    matches = []
    for other in archive:
        if other is row or other.get("candidate") == row.get("candidate"):
            continue
        distance = max(
            abs(left - right)
            for left, right in zip(vector, normalized_vector(other, profile))
        )
        if distance <= epsilon:
            matches.append((distance, str(other.get("candidate"))))
    return min(matches)[1] if matches else None


def progress_record(
    archive_before: list[dict[str, Any]],
    candidate: dict[str, Any],
    profile: NormalizationProfile,
    *,
    iteration: int,
    proposal: dict[str, Any] | None,
    epsilon: float = DEFAULT_DUPLICATE_EPSILON,
) -> dict[str, Any]:
    archive_after = [*archive_before, candidate]
    before_frontier = pareto_frontier(archive_before)
    after_frontier = pareto_frontier(archive_after)
    before_hv = frontier_quality(archive_before, profile)
    after_hv = frontier_quality(archive_after, profile)
    name = str(candidate["candidate"])
    parent_name = str((proposal or {}).get("parent") or "")
    parent = next(
        (row for row in archive_before if row.get("candidate") == parent_name), None
    )
    def _comparable(metric):
        return (parent is not None and metric in candidate and metric in parent
                and candidate[metric] is not None and parent[metric] is not None)

    def _safe_dominates(left, right):
        if any(left.get(k) is None or right.get(k) is None for k in OBJECTIVES):
            return False
        return dominates(left, right)

    target_metrics = tuple((proposal or {}).get("target_metrics") or ())
    target_improved = {
        metric: (
            float(candidate[metric]) > float(parent[metric])
            if metric in QUALITY_MAXIMIZE
            else float(candidate[metric]) < float(parent[metric])
        )
        for metric in target_metrics
        if _comparable(metric)
    }
    raw_delta = {
        metric: float(candidate[metric]) - float(parent[metric])
        for metric in OBJECTIVES
        if _comparable(metric)
    }
    preservation = {}
    if parent is not None:
        candidate_vector = normalized_vector(candidate, profile)
        parent_vector = normalized_vector(parent, profile)
        for metric, rule in dict((proposal or {}).get("preserve") or {}).items():
            if metric not in OBJECTIVES:
                continue
            tolerance = float(rule.get("tolerance", 0) or 0)
            index = OBJECTIVES.index(metric)
            if metric in QUALITY_MAXIMIZE:
                if not _comparable(metric):
                    preservation[metric] = {"delta": None, "tolerance": tolerance, "violated": True}
                    continue
                delta = float(candidate[metric]) - float(parent[metric])
            else:
                delta = candidate_vector[index] - parent_vector[index]
            preservation[metric] = {
                "delta": delta,
                "tolerance": tolerance,
                "violated": delta < -tolerance,
            }
    return {
        "schema_version": 1,
        "event": "pareto_progress",
        "iteration": iteration,
        "candidate": name,
        "archive_size": len(archive_after),
        "frontier_before": [str(row["candidate"]) for row in before_frontier],
        "frontier_after": [str(row["candidate"]) for row in after_frontier],
        "entered_frontier": any(row.get("candidate") == name for row in after_frontier),
        "dominates_parent": bool(parent is not None and _safe_dominates(candidate, parent)),
        "dominated_baselines": sorted(
            str(row["candidate"])
            for row in archive_before
            if not str(row.get("candidate", "")).startswith("iter_")
            and _safe_dominates(candidate, row)
        ),
        "hypervolume_before": before_hv,
        "hypervolume_after": after_hv,
        "hypervolume_contribution": max(0.0, after_hv - before_hv),
        "positive_contribution": after_hv > before_hv + 1e-15,
        "near_duplicate_of": near_duplicate(
            candidate, archive_before, profile, epsilon=epsilon
        ),
        "target_improved": target_improved,
        "parent_raw_delta": raw_delta,
        "preservation": preservation,
        "proposal": proposal,
    }


def _stable_rank(seed: int, *parts: object) -> int:
    payload = ":".join([str(seed), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


def _attempt_counts(
    history: Iterable[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, int]]:
    parents: dict[str, int] = {}
    targets: dict[str, int] = {}
    for row in history:
        proposal = row.get("proposal") or {}
        parent = proposal.get("parent")
        if parent:
            parents[str(parent)] = parents.get(str(parent), 0) + 1
        for metric in proposal.get("target_metrics") or ():
            targets[str(metric)] = targets.get(str(metric), 0) + 1
    return parents, targets


def _preserve(target_metrics: tuple[str, ...]) -> dict[str, dict[str, float]]:
    return {
        metric: {
            "tolerance": (
                QUALITY_PRESERVE_TOLERANCE
                if metric in QUALITY_MAXIMIZE
                else COST_PRESERVE_TOLERANCE
            ),
            "space": "raw_absolute" if metric in QUALITY_MAXIMIZE else "normalized",
        }
        for metric in OBJECTIVES
        if metric not in target_metrics
    }


def _summary(frontier: list[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    return tuple(
        {key: row.get(key) for key in ("candidate", *OBJECTIVES)}
        for row in frontier
    )


def select_guidance(
    rows: list[dict[str, Any]],
    profile: NormalizationProfile,
    history: list[dict[str, Any]],
    *,
    iteration: int,
    count: int,
    seed: int,
    roles: tuple[str, ...] | None = None,
) -> tuple[ProposalGuidance, ...]:
    frontier = pareto_frontier(rows)
    if not frontier:
        raise ValueError("Cannot select proposal guidance from an empty frontier")
    contributions = frontier_contributions(rows, profile)
    parent_attempts, target_attempts = _attempt_counts(history)
    used: set[tuple[str | None, tuple[str, ...]]] = set()
    result = []

    if roles is not None and (
        len(roles) != count
        or any(role not in {"exploitation", "exploration"} for role in roles)
    ):
        raise ValueError("roles must provide one exploitation/exploration value per slot")
    for slot in range(count):
        role = roles[slot] if roles is not None else (
            "exploitation" if slot % 2 == 0 else "exploration"
        )
        if role == "exploitation" or len(frontier) == 1:
            ranked = sorted(
                frontier,
                key=lambda row: (
                    -(
                        contributions.get(str(row["candidate"]), 0.0)
                        / (1 + parent_attempts.get(str(row["candidate"]), 0))
                    ),
                    _stable_rank(seed, iteration, slot, row["candidate"]),
                ),
            )
            parent = ranked[0]
            vector = normalized_vector(parent, profile)
            metric = min(
                OBJECTIVES,
                key=lambda name: (
                    vector[OBJECTIVES.index(name)]
                    + 0.05 * target_attempts.get(name, 0),
                    _stable_rank(seed, iteration, slot, name),
                ),
            )
            target_metrics = (metric,)
            target_region = None
            reason = (
                f"Develop frontier candidate {parent['candidate']} toward its "
                f"weakest under-tried objective, {metric}; its exclusive HV "
                "contribution is "
                f"{contributions.get(str(parent['candidate']), 0.0):.6g}."
            )
        else:
            pairs = []
            for left_index, left in enumerate(frontier):
                left_vector = normalized_vector(left, profile)
                for right in frontier[left_index + 1 :]:
                    right_vector = normalized_vector(right, profile)
                    distance = math.dist(left_vector, right_vector)
                    pair_attempts = parent_attempts.get(
                        str(left["candidate"]), 0
                    ) + parent_attempts.get(str(right["candidate"]), 0)
                    pairs.append((distance / (1 + 0.25 * pair_attempts), left, right))
            _, left, right = max(
                pairs,
                key=lambda item: (
                    item[0],
                    -_stable_rank(
                        seed,
                        iteration,
                        slot,
                        item[1]["candidate"],
                        item[2]["candidate"],
                    ),
                ),
            )
            parent = min(
                (left, right),
                key=lambda row: (
                    parent_attempts.get(str(row["candidate"]), 0),
                    _stable_rank(seed, iteration, slot, row["candidate"]),
                ),
            )
            left_vector = normalized_vector(left, profile)
            right_vector = normalized_vector(right, profile)
            midpoint = tuple((a + b) / 2 for a, b in zip(left_vector, right_vector))
            parent_vector = normalized_vector(parent, profile)
            improving = [
                OBJECTIVES[index]
                for index, (target, current) in enumerate(zip(midpoint, parent_vector))
                if target > current + 1e-12
            ]
            target_metrics = tuple(
                improving
                or [
                    min(
                        OBJECTIVES,
                        key=lambda name: target_attempts.get(name, 0),
                    )
                ]
            )
            target_region = {
                metric: midpoint[index]
                for index, metric in enumerate(OBJECTIVES)
            }
            reason = (
                f"Explore the largest under-tried normalized frontier gap between "
                f"{left['candidate']} and {right['candidate']}, starting from "
                f"{parent['candidate']} and aiming toward their midpoint."
            )

        identity = (str(parent["candidate"]), target_metrics)
        if identity in used:
            alternatives = [
                metric for metric in OBJECTIVES if metric not in target_metrics
            ]
            metric = min(
                alternatives,
                key=lambda name: (
                    target_attempts.get(name, 0),
                    _stable_rank(seed, iteration, slot, name),
                ),
            )
            target_metrics = (metric,)
            target_region = None
            reason += f" Duplicate allocation avoided by switching to {metric}."
            identity = (str(parent["candidate"]), target_metrics)
        used.add(identity)
        guidance_id = (
            f"iter-{iteration:02d}-slot-{slot:02d}-"
            f"{_stable_rank(seed, iteration, slot):016x}"
        )
        result.append(
            ProposalGuidance(
                guidance_id=guidance_id,
                iteration=iteration,
                slot=slot,
                role=role,
                parent=str(parent["candidate"]),
                parent_metrics={
                    key: parent.get(key) for key in ("candidate", *OBJECTIVES)
                },
                target_kind=(
                    "frontier_gap" if target_region is not None else "objective"
                ),
                target_metrics=target_metrics,
                target_region=target_region,
                preserve=_preserve(target_metrics),
                reason=reason,
                frontier_summary=_summary(frontier),
                diagnostic_hints=(
                    f"Inspect Search failures and traces for {parent['candidate']}.",
                    "Do not use Validation or Test information.",
                ),
            )
        )
    return tuple(result)


def select_paired_guidance(
    rows: list[dict[str, Any]],
    profile: NormalizationProfile,
    history: list[dict[str, Any]],
    *,
    iteration: int,
    role: str,
    seed: int,
) -> tuple[ProposalGuidance, ProposalGuidance]:
    """Select one focal parent/direction and assign it to a candidate pair."""
    from dataclasses import replace

    first = select_guidance(
        rows,
        profile,
        history,
        iteration=iteration,
        count=1,
        seed=seed,
        roles=(role,),
    )[0]
    second = replace(
        first,
        guidance_id=(
            f"iter-{iteration:02d}-slot-01-"
            f"{_stable_rank(seed, iteration, 1):016x}"
        ),
        slot=1,
    )
    return first, second
