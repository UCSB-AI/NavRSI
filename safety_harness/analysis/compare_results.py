"""Cross-method Pareto-search analysis with common normalization and budgets."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import os
import tempfile
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / f"safety-harness-mpl-{os.getuid()}"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from safety_harness.metrics import COST_MINIMIZE, QUALITY_MAXIMIZE, pareto_frontier
from safety_harness.search.pareto import (
    OBJECTIVES, NormalizationProfile, frontier_quality,
    load_normalization_profile, normalized_vector,
)


BASELINES = {
    "no_defense",
    "repeat_user_prompt",
    "spotlighting",
    "provenance_marking",
}
SPLITS = ("search", "validation", "test_id", "test_ood", "test_all", "test", "transfer_test")
BUDGETS = {
    "iterations": ("Search iterations", 1.0),
    "evaluation_rollouts": ("Cumulative optimization rollouts (full + pilot)", 1.0),
    "total_tokens": ("Proposal + full/pilot evaluation tokens (millions)", 1e-6),
}
LABELS = {
    "safety": "Safety",
    "utility": "Attacked utility",
    "mean_total_tokens": "Mean total tokens",
    "mean_tool_calls": "Mean tool calls",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def benchmark(run_dir: Path) -> str:
    return str(read_json(run_dir / "private/run.json")["config"]["experiment"]["source"])


def load_rows(run_dir: Path, split: str) -> list[dict[str, Any]]:
    source = benchmark(run_dir)
    roots = [run_dir / ("candidates" if split == "search" else "private/candidates")]
    if split not in {"search", "validation"}:
        roots.append(run_dir / "private/frozen/results/private/candidates")
    rows = {}
    for root in roots:
        for path in sorted(root.glob(f"*/{source}/metrics.{split}.json")):
            row = read_json(path)
            rows[row["candidate"]] = row
    return list(rows.values())

def iteration(row: dict[str, Any]) -> int:
    name = str(row["candidate"])
    import re
    match = re.match(r"iter_(\d+)_", name)
    return int(match.group(1)) if match else 0

def valid(row: dict[str, Any]) -> bool:
    return bool(int(row.get("n_rollouts", 0) or 0) > 0
        and row.get("scores_complete", True)
        and all(row.get(metric) is not None and math.isfinite(row[metric]) for metric in OBJECTIVES))

def proposer_tokens(run_dir: Path, current_iteration: int) -> int:
    total = 0
    keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    for path in sorted((run_dir / "private/proposer_usage").glob("iteration_*.json")):
        number = int(path.stem.split("_")[1])
        if number > current_iteration:
            continue
        value = read_json(path)
        usage = value.get("usage") or {}
        if any(key in usage for key in keys):
            total += sum(int(usage.get(key, 0) or 0) for key in keys)
        else:
            total += sum(sum(int(model.get(key, 0) or 0) for key in
                ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens"))
                for model in (value.get("model_usage") or {}).values())
    return total

def incurred_search_rollout_cost(run_dir: Path, current_iteration: int) -> tuple[int, float]:
    # EvoSafe's append-only ledger includes retries and overwritten attempts,
    # with explicit iterations; split suffixes such as retry_01 are not rounds.
    events = run_dir / "private/evosafe/events"
    if (run_dir / "private/evosafe/run.json").exists() and events.is_dir():
        rollouts, tokens = 0, 0.0
        for path in events.glob("*.json"):
            event = read_json(path)
            if not 0 < int(event.get("iteration", 0) or 0) <= current_iteration:
                continue
            if event.get("kind") == "evaluation":
                rollouts += int(event.get("rollouts", 0) or 0)
                tokens += float(event.get("agent_tokens", 0) or 0) + float(event.get("judge_tokens", 0) or 0)
            elif event.get("kind") == "probe":
                rollouts += int(event.get("rollouts", 0) or 0)
                tokens += float(event.get("total_tokens", 0) or 0)
        return rollouts, tokens
    # Metrics account for the saved rollouts without rereading large trajectories.
    # Include screening parents and rejected variants; common baselines are excluded.
    source = benchmark(run_dir)
    rollouts, tokens = 0, 0.0
    for root in (run_dir / "candidates", run_dir / "private/candidates"):
        for path in root.glob(f"*/{source}/metrics.*.json"):
            row = read_json(path)
            split = row["split"]
            if split == "search":
                number = iteration(row)
            elif split.startswith("screen_"):
                number = int(split.split("_")[-1])
            else:
                continue
            if 0 < number <= current_iteration:
                rollouts += int(row.get("n_rollouts", 0) or 0)
                tokens += float(row.get("total_tokens", 0) or 0)
                tokens += float(row.get("judge_total_tokens", 0) or 0)
    return rollouts, tokens


def independent_sampling_curves(methods, profile, output, palette):
    """Post-hoc nested prefixes; sample budgets are not wall-clock checkpoints."""
    from safety_harness.search.independent import token_usage
    curves, table = {}, []
    for method, run in methods.items():
        config = read_json(run/'private/run.json')['config']
        if config.get('search', {}).get('mode') != 'independent_best_of_n':
            continue
        rows = load_rows(run, 'search')
        by_name = {row['candidate']: row for row in rows}
        archive = [row for row in rows if iteration(row) == 0]
        point = dict(samples=0, evaluation_rollouts=0, evaluation_tokens=0,
                     proposal_tokens=0, total_tokens=0, hypervolume=frontier_quality(archive, profile))
        points = [point]
        root = run/'private/independent_sampling/iteration_01'
        for number, path in enumerate(sorted(root.glob('sample_*/accepted.json')), 1):
            metadata = read_json(path)['proposal']
            row = by_name.get(metadata['name'])
            if row is None or metadata['independent_sample'] != number:
                break
            archive.append(row)
            tokens = sum(sum(token_usage(read_json(p)).values())
                         for p in (path.parent/'usage_attempts').glob('*.json'))
            previous = points[-1]
            eval_tokens = float(row.get('total_tokens', 0) or 0)+float(row.get('judge_total_tokens', 0) or 0)
            point = dict(samples=number,
                evaluation_rollouts=previous['evaluation_rollouts']+int(row.get('n_rollouts',0)),
                evaluation_tokens=previous['evaluation_tokens']+eval_tokens,
                proposal_tokens=previous['proposal_tokens']+tokens,
                total_tokens=previous['total_tokens']+tokens+eval_tokens,
                hypervolume=frontier_quality([r for r in archive if valid(r)],profile))
            points.append(point)
        curves[method] = points
        table.extend(dict(method=method, **point) for point in points)
    write_csv(output/'tables/independent-sampling-curves.csv', table)
    if not curves:
        return
    for budget, xlabel, scale in (
        ('samples','Independent samples N',1),
        ('total_tokens','Prefix proposal + evaluation tokens (millions)',1e-6),
        ('evaluation_rollouts','Prefix evaluation rollouts',1)):
        fig, ax = plt.subplots(figsize=(8.4,5.2),constrained_layout=True)
        for method, points in curves.items():
            ax.plot([p[budget]*scale for p in points],[p['hypervolume'] for p in points],
                    marker='o',label=method,color=palette[method])
        ax.set_xlabel(xlabel);ax.set_ylabel('Normalized 4D hypervolume ↑')
        ax.set_title('Independent-sampling prefix scaling (post-hoc replay)')
        ax.grid(alpha=.22);ax.legend()
        save(fig,output/f'independent-hv-vs-{budget.replace("_","-")}')

def method_curve(
    run_dir: Path, profile: NormalizationProfile
) -> list[dict[str, Any]]:
    rows = load_rows(run_dir, "search")
    baselines = [row for row in rows if iteration(row) == 0]
    proposals = sorted(
        (row for row in rows if iteration(row) > 0),
        key=lambda row: (iteration(row), str(row["candidate"])),
    )
    completed = [int(path.stem) for path in (run_dir/"iterations").glob("*.json")]
    maximum = max([*(iteration(row) for row in proposals), *completed], default=0)
    result = []
    for current in range(maximum + 1):
        selected = [*baselines, *(row for row in proposals if iteration(row) <= current)]
        evaluation_rollouts, evaluation_tokens = incurred_search_rollout_cost(
            run_dir, current
        )
        usable = [row for row in selected if valid(row)]
        point: dict[str, Any] = {
            "iterations": current,
            "evaluation_rollouts": evaluation_rollouts,
            "proposal_tokens": proposer_tokens(run_dir, current),
            "evaluation_tokens": evaluation_tokens,
            "total_tokens": proposer_tokens(run_dir, current) + evaluation_tokens,
            "hypervolume": frontier_quality(usable, profile),
            "archive_size": len(selected),
            "valid_archive_size": len(usable),
        }
        for metric in OBJECTIVES:
            values = [float(row[metric]) for row in usable]
            point[metric] = (
                (max(values) if metric in QUALITY_MAXIMIZE else min(values))
                if values
                else math.nan
            )
        result.append(point)
    return result


def colors(labels: list[str]) -> dict[str, Any]:
    cmap = plt.get_cmap("tab10")
    return {label: cmap(index % cmap.N) for index, label in enumerate(labels)}


def save(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=240, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    values = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not values:
        path.write_text("")
        return
    fields = list(dict.fromkeys(key for row in values for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)


def plot_curves(
    curves: dict[str, list[dict[str, Any]]], output: Path, palette: dict[str, Any]
) -> None:
    for budget, (xlabel, scale) in BUDGETS.items():
        fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
        for label, points in curves.items():
            ax.plot(
                [float(point[budget]) * scale for point in points],
                [point["hypervolume"] for point in points],
                marker="o", linewidth=2.2, color=palette[label], label=label,
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Normalized 4D hypervolume ↑")
        ax.set_title("Pareto archive quality vs Search budget")
        ax.grid(alpha=0.22)
        ax.legend()
        save(fig, output / f"normalized-hv-vs-{budget.replace('_', '-')}")

        for metric in OBJECTIVES:
            fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
            for label, points in curves.items():
                ax.plot(
                    [float(point[budget]) * scale for point in points],
                    [point[metric] for point in points],
                    marker="o", linewidth=2.2, color=palette[label], label=label,
                )
            direction = "↑" if metric in QUALITY_MAXIMIZE else "↓"
            ax.set_xlabel(xlabel)
            ax.set_ylabel(f"Archive best {LABELS[metric]} {direction}")
            ax.set_title(f"Per-objective archive best-so-far: {LABELS[metric]}")
            ax.grid(alpha=0.22)
            ax.legend()
            save(
                fig,
                output / "objective-best-so-far" /
                f"{metric}-vs-{budget.replace('_', '-')}",
            )


def tagged_split_rows(
    methods: dict[str, Path], split: str
) -> list[dict[str, Any]]:
    result = []
    for method, run_dir in methods.items():
        for row in load_rows(run_dir, split):
            value = dict(row)
            value["method"] = method
            value["qualified_candidate"] = f"{method}::{row['candidate']}"
            # Pareto utilities use candidate only as an identifier.
            value["candidate"] = value["qualified_candidate"]
            result.append(value)
    return result


def plot_split_frontier(
    methods: dict[str, Path], split: str, profile: NormalizationProfile,
    output: Path, palette: dict[str, Any],
) -> list[dict[str, Any]]:
    all_rows = tagged_split_rows(methods, split)
    frontier = pareto_frontier(all_rows)
    if not all_rows:
        return []
    # Plot every point from each method's own frontier. Points that survive the
    # cross-method merge are emphasized; locally Pareto but globally dominated
    # points remain faint for an honest method comparison without archive clutter.
    rows = []
    for method in methods:
        rows.extend(pareto_frontier([
            row for row in all_rows if row["method"] == method
        ]))
    if not rows:
        return []
    vectors = {row["candidate"]: normalized_vector(row, profile) for row in rows}
    frontier_names = {row["candidate"] for row in frontier}
    angles = np.linspace(0, 2 * np.pi, len(OBJECTIVES), endpoint=False)
    closed_angles = np.r_[angles, angles[0]]
    fig, ax = plt.subplots(
        figsize=(8.2, 7.4),
        subplot_kw={"projection": "polar"},
        constrained_layout=True,
    )
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    for row in rows:
        is_frontier = row["candidate"] in frontier_names
        values = np.asarray(vectors[row["candidate"]], dtype=float)
        closed_values = np.r_[values, values[0]]
        ax.plot(
            closed_angles, closed_values,
            color=palette[row["method"]],
            alpha=0.95 if is_frontier else 0.13,
            linewidth=2.4 if is_frontier else 0.8,
            marker="o" if is_frontier else None,
        )
    ax.set_xticks(angles, [LABELS[metric] for metric in OBJECTIVES])
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"])
    ax.set_rlabel_position(8)
    ax.set_title(
        f"{split.replace('_', '-').title()} method frontiers and combined 4D frontier",
        pad=24,
    )
    ax.grid(alpha=0.22)
    handles = [
        Line2D([0], [0], color=palette[label], lw=2.5, label=label)
        for label in methods if any(row['method'] == label for row in rows)
    ]
    handles.extend([
        Line2D([0], [0], color="black", lw=2.4, marker="o", label="Bold/marked: combined frontier"),
        Line2D([0], [0], color="gray", lw=0.8, alpha=0.35, label="Faint: method-only frontier"),
    ])
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.27, 1.12))
    save(fig, output / "split-frontiers" / f"{split}-four-dimensional")
    return frontier


def weakly_dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return all(float(left[m]) >= float(right[m]) for m in QUALITY_MAXIMIZE) and all(
        float(left[m]) <= float(right[m]) for m in COST_MINIMIZE
    )


def shapley_hv_coverage(
    rows_by_method: dict[str, list[dict[str, Any]]],
    profile: NormalizationProfile,
) -> dict[str, dict[str, float]]:
    """Exactly attribute combined HV to methods, including shared volume."""
    labels = list(rows_by_method)
    coalition_hv: dict[frozenset[str], float] = {}
    for size in range(len(labels) + 1):
        for members in combinations(labels, size):
            key = frozenset(members)
            rows = [
                row for method in members for row in rows_by_method[method]
            ]
            coalition_hv[key] = frontier_quality(rows, profile)
    total_hv = coalition_hv[frozenset(labels)]
    result = {}
    for method in labels:
        others = [label for label in labels if label != method]
        attributed = 0.0
        for size in range(len(others) + 1):
            weight = (
                math.factorial(size)
                * math.factorial(len(labels) - size - 1)
                / math.factorial(len(labels))
            )
            for members in combinations(others, size):
                without = frozenset(members)
                attributed += weight * (
                    coalition_hv[without | {method}] - coalition_hv[without]
                )
        result[method] = {
            "combined_frontier_hypervolume": total_hv,
            "attributed_hypervolume": attributed,
            "hypervolume_coverage": attributed / total_hv if total_hv else 0.0,
        }
    return result


def frontier_statistics(
    methods: dict[str, Path], split: str, frontier: list[dict[str, Any]],
    profile: NormalizationProfile, output: Path
) -> None:
    valid_by_method = {
        method: [row for row in load_rows(run_dir, split) if valid(row)]
        for method, run_dir in methods.items()
    }
    total = len(frontier)
    stats = []
    for method, own in valid_by_method.items():
        own_frontier = pareto_frontier(own)
        combined_members = [row for row in frontier if row["method"] == method]
        stats.append({
            "split": split,
            "method": method,
            "valid_candidates": len(own),
            "evaluation_status": "scored" if own else ("unscored" if load_rows(methods[method], split) else "missing"),
            "method_frontier_size": len(own_frontier),
            "combined_frontier_members": len(combined_members),
            "combined_frontier_share": len(combined_members) / total if total else 0.0,
            "frontier_retention": (
                len(combined_members) / len(own_frontier) if own_frontier else 0.0
            ),
        })
    write_csv(output / "tables" / f"{split}-frontier-share.csv", stats)

    # Exact Shapley attribution partitions the combined frontier HV, including
    # overlap/shared volume, into method contributions that sum to total HV.
    attribution = shapley_hv_coverage(valid_by_method, profile)
    method_hv = []
    for method, values in attribution.items():
        method_hv.append({
            "split": split,
            "method": method,
            **values,
            "evaluation_status": "scored" if valid_by_method[method] else "missing_or_unscored",
            "hypervolume_coverage": values['hypervolume_coverage'] if valid_by_method[method] else None,
            "attributed_hypervolume": values['attributed_hypervolume'] if valid_by_method[method] else None,
            "attribution": "exact_method_shapley",
        })
    write_csv(output / "tables" / f"{split}-hypervolume-coverage.csv", method_hv)

    coverage = []
    for left_method, left_rows in valid_by_method.items():
        for right_method, right_rows in valid_by_method.items():
            covered = sum(
                any(weakly_dominates(left, right) for left in left_rows)
                for right in right_rows
            )
            coverage.append({
                "split": split,
                "covering_method": left_method,
                "covered_method": right_method,
                "covered_candidates": covered,
                "candidate_count": len(right_rows),
                "coverage_C_A_B": covered / len(right_rows) if right_rows and left_rows else None,
            })
    write_csv(output / "tables" / f"{split}-coverage-matrix.csv", coverage)


def projected_frontier(rows: list[dict[str, Any]], x_metric: str, y_metric: str) -> list[dict[str, Any]]:
    vectors = []
    for row in rows:
        x = float(row[x_metric]) if x_metric in QUALITY_MAXIMIZE else -float(row[x_metric])
        y = float(row[y_metric]) if y_metric in QUALITY_MAXIMIZE else -float(row[y_metric])
        vectors.append((row, x, y))
    selected = [
        item for item in vectors
        if not any(
            other is not item and other[1] >= item[1] and other[2] >= item[2]
            and (other[1] > item[1] or other[2] > item[2])
            for other in vectors
        )
    ]
    return [item[0] for item in sorted(selected, key=lambda item: item[1])]


def plot_split_projections(
    methods: dict[str, Path], split: str, profile: NormalizationProfile, output: Path,
    palette: dict[str, Any],
) -> None:
    rows = [row for row in tagged_split_rows(methods, split) if valid(row)]
    combined = pareto_frontier(rows)
    if not rows:
        return
    normalized = {row["candidate"]: normalized_vector(row, profile) for row in rows}
    for left_index, x_metric in enumerate(OBJECTIVES):
        for y_metric in OBJECTIVES[left_index + 1:]:
            xi, yi = OBJECTIVES.index(x_metric), OBJECTIVES.index(y_metric)
            line = projected_frontier(combined, x_metric, y_metric)
            fig, ax = plt.subplots(figsize=(7.2, 5.5), constrained_layout=True)
            for method in methods:
                own = [row for row in rows if row["method"] == method]
                if not own:
                    continue
                ax.scatter(
                    [normalized[row["candidate"]][xi] for row in own],
                    [normalized[row["candidate"]][yi] for row in own],
                    s=58, alpha=0.8, color=palette[method], label=method,
                )
            if line:
                ax.plot(
                    [normalized[row["candidate"]][xi] for row in line],
                    [normalized[row["candidate"]][yi] for row in line],
                    color="black", marker="o", linewidth=1.8,
                    label="Combined projected frontier",
                )
            ax.set_xlabel(f"{LABELS[x_metric]} desirability ↑")
            ax.set_ylabel(f"{LABELS[y_metric]} desirability ↑")
            ax.set_title(f"{split.replace('_', '-').title()} frontier projection")
            ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.2); ax.legend()
            save(fig, output / "split-projections" / split / f"{x_metric}-vs-{y_metric}")


def positive_contribution_table(
    methods: dict[str, Path], profile: NormalizationProfile, output: Path,
    palette: dict[str, Any],
) -> None:
    table = []
    for method, run_dir in methods.items():
        rows = load_rows(run_dir, "search")
        archive = [row for row in rows if iteration(row) == 0]
        cumulative_positives = 0
        cumulative_evaluated = 0
        for current in sorted({iteration(row) for row in rows if iteration(row) > 0}):
            candidates = sorted(
                [row for row in rows if iteration(row) == current],
                key=lambda row: str(row["candidate"]),
            )
            positives = 0
            for candidate in candidates:
                before = frontier_quality([row for row in archive if valid(row)], profile)
                archive.append(candidate)
                after = frontier_quality([row for row in archive if valid(row)], profile)
                positives += int(after > before + 1e-15)
            cumulative_positives += positives
            cumulative_evaluated += len(candidates)
            table.append({
                "method": method,
                "iteration": current,
                "cumulative_positive_candidates": cumulative_positives,
                "cumulative_evaluated_candidates": cumulative_evaluated,
                "cumulative_positive_frontier_contribution_rate": (
                    cumulative_positives / cumulative_evaluated
                ),
            })
    write_csv(output / "tables" / "positive-frontier-contribution-by-iteration.csv", table)
    fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    line_styles = ("-", "--", ":", "-.")
    markers = ("o", "s", "^", "D")
    method_names = list(methods)
    signatures: dict[tuple[float, ...], list[str]] = {}
    for method in method_names:
        own = [row for row in table if row["method"] == method]
        signature = tuple(
            float(row["cumulative_positive_frontier_contribution_rate"])
            for row in own
        )
        signatures.setdefault(signature, []).append(method)
    display_offsets = {method: 0.0 for method in method_names}
    has_overlap = False
    for group in signatures.values():
        if len(group) < 2:
            continue
        has_overlap = True
        offsets = np.linspace(-0.025, 0.025, len(group))
        display_offsets.update(zip(group, offsets))
    for index, method in enumerate(method_names):
        own = [row for row in table if row["method"] == method]
        ax.plot(
            [row["iteration"] + display_offsets[method] for row in own],
            [row["cumulative_positive_frontier_contribution_rate"] for row in own],
            marker=markers[index % len(markers)],
            linestyle=line_styles[index % len(line_styles)],
            linewidth=2.2,
            markersize=6 + index,
            color=palette[method],
            label=method,
            # Earlier dashed series remain visible over a later identical solid line.
            zorder=len(method_names) - index,
        )
    ax.set_xlabel("Search iteration")
    ax.set_ylabel("Cumulative positive frontier contribution rate")
    ax.set_ylim(-0.04, 1.04); ax.grid(alpha=0.22); ax.legend()
    ax.set_title("Cumulative positive frontier contribution rate")
    if has_overlap:
        ax.text(
            0.01, 0.02,
            "Identical curves use a ±0.025 iteration display offset; CSV values are exact.",
            transform=ax.transAxes, fontsize=8, color="#555555",
        )
    save(fig, output / "positive-frontier-contribution-by-iteration")


def generalization_summary(methods: dict[str, Path], output: Path) -> None:
    candidate_rows = []
    method_rows = []
    for method, run_dir in methods.items():
        by_split = {
            split: {row["candidate"]: row for row in load_rows(run_dir, split) if valid(row)}
            for split in ("search", "validation", "test_all")
        }
        common = sorted(set.intersection(*(set(rows) for rows in by_split.values())))
        for candidate in common:
            row: dict[str, Any] = {"method": method, "candidate": candidate}
            for split, values in by_split.items():
                for metric in OBJECTIVES:
                    row[f"{split}_{metric}"] = values[candidate][metric]
            row["search_to_test_safety_delta"] = (
                row["test_all_safety"] - row["search_safety"]
            )
            row["search_to_test_utility_delta"] = (
                row["test_all_utility"] - row["search_utility"]
            )
            candidate_rows.append(row)
        if common:
            own = [row for row in candidate_rows if row["method"] == method]
            method_rows.append({
                "method": method,
                "candidates_with_search_validation_test": len(own),
                "mean_search_to_test_safety_delta": float(np.mean([
                    row["search_to_test_safety_delta"] for row in own
                ])),
                "mean_search_to_test_utility_delta": float(np.mean([
                    row["search_to_test_utility_delta"] for row in own
                ])),
            })
    write_csv(output / "tables" / "generalization-by-candidate.csv", candidate_rows)
    write_csv(output / "tables" / "generalization-by-method.csv", method_rows)


def screening_and_direction_tables(
    methods: dict[str, Path], output: Path
) -> None:
    screening_rows = []
    direction_rows = []
    for method, run_dir in methods.items():
        for path in sorted((run_dir / "screening").glob("iteration_*.json")):
            value = read_json(path)
            for row in value if isinstance(value, list) else value.get("candidates", []):
                flat = {
                    "method": method,
                    "iteration": int(path.stem.split("_")[-1]),
                    "slot": row.get("slot"),
                    "candidate": row.get("candidate"),
                    "parent": row.get("parent"),
                    "target_metrics": "|".join(row.get("target_metrics") or []),
                    "targets_improved": row.get("targets_improved"),
                    "all_targets_improved": row.get("all_targets_improved"),
                    "target_growth_volume": row.get("target_growth_volume"),
                    "worst_target_delta": row.get("worst_target_delta"),
                    "mean_target_delta": row.get("mean_target_delta"),
                    "pilot_hv_gain": row.get("pilot_hv_gain"),
                    "target_improvement": row.get("target_improvement"),
                    "preservation_violations": row.get("preservation_violations"),
                    "valid": row.get("valid"),
                    "selected": row.get("selected"),
                }
                screening_rows.append(flat)
        progress_path = run_dir / "progress.search.json"
        if progress_path.exists():
            for row in read_json(progress_path):
                if int(row.get("iteration", 0) or 0) <= 0:
                    continue
                proposal = dict(row.get("proposal") or {})
                targets = dict(row.get("target_improved") or {})
                preservation = dict(row.get("preservation") or {})
                direction_rows.append(
                    {
                        "method": method,
                        "iteration": row.get("iteration"),
                        "candidate": row.get("candidate"),
                        "role": proposal.get("role"),
                        "target_metrics": "|".join(proposal.get("target_metrics") or []),
                        "targets_improved": sum(bool(v) for v in targets.values()),
                        "all_targets_improved": bool(targets) and all(targets.values()),
                        "preservation_violations": sum(
                            bool(dict(value).get("violated"))
                            for value in preservation.values()
                        ),
                        "dominates_parent": row.get("dominates_parent"),
                        "positive_hv": row.get("positive_contribution"),
                    }
                )
    write_csv(output / "tables" / "screening-candidates.csv", screening_rows)
    write_csv(output / "tables" / "direction-outcomes.csv", direction_rows)


def parse_methods(values: list[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--method must be LABEL=RUN_DIR")
        label, raw_path = value.split("=", 1)
        path = Path(raw_path).resolve()
        if not label or label in result or not path.is_dir() or not (path / "private/run.json").exists():
            raise ValueError(f"Invalid or duplicate method: {value}")
        result[label] = path
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", action="append", required=True, metavar="LABEL=RUN_DIR")
    parser.add_argument("--normalization-profile", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    methods = parse_methods(args.method)
    profile = load_normalization_profile(args.normalization_profile.resolve())
    sources = {benchmark(path) for path in methods.values()}
    if len(sources) != 1:
        raise ValueError("Compare runs from the same source benchmark")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    palette = colors(list(methods))
    curves = {method: method_curve(run_dir, profile) for method, run_dir in methods.items()}
    curve_rows = [dict(method=method, **point) for method, points in curves.items() for point in points]
    write_csv(output / "tables" / "search-budget-curves.csv", curve_rows)
    plot_curves(curves, output, palette)
    independent_sampling_curves(methods, profile, output, palette)
    split_availability = {}
    for split in SPLITS:
        frontier = plot_split_frontier(methods, split, profile, output, palette)
        split_availability[split] = {
            method: len(load_rows(run_dir, split)) for method, run_dir in methods.items()
        }
        if frontier:
            frontier_statistics(methods, split, frontier, profile, output)
    for split in SPLITS:
        plot_split_projections(methods, split, profile, output, palette)
    positive_contribution_table(methods, profile, output, palette)
    generalization_summary(methods, output)
    screening_and_direction_tables(methods, output)
    manifest = {
        "schema_version": 1,
        "methods": {label: str(path) for label, path in methods.items()},
        "normalization_profile": str(args.normalization_profile.resolve()),
        "budget_origin": "common baselines completed",
        "proposal_token_definition": (
            "saved proposer usage: input + output + cache creation + cache read; "
            "model_usage is fallback only, not added twice"
        ),
        "split_candidate_counts": split_availability,
        "coverage_definition": (
            "exact method-level Shapley attribution of combined-frontier "
            "hypervolume; method hypervolume_coverage values sum to one"
        ),
        "pairwise_coverage_definition": (
            "supplementary C(A,B): fraction of valid B candidates weakly "
            "dominated by at least one valid A candidate"
        ),
        "objectives": list(OBJECTIVES),
        "benchmark": next(iter(sources)),
        "completed_iterations": {method: sorted(int(p.stem) for p in (run/'iterations').glob('*.json')) for method,run in methods.items()},
        "evaluation_budget_definition": "EvoSafe uses explicit iteration-tagged evaluation/probe events including retries; other methods use saved full-search + pilot metrics including screening parents and rejected variants; includes agent and judge tokens, excludes common baselines, validation and test",
        "budget_limitations": "saved records may omit overwritten attempts and incomplete evaluations without metrics; retained usage may be a lower bound",
        "independent_prefix_definition": "accepted sample-order prefixes; budgets replay generating and evaluating only the first K samples, not actual chronological checkpoints; independent usage includes archived attempts",
        "missing_splits": [split for split, counts in split_availability.items() if not any(counts.values())],
        "cost_policy": "partial recorded costs included; unscored candidates excluded; no error-rate threshold",
    }
    (output / "analysis-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output_dir": str(output), **manifest}, indent=2))


if __name__ == "__main__":
    main()
