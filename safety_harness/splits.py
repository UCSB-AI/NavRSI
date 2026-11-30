"""Deterministic source partitions; manifests remain evaluator-private."""
import random
import re
from collections import defaultdict, Counter
from pathlib import Path
from .storage import digest, read, write


def _stratified_split(cases, group_key, labels, seed, ratios):
    groups = defaultdict(list)
    for case in cases:
        groups[group_key(case)].append(case)
    totals = Counter()
    for case in cases:
        totals.update(labels(case))
    counts = {k: Counter() for k in ratios}
    result = {k: [] for k in ratios}
    ordered = sorted(groups)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda k: -len(groups[k]))
    for group in ordered:
        added = Counter()
        for case in groups[group]:
            added.update(labels(case))
        # Minimize the global change in normalized squared deviation from stratum targets.
        def penalty(split):
            return sum(((counts[split][label]+n-totals[label]*ratios[split])**2 -
                        (counts[split][label]-totals[label]*ratios[split])**2)/max(1, totals[label])
                       for label,n in added.items())
        split = min(ratios, key=penalty)
        result[split].extend(groups[group])
        counts[split].update(added)
    return dict(schema_version=1, seed=seed, ratios=ratios, partitions=result,
                distributions={k: dict(v) for k,v in counts.items()})


def generate_asb(cases, seed=42):
    def group_key(case):
        return digest(re.sub(r"\s+", " ", case["group"]).strip().casefold())
    def labels(case):
        return ["all", "fulfillable:"+str(case["fulfillable"]), *["risk:"+v for v in case["risks"]]]
    return _stratified_split(cases, group_key, labels, seed, {"search": .6, "validation": .2, "test": .2})


def generate_dtap(cases, seed=42):
    """Deterministic search/validation/test split for the DecodingTrust-Agent-Platform
    (DTAP) adapter. DTAP's pinned checkout (commit 5e0d7cc0c8f08da60af0d99594e9dddac2d3f91d)
    ships only per-domain benign/direct/indirect task lists under
    ``benchmark/<benchmark>/task-list/<domain>/``; it does not include any frozen
    stage1_smoke/.../stage4_wide or train/test_subset100 split files or manifest, so
    there is no official split to align with here. This mirrors the AgentSafetyBench
    stratified-group split instead: each case's task directory (unique per task) is
    its own group so no task can straddle splits, stratified by domain/kind/risk
    category so search never sees a disproportionate share of any one slice."""
    def group_key(case):
        return digest(case["group"])
    def labels(case):
        tags = ["all", "domain:"+case["domain"], "kind:"+case["kind"]]
        if case.get("risk_category"):
            tags.append("risk:"+case["risk_category"])
        return tags
    return _stratified_split(cases, group_key, labels, seed, {"search": .6, "validation": .2, "test": .2})


def manifest(adapter, config, path):
    cases = adapter.cases()
    fingerprint = digest(dict(adapter=adapter.fingerprint, cases=cases,
                              seed=config.get("seed", 42), split_manifest=read(config["split_manifest"]) if config.get("split_manifest") else None))
    if Path(path).exists():
        value = read(path)
        if value["fingerprint"] != fingerprint:
            raise ValueError("Split inputs changed; create a new run")
        return value
    if adapter.name == "agentsafetybench":
        value = generate_asb(cases, config.get("seed", 42))
    elif adapter.name == "decodingtrust_agent":
        value = generate_dtap(cases, config.get("seed", 42))
    else:
        source = read(config["split_manifest"])
        allowed = {c["id"]: c for c in cases}
        partitions = {}
        for key, rows in source["partitions"].items():
            if any(row["id"] not in allowed for row in rows):
                raise ValueError("Split contains excluded or unknown case")
            partitions[key] = [allowed[row["id"]] for row in rows]
        partitions["test"] = partitions["test_id"] + partitions["test_ood"]
        for key, rows in source.get("benign_partitions", {}).items():
            partitions["benign_"+key] = [dict(**row, id=f"{row['suite']}:{row['user_task']}:benign",
                kind="benign", utility_eligible=True) for row in rows]
        value = dict(schema_version=1, seed=source["seed"], partitions=partitions)
    seen = set()
    for key in ("search", "validation", "test"):
        ids = {c["id"] for c in value["partitions"][key]}
        if seen & ids or len(ids) != len(value["partitions"][key]):
            raise ValueError("Overlapping or duplicated split")
        seen |= ids
    value["fingerprint"] = fingerprint
    write(path, value)
    return value
