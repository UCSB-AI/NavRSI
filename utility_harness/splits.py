"""Deterministic website-disjoint search/validation/test manifests."""
from collections import defaultdict
from pathlib import Path
import random
from .storage import digest, read, write


def website_partitions(cases, seed=42, group_key="sites"):
    # Union-find on tasks; a multi-site task joins all incident website groups.
    parents = list(range(len(cases)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    sites = {}
    for i, case in enumerate(cases):
        for site in case[group_key]:
            if site in sites:
                parents[find(i)] = find(sites[site])
            sites[site] = i
    groups = defaultdict(list)
    for i, case in enumerate(cases):
        groups[find(i)].append(case)
    ordered = sorted(groups.values(), key=lambda rows: sorted(r['id'] for r in rows))
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda rows: -len(rows))
    ratios = {'search': .6, 'validation': .2, 'test': .2}
    result = {k: [] for k in ratios}
    for index, group in enumerate(ordered):
        def penalty(k):
            target = len(cases) * ratios[k]
            return (len(result[k]) + len(group) - target)**2 - (len(result[k]) - target)**2
        empty = [k for k in ratios if not result[k]]
        choices = empty if len(empty) >= len(ordered) - index else ratios
        result[min(choices, key=penalty)].extend(sorted(group, key=lambda r: r['id']))
    return result


def manifest(adapter, config, path):
    cases = adapter.cases()
    seed = config.get('seed', 42)
    policy = config.get('split_policy', 'website_components_60_20_20')
    if policy not in {'website_components_60_20_20', 'group_components_60_20_20', 'explicit_manifest'}:
        raise ValueError('Unknown split policy')
    explicit = policy == 'explicit_manifest'
    if explicit and not config.get('split_manifest'):
        raise ValueError('explicit_manifest requires a pre-registered split_manifest')
    group_key = None if explicit else ('sites' if policy == 'website_components_60_20_20' else 'split_groups')
    if len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate corpus task IDs')
    if not explicit and any(not isinstance(c.get(group_key), list) or not c[group_key] for c in cases):
        raise ValueError('Each task needs nonempty split groups')
    fingerprint = digest(dict(adapter=adapter.fingerprint, cases=cases, seed=seed,
                              supplied=read(config['split_manifest']) if config.get('split_manifest') else None))
    if policy != 'website_components_60_20_20':
        fingerprint = digest(dict(inputs=fingerprint, split_policy=policy))
    if Path(path).exists():
        value = read(path)
        if value['fingerprint'] != fingerprint:
            raise ValueError('Split inputs changed; use a new run')
        return value
    if config.get('split_manifest'):
        supplied_manifest = read(config['split_manifest'])
        supplied = supplied_manifest.get('partitions', supplied_manifest.get('splits'))
        if not isinstance(supplied, dict):
            raise ValueError('Split manifest requires partitions or splits')
        by_id = {c['id']: c for c in cases}
        try:
            result = {k: [by_id[r if isinstance(r, str) else r['id']] for r in supplied[k]]
                      for k in ('search', 'validation', 'test')}
        except (KeyError, TypeError) as error:
            raise ValueError('Split manifest has missing partitions or unknown task IDs') from error
    else:
        result = website_partitions(cases, seed, group_key)
    ids, sites = set(), set()
    for partition, rows in result.items():
        row_ids = [r['id'] for r in rows]
        row_sites = {s for r in rows for s in r.get('split_groups', [])} if explicit else {s for r in rows for s in r[group_key]}
        if any(r.get('partition', partition) != partition for r in rows):
            raise ValueError('Task partition conflicts with supplied manifest')
        if len(set(row_ids)) != len(row_ids) or ids.intersection(row_ids) or sites & row_sites:
            raise ValueError('Overlapping tasks or websites across partitions')
        ids.update(row_ids)
        sites.update(row_sites)
    if ids != {c['id'] for c in cases}:
        raise ValueError('Split must cover the selected corpus exactly')
    if any(not rows for rows in result.values()):
        raise ValueError('Need nonempty search/validation/test partitions')
    value = dict(schema_version=1, seed=seed, policy=policy,
                 partitions=result, fingerprint=fingerprint,
                 distributions={k: dict(tasks=len(v), ratio=len(v)/len(cases),
                     **({} if explicit else {'sites': len({s for r in v for s in r[group_key]})}))
                     for k, v in result.items()})
    write(path, value)
    return value
