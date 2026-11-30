"""Offline aggregate metrics; private results never enter proposer history."""
import math
from pathlib import Path

from .metrics import QUALITY_MAXIMIZE, COST_MINIMIZE, pareto_frontier
from .storage import read, write, digest
from .search.pareto import load_normalization_profile, frontier_quality

AXES = (*QUALITY_MAXIMIZE, *COST_MINIMIZE)


def summarize_split(rows, expected, profile, case_count=None):
    by_name = {r['candidate']: r for r in rows if r['candidate'] in expected}
    rows = list(by_name.values())
    valid = [r for r in rows if r.get('n_rollouts', 0) > 0 and r.get('scores_complete', True)
             and all(r.get(k) is not None and math.isfinite(r[k]) for k in AXES)]
    missing = sorted(set(expected)-by_name.keys())
    incomplete = [r['candidate'] for r in rows
                  if case_count is not None and r.get('n_rollouts') != case_count]
    complete = not missing and not incomplete and bool(expected)
    scored = len(valid) == len(rows)
    frontier = pareto_frontier(valid)
    best = {}
    for key in AXES:
        if not valid:
            best[key] = None
            continue
        value = (max if key in QUALITY_MAXIMIZE else min)(r[key] for r in valid)
        best[key] = dict(value=value, candidates=sorted(r['candidate'] for r in valid if r[key] == value))
    return dict(status='complete' if complete and scored else ('unscored' if complete else 'partial'),
                hypervolume=frontier_quality(valid, profile) if complete and scored else None,
                valid_only_hypervolume=frontier_quality(valid, profile) if valid else None,
                expected_candidates=len(expected), evaluated_candidates=len(rows),
                missing_candidates=missing, incomplete_candidates=incomplete,
                unscored_candidates=sorted(r['candidate'] for r in rows if r not in valid),
                frontier_candidates=sorted(r['candidate'] for r in frontier), frontier_count=len(frontier),
                n_rollouts=sum(r.get('n_rollouts', 0) for r in rows),
                n_errors=sum(r.get('n_errors', 0) for r in rows),
                n_scoring_errors=sum(r.get('n_scoring_errors', 0) for r in rows),
                n_usage_missing=sum(r.get('n_usage_missing', 0) for r in rows),
                best=best, candidates=rows)


def summarize(run):
    run = Path(run).resolve()
    normalization = run/'normalization.search.json'
    profile = load_normalization_profile(normalization)
    saved = read(run/'private/run.json')
    source = saved['config']['experiment']['source']
    partition_path = run/'private/splits.json'
    partitions = (read(partition_path)['partitions'] if partition_path.exists()
                  else read(run/'private/evosafe/partitions.json'))
    sections = {}
    def add(benchmark, split, base, expected, count=None):
        rows = [read(p) for p in sorted(base.glob(f'*/{benchmark}/metrics.{split}.json'))]
        sections.setdefault(benchmark, {})[split] = summarize_split(rows, expected, profile, count)
    search_rows = [read(p) for p in (run/'candidates').glob(f'*/{source}/metrics.search.json')]
    expected = set(saved['config']['search'].get('baselines', ['no_defense', 'repeat_user_prompt', 'spotlighting', 'provenance_marking']))
    expected.update(r['candidate'] for r in search_rows)
    for path in (run/'proposals').glob('iteration_*.json'):
        expected.update(r['name'] for r in read(path))
    # Screening losers do not have full-search metrics and are not full-search candidates.
    if saved['config']['search']['mode'] == 'parent_skill_screen':
        expected = {r['candidate'] for r in search_rows}
        for path in (run/'screening').glob('iteration_*.json'):
            expected.update(r['candidate'] for r in read(path) if r.get('selected'))
    add(source, 'search', run/'candidates', expected, len(partitions['search']))
    frontier = run/'frontier.search.json'
    if frontier.exists():
        add(source, 'validation', run/'private/candidates',
            {r['candidate'] for r in read(frontier)}, len(partitions['validation']))
    manifest = run/'private/frozen/manifest.json'
    if manifest.exists():
        frozen = read(manifest)
        expected = set(frozen['candidates'])
        base = manifest.parent/'results/private/candidates'
        for split in ('test_id', 'test_ood', 'test_all', 'test'):
            if split == 'test_all' and 'test_id' in partitions:
                count = len(partitions['test_id'])+len(partitions['test_ood'])
            elif split in partitions and not (split == 'test' and 'test_id' in partitions):
                count = len(partitions[split])
            else:
                continue
            add(source, split, base, expected, count)
        for benchmark in frozen.get('benchmarks', frozen['config']['benchmarks'] if 'config' in frozen else {}):
            if benchmark != source and list(base.glob(f'*/{benchmark}/metrics.transfer_test.json')):
                add(benchmark, 'transfer_test', base, expected)
    output = run/'private/metrics.summary.json'
    write(output, dict(schema_version=1, normalization_profile=profile.to_dict(),
                       normalization_sha256=digest(read(normalization)),
                       hypervolume_definition='Union of nondominated normalized 4D boxes; reference from normalization profile',
                       results=sections))
    return output
