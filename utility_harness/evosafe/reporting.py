"""Heldout 3D reporting from the EvoSafe-specific frozen manifest."""
from pathlib import Path
from utility_harness.storage import read, digest, write
from utility_harness.search.pareto import NormalizationProfile, frontier_quality, OBJECTIVES


def frozen_test_report(manifest):
    path = Path(manifest)
    value = read(path)
    claimed = value.pop('manifest_sha256')
    if digest(value) != claimed or value['settings'].get('provider') != 'utility_harness.evosafe.provider:UtilityProvider':
        raise ValueError('Expected a native utility EvoSafe manifest')
    run = path.parent.parent.parent
    profile = read(run / 'normalization.search.json')
    if digest(profile) != value['normalization_sha256']:
        raise ValueError('Frozen normalization changed')
    source = value['config']['experiment']['source']
    count = len(value['partitions']['test'])
    rows = []
    for name in value['candidates']:
        metric = path.parent / 'results/private/candidates' / name / source / 'metrics.test.json'
        if metric.exists():
            rows.append(read(metric))
    complete = (len(rows) == len(value['candidates']) and all(
        r.get('n_rollouts') == count and r.get('scores_complete') and r.get('cost_telemetry_complete') for r in rows))
    result = dict(run_id=str(run.resolve()), benchmark=source, model=value['config']['base_model']['model'],
                  method='evosafe', seed=value['settings'].get('seed', value['config']['search'].get('seed', 42)),
                  objectives=list(OBJECTIVES), normalization_sha256=digest(profile),
                  frozen_manifest_sha256=claimed, validation_selected=True,
                  status='complete' if complete else 'partial_or_unscored',
                  test_hv=frontier_quality(rows, NormalizationProfile.from_dict(profile)) if complete else None)
    write(path.parent / 'results/test_hv.evosafe.json', result)
    return result
