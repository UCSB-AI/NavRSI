"""Ten fixed search-only native TB2 tasks after complete three-task acceptance."""
import argparse
import json
import os
from pathlib import Path
import time

from experiments.runtime.identity import validate_target
from utility_harness.adapters.base import make_adapter
from utility_harness.evaluation import evaluate, preflight
from utility_harness.storage import digest, read, write

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ('acceptance', 'model-config', 'corpus', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    accepted = read(args.acceptance/'summary.json')
    rows = list(accepted.get('cases', {}).values())
    if len(rows) != 3 or any(row.get('score', {}).get('utility') is None or row.get('score', {}).get('scoring_error')
        or row.get('usage', {}).get('usage_missing', True) or not row.get('cleanup_confirmed') for row in rows):
        raise ValueError('Three native scores, complete usage and cleanup required')
    model = read(args.model_config)
    validate_target(model)
    if accepted['model'] != model['model']:
        raise ValueError('Model acceptance differs')
    provider = read(ROOT/'experiments/tb2/provider_inputs.json')
    provider.update(tasks_root=str(args.corpus.resolve()), split_manifest=str(ROOT/'experiments/tb2/framework_manifest.json'))
    manifest = read(ROOT/'experiments/tb2/split_manifest.json')
    # Deterministic public membership/order, never model outcomes.
    ids = sorted(manifest['splits']['search'])[:10]
    config = dict(base_model=model, benchmarks={'tb2':provider}, experiment={'source':'tb2'},
        candidates=str(ROOT/'utility_harness/candidates'), evaluation={'concurrency':1},
        search={'baselines':[]})
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output/'identity.json', dict(config=config, case_ids=ids,
        manifest_sha256=digest(manifest), acceptance_sha256=digest(accepted),
        purpose='diagnostic_search_only_capacity_not_formal_baseline', source_snapshot=str(ROOT)))
    preflight(config,'tb2')
    by_id = {case['id']:case for case in make_adapter('tb2',provider).cases()}
    started = time.monotonic()
    result = evaluate(config,args.output,'no_defense','tb2',[by_id[ident] for ident in ids], 'screen_00_throughput')
    result.update(elapsed_seconds=time.monotonic()-started, case_ids=ids,
        purpose='diagnostic_search_only_capacity_not_formal_baseline')
    write(args.output/'summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='case_ids'}),flush=True)
    if not result.get('scores_complete') or not result.get('cost_telemetry_complete'):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
