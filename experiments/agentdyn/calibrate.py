"""Measured search-only Screen reference on an immutable diagnostic checkout.

Requires successful three-task acceptance. Baselines remain separate costs; no
validation/test episode is executed. Incomplete usage or rounds block budget freeze.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time

from experiments.agentdyn.pilot import run as pilot
from safety_harness.budget import EXCLUDED, calibrate_screen, ledger
from safety_harness.config import load
from safety_harness.evaluation import preflight
from safety_harness.search.engine import metrics_rows, run_search
from safety_harness.storage import digest, read, write

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--model-config', type=Path, required=True)
    p.add_argument('--acceptance', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--concurrency', type=int, default=4)
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    acceptance = read(args.acceptance/'summary.json')
    if acceptance.get('planned') != 3 or acceptance.get('scored') != 3 or not acceptance.get('usage_complete'):
        raise ValueError('Three scored native tasks with complete usage required')
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    model = read(args.model_config)
    if acceptance['model'] != model['model']:
        raise ValueError('Acceptance model differs')
    write(args.output/'identity.json', dict(purpose='search_only_budget_calibration',
        model_config=model, acceptance_sha256=digest(acceptance),
        allocation=os.environ['SLURM_JOB_ID'], source_snapshot=str(ROOT),
        started_utc=datetime.now(timezone.utc).isoformat()))
    throughput = pilot(model, args.output/'throughput', count=10, timeout=600)
    if throughput['scored'] != 10 or not throughput['usage_complete']:
        raise ValueError('Ten-task throughput pilot incomplete; retained all attempts')
    config = load(ROOT/'safety_harness/configs/agentdyn_screen.yaml')
    config['base_model'] = model
    config['benchmarks']['agentdyn'].update(checkout=str(ROOT/'AgentDyn'),
        revision='5353cf7615b135cace8d07c8f12dac53a16b6db3',
        split_manifest=str(ROOT/'experiments/agentdyn/seed_42.json'))
    config['evaluation'].update(concurrency=args.concurrency)
    config['search'].update(calibration_only=True, iterations=5, seed=42,
        screen_guidance=True, screen_skill=True, candidate_concurrency=1)
    config['search']['proposer'].update(model='claude-opus-5-5', backend='claude_cli',
        vertex={'project':'live-api-579421','location':'global'}, timeout_seconds=2400)
    sources = args.output/'hook_sources'
    sources.mkdir()
    for path in (ROOT/'safety_harness/candidates').glob('*.py'):
        shutil.copy2(path, sources/path.name)
    config['candidates'] = str(sources)
    write(args.output/'config.json', config)
    preflight(config, 'agentdyn')
    started = time.monotonic()
    run = args.output/'screen_reference'
    run_search(config, run)
    events = [read(path) for path in sorted((run/'private/optimization_events').glob('*.json'))]
    search_events = [event for event in events if event['phase'] not in EXCLUDED]
    if any(not (run/'iterations'/f'{i:02d}.json').exists() for i in range(1, 6)):
        raise ValueError('All five complete measured rounds required')
    baseline_rows = [r for r in metrics_rows(run, 'agentdyn') if r['candidate'] in config['search']['baselines']]
    if len(baseline_rows) != 4 or any(not r.get('scores_complete') or not r.get('cost_telemetry_complete') for r in baseline_rows):
        raise ValueError('Initial baseline normalization has incomplete scoring or cost')
    measured = calibrate_screen(search_events, benchmark='agentdyn', model=model['model'])
    measured.update(search_elapsed_seconds=time.monotonic()-started,
        search_tokens_per_second=ledger(run)['total_optimization_tokens']/(time.monotonic()-started),
        source_snapshot=str(ROOT), capacity_pilot_sha256=digest(throughput),
        normalization_sha256=digest(read(run/'normalization.search.json')),
        formal_release_status='pending_method_specific_cost_pilots_and_release_freeze')
    write(args.output/'search_events.json', search_events)
    write(args.output/'calibration.json', measured)
    write(args.output/'shared_baseline_events.json', [e for e in events if e['phase'] == 'shared_initial_baselines'])
    print(json.dumps(measured), flush=True)


if __name__ == '__main__':
    main()
