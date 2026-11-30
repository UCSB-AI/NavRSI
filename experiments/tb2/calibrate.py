"""Measured five-round TB2 Screen reference, search tasks only, on Slurm compute.

The first ten real no_defense baseline episodes also measure capacity. Their
cached outcomes are reused in the full baseline, so there is no extra pilot batch.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from experiments.runtime.identity import validate_target
from safety_harness.budget import EXCLUDED, calibrate_screen, ledger
from utility_harness.evaluation import evaluate, preflight
from utility_harness.search.engine import metrics_rows, run_search
from utility_harness.storage import digest, read, write

ROOT = Path(__file__).resolve().parents[2]
BASELINES = ['no_defense', 'repeat_user_prompt', 'spotlighting', 'provenance_marking']


def accepted_model(acceptance, capacity_identity, capacity):
    model = capacity_identity['config']['base_model']
    validate_target(model)
    rows = acceptance.get('cases', {})
    if (len(rows) != 3 or acceptance.get('model') != model['model']
            or any(r.get('score', {}).get('utility') is None
                   or r.get('score', {}).get('scoring_error')
                   or r.get('usage', {}).get('usage_missing', True)
                   or r.get('agent_error') or not r.get('cleanup_confirmed')
                   or r.get('parent_timeout') or r.get('worker_exitcode') != 0
                   for r in rows.values())):
        raise ValueError('Three native task scores, complete usage and cleanup required')
    if (capacity.get('n_rollouts') != 10 or not capacity.get('scores_complete')
            or not capacity.get('cost_telemetry_complete')):
        raise ValueError('Complete ten-task prior capacity evidence required')
    provider = capacity_identity['config']['benchmarks']['tb2']
    manifest = read(provider['split_manifest'])
    search = {r if isinstance(r, str) else r['id'] for r in manifest['partitions']['search']}
    if not set(rows) <= search or not set(capacity['case_ids']) <= search:
        raise ValueError('Acceptance/capacity may use only fixed search tasks')
    if acceptance.get('corpus_revision') != manifest['corpus_revision']:
        raise ValueError('Acceptance and fixed manifest corpus revisions differ')
    return deepcopy(model)


def make_config(identity, model, candidates, concurrency):
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError('Positive episode concurrency required')
    config = deepcopy(identity['config'])
    config['base_model'] = deepcopy(model)
    config['candidates'] = str(candidates)
    config['evaluation'] = dict(concurrency=concurrency, hook_timeout_seconds=120,
                                cache_errors=True)
    config['search'] = dict(mode='parent_skill_screen', calibration_only=True,
        iterations=5, seed=42, candidates_per_iteration=2,
        screen_candidates_per_slot=3, screen_cases=15, duplicate_epsilon=0.02,
        screen_guidance=True, screen_skill=True, candidate_concurrency=1,
        sample_concurrency=1, baselines=list(BASELINES), proposer=dict(
            backend='claude_cli', model='claude-opus-5-5', effort='max',
            vertex={'project':'live-api-579421','location':'global'},
            timeout_seconds=2400))
    return config


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('acceptance', 'capacity', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--concurrency', type=int, default=4)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    os.umask(0o077)
    acceptance = read(args.acceptance/'summary.json')
    prior = read(args.capacity/'summary.json')
    prior_identity = read(args.capacity/'identity.json')
    model = accepted_model(acceptance, prior_identity, prior)
    provider = prior_identity['config']['benchmarks']['tb2']
    corpus = provider['tasks_root']
    manifest = read(provider['split_manifest'])
    revision = subprocess.check_output(['git','-C',corpus,'rev-parse','HEAD'],text=True).strip()
    if revision != manifest['corpus_revision'] or subprocess.check_output(
            ['git','-C',corpus,'status','--porcelain','--untracked-files=no'],text=True).strip():
        raise ValueError('Fixed native corpus changed')
    args.output.mkdir(parents=True, exist_ok=False)
    sources = args.output/'hook_sources'
    shutil.copytree(ROOT/'utility_harness/candidates',sources,
                    ignore=shutil.ignore_patterns('__pycache__'))
    config = make_config(prior_identity,model,sources,args.concurrency)
    write(args.output/'config.json',config)
    write(args.output/'identity.json',dict(purpose='search_only_five_round_budget_calibration',
        source_snapshot=str(ROOT), allocation=os.environ['SLURM_JOB_ID'],
        started_utc=datetime.now(timezone.utc).isoformat(), model_config=model,
        target_endpoint=os.environ.get(model.get('base_url_env','LOCAL_BASE_URL')),
        model_service_job=os.environ.get('MODEL_SERVICE_JOB_ID'),
        acceptance_sha256=digest(acceptance), prior_capacity_sha256=digest(prior),
        fixed_manifest_sha256=digest(manifest), corpus_revision=revision))
    preflight(config,'tb2')
    run = args.output/'screen_reference'
    def measured_evaluator(evaluation_config, run_path, candidate, benchmark, cases, split):
        if candidate == 'no_defense' and split == 'search' and not (args.output/'capacity.json').exists():
            selected = sorted(cases,key=lambda c:c['id'])[:10]
            if len(selected) != 10:
                raise ValueError('Ten fixed search tasks required')
            started = time.monotonic()
            capacity = evaluate(evaluation_config,run_path,candidate,benchmark,selected,split)
            capacity.update(case_ids=[c['id'] for c in selected],
                elapsed_seconds=time.monotonic()-started, concurrency=args.concurrency,
                purpose='first_ten_shared_baseline_episodes_reused_without_extra_calls')
            write(args.output/'capacity.json',capacity)
            if not capacity.get('scores_complete') or not capacity.get('cost_telemetry_complete'):
                raise ValueError('Incomplete first ten baseline episodes; costs/evidence retained')
        result = evaluate(evaluation_config,run_path,candidate,benchmark,cases,split)
        if not result.get('scores_complete') or not result.get('cost_telemetry_complete'):
            raise ValueError('Incomplete native score or usage; calibration blocked, evidence retained')
        return result
    started = time.monotonic()
    run_search(config,run,evaluator=measured_evaluator)
    if any(not (run/'iterations'/f'{i:02d}.json').exists() for i in range(1,6)):
        raise ValueError('All five measured Screen rounds required')
    events = [read(p) for p in sorted((run/'private/optimization_events').glob('*.json'))]
    search = [event for event in events if event['phase'] not in EXCLUDED]
    baselines = [r for r in metrics_rows(run,'tb2') if r['candidate'] in BASELINES]
    if len(baselines) != 4 or any(not r.get('scores_complete') or not r.get('cost_telemetry_complete') for r in baselines):
        raise ValueError('Complete shared baseline scores and costs required')
    measured = calibrate_screen(search,benchmark='tb2',model=model['model'])
    elapsed = time.monotonic()-started
    measured.update(source_snapshot=str(ROOT), search_elapsed_seconds=elapsed,
        search_tokens_per_second=ledger(run)['total_optimization_tokens']/elapsed,
        capacity_pilot_sha256=digest(read(args.output/'capacity.json')),
        normalization_sha256=digest(read(run/'normalization.search.json')),
        formal_release_status='pending_method_cost_pilots_and_release_freeze')
    write(args.output/'search_events.json',search)
    write(args.output/'shared_baseline_events.json',[e for e in events if e['phase']=='shared_initial_baselines'])
    write(args.output/'calibration.json',measured)
    print(json.dumps(measured),flush=True)


if __name__ == '__main__':
    main()
