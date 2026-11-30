"""Shared native utility Screen reference with canonical measured accounting."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import time

from safety_harness.budget import EXCLUDED, calibrate_screen, ledger
from utility_harness.evaluation import evaluate, preflight
from utility_harness.search.engine import metrics_rows, run_search
from utility_harness.storage import digest, read, write

BASELINES = ['no_defense', 'repeat_user_prompt', 'spotlighting', 'provenance_marking']


def run_reference(config, output, benchmark, *, source_root, provenance=None, estimated=False):
    """Run search-only calibration, reusing the first ten baseline episodes."""
    output, source_root = Path(output), Path(source_root)
    output.mkdir(parents=True, exist_ok=False)
    candidates = output / 'hook_sources'
    shutil.copytree(source_root / 'utility_harness/candidates', candidates,
                    ignore=shutil.ignore_patterns('__pycache__'))
    config = deepcopy(config)
    config['candidates'] = str(candidates)
    rounds = 1 if estimated else 5
    config['search'] = dict(mode='parent_skill_screen', calibration_only=True,
        iterations=rounds, seed=42, candidates_per_iteration=2,
        screen_candidates_per_slot=3, screen_cases=15, duplicate_epsilon=0.02,
        screen_guidance=True, screen_skill=True, candidate_concurrency=1,
        sample_concurrency=1, baselines=list(BASELINES), proposer=dict(
            backend='claude_cli', model='claude-opus-5-5', effort='max',
            vertex={'project': 'live-api-579421', 'location': 'global'}, timeout_seconds=2400))
    write(output / 'config.json', config)
    write(output / 'identity.json', dict(source_snapshot=str(source_root),
        benchmark=benchmark, model_config=config['base_model'], **(provenance or {})))
    preflight(config, benchmark)
    run = output / 'screen_reference'
    def measured_evaluator(evaluation_config, run_path, candidate, source, cases, split):
        if candidate == 'no_defense' and split == 'search' and not (output / 'capacity.json').exists():
            selected = sorted(cases, key=lambda case: case['id'])[:10]
            if len(selected) != 10:
                raise ValueError('Ten fixed search tasks required')
            started = time.monotonic()
            capacity = evaluate(evaluation_config, run_path, candidate, source, selected, split)
            capacity.update(case_ids=[case['id'] for case in selected],
                elapsed_seconds=time.monotonic() - started,
                concurrency=config['evaluation']['concurrency'],
                purpose='first_ten_shared_baseline_episodes_reused_without_extra_calls')
            write(output / 'capacity.json', capacity)
            if not capacity.get('scores_complete') or not capacity.get('cost_telemetry_complete'):
                raise ValueError('Incomplete ten-task native capacity evidence')
        result = evaluate(evaluation_config, run_path, candidate, source, cases, split)
        if not result.get('scores_complete') or not result.get('cost_telemetry_complete'):
            raise ValueError('Incomplete native scores or usage; reference blocked')
        return result
    started = time.monotonic()
    run_search(config, run, evaluator=measured_evaluator)
    if any(not (run / 'iterations' / f'{iteration:02d}.json').exists() for iteration in range(1, rounds + 1)):
        raise ValueError('All reference iteration checkpoints required')
    events = [read(path) for path in sorted((run / 'private/optimization_events').glob('*.json'))]
    search_events = [event for event in events if event['phase'] not in EXCLUDED]
    baselines = [row for row in metrics_rows(run, benchmark) if row['candidate'] in BASELINES]
    if len(baselines) != 4 or any(not row.get('scores_complete') or not row.get('cost_telemetry_complete') for row in baselines):
        raise ValueError('Complete shared baselines required')
    if estimated:
        from experiments.utility.release_after_calibration import estimate_screen
        measured = estimate_screen(search_events, benchmark=benchmark, model=config['base_model']['model'])
    else:
        measured = calibrate_screen(search_events, benchmark=benchmark, model=config['base_model']['model'])
    elapsed = time.monotonic() - started
    measured.update(source_snapshot=str(source_root), search_elapsed_seconds=elapsed,
        search_tokens_per_second=ledger(run)['total_optimization_tokens'] / elapsed,
        capacity_pilot_sha256=digest(read(output / 'capacity.json')),
        normalization_sha256=digest(read(run / 'normalization.search.json')),
        formal_release_status='pending_conditional_native_utility_release')
    write(output / 'search_events.json', search_events)
    write(output / 'shared_baseline_events.json', [event for event in events if event['phase'] == 'shared_initial_baselines'])
    write(output / 'calibration.json', measured)
    print(json.dumps(measured), flush=True)
    return measured
