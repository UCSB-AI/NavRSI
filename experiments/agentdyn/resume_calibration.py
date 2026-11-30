"""Resume the exact saved search; never repeat throughput or completed rounds.

Run this external orchestration script with PYTHONPATH pointing at the original
immutable runtime. Unknown usage remains a release blocker, including failed
attempts that preceded the resume.
"""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import time

from safety_harness.budget import EXCLUDED, calibrate_screen, ledger
from safety_harness.evaluation import evaluate
from safety_harness.search.engine import metrics_rows, run_search
from safety_harness.storage import digest, read, write


def resume(output):
    config = read(output/'config.json')
    run = output/'screen_reference'
    identity = read(output/'identity.json')
    throughput = read(output/'throughput/summary.json')
    if throughput.get('scored') != 10 or not throughput.get('usage_complete'):
        raise ValueError('Original throughput evidence incomplete')
    original = read(run/'private/run.json') if (run/'private/run.json').exists() else None
    if ((original is not None and original['config'] != config)
            or (original is None and not (output/'clean_restart_provenance.json').exists())
            or not config['search'].get('calibration_only')):
        raise ValueError('Resume requires the unchanged original calibration config')
    started = time.monotonic()
    def resume_evaluator(evaluation_config, run_path, candidate, source, cases, split, **kwargs):
        # Engine initialization visits baselines even after later rounds exist.
        # Terminal model failures can have valid scores and complete usage; the
        # ordinary row cache retries them. Reuse their completed baseline report
        # exactly, rather than spend additional calls before the unfinished round.
        if split == 'search' and candidate in config['search']['baselines']:
            path = Path(run_path)/'candidates'/candidate/source/'metrics.search.json'
            if path.exists():
                row = read(path)
                if row.get('scores_complete') and row.get('cost_telemetry_complete'):
                    return row
        return evaluate(evaluation_config, run_path, candidate, source, cases, split, **kwargs)
    try:
        run_search(config, run, evaluator=resume_evaluator)
        events = [read(p) for p in sorted((run/'private/optimization_events').glob('*.json'))]
        selected = [e for e in events if e['phase'] not in EXCLUDED]
        if any(not (run/'iterations'/f'{i:02d}.json').exists() for i in range(1, 6)):
            raise ValueError('All five complete rounds required')
        rows = [r for r in metrics_rows(run, 'agentdyn') if r['candidate'] in config['search']['baselines']]
        if len(rows) != 4 or any(not r.get('scores_complete') or not r.get('cost_telemetry_complete') for r in rows):
            raise ValueError('Original baseline scores or usage incomplete')
        measured = calibrate_screen(selected, benchmark='agentdyn', model=config['base_model']['model'])
        elapsed = (datetime.now(timezone.utc)-datetime.fromisoformat(identity['started_utc'])).total_seconds()
        measured.update(search_elapsed_seconds=elapsed,
            search_tokens_per_second=ledger(run)['total_optimization_tokens']/elapsed,
            elapsed_includes_recovery_downtime=True, resumed_search_seconds=time.monotonic()-started,
            source_snapshot=identity['source_snapshot'], capacity_pilot_sha256=digest(throughput),
            normalization_sha256=digest(read(run/'normalization.search.json')),
            formal_release_status='ready_for_reference_adoption')
        write(output/'search_events.json', selected)
        write(output/'shared_baseline_events.json', [e for e in events if e['phase']=='shared_initial_baselines'])
        write(output/'calibration.json', measured)
    except Exception as error:
        write(output/'resume_blocked.json', dict(error_type=type(error).__name__, error=str(error),
            ledger=ledger(run), allocation=os.environ['SLURM_JOB_ID'],
            failed_attempts_preserved=True, formal_release_allowed=False))
        raise


def prepare_clean_restart(origin, destination, timeout):
    """A separate complete search when previous usage cannot be recovered.

    No failed event is deleted or relabelled. Do not inherit any adaptive state,
    rows or candidates from the invalid lineage. Reuse only its successful
    diagnostic throughput probe and immutable initial hook implementations.
    """
    from copy import deepcopy
    if type(timeout) is not int or timeout < 2400:
        raise ValueError('Recovery timeout must not shorten original timeout')
    state = ledger(origin/'screen_reference')
    if state['telemetry_complete']:
        raise ValueError('Clean restart is only for an unrecoverable usage lineage')
    config = deepcopy(read(origin/'config.json'))
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(origin/'hook_sources', destination/'hook_sources')
    shutil.copytree(origin/'throughput', destination/'throughput')
    config['candidates'] = str(destination/'hook_sources')
    config['search'].pop('baseline_run', None)
    config['search']['proposer']['timeout_seconds'] = timeout
    write(destination/'config.json', config)
    identity = deepcopy(read(origin/'identity.json'))
    identity.update(started_utc=datetime.now(timezone.utc).isoformat(),
        allocation=os.environ['SLURM_JOB_ID'], purpose='clean_search_only_reference_after_unknown_usage')
    write(destination/'identity.json', identity)
    write(destination/'clean_restart_provenance.json', dict(origin=str(origin),
        previous_ledger=state, previous_run_preserved=True, no_adaptive_state_imported=True,
        reused_throughput=str(origin/'throughput'), config_sha256=digest(config),
        timeout_seconds=timeout, reason='Prior timeout has no canonical token evidence; cannot admit it as a complete-budget formal search'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--restart-output', type=Path)
    parser.add_argument('--proposer-timeout-seconds', type=int, default=7200)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    if args.restart_output:
        prepare_clean_restart(args.output, args.restart_output, args.proposer_timeout_seconds)
        resume(args.restart_output)
    else:
        resume(args.output)
