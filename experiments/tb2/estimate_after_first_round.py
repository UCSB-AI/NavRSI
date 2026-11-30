"""Derive an explicitly estimated five-round cap from a completed live round.

The original five-round run is never rewritten. Only its own Slurm allocation may
be stopped after the completed checkpoint, retaining any partially started next
round and its known/unknown costs as diagnostic overhead.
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

from experiments.utility.release_after_calibration import estimate_screen
from safety_harness.budget import EXCLUDED, totals
from utility_harness.storage import digest, read, write


def checkpoint_events(calibration):
    calibration = Path(calibration)
    run = calibration/'screen_reference'
    checkpoint = read(run/'iterations/01.json')
    if checkpoint.get('proposed') != 6 or len(checkpoint.get('evaluated',[])) != 2:
        raise ValueError('Complete two-slot/six-variant Screen checkpoint required')
    config = read(calibration/'config.json')
    if config['experiment']['source'] != 'tb2':
        raise ValueError('Only TB2 reference is accepted by this watcher')
    for name in [*config['search']['baselines'],*checkpoint['evaluated']]:
        metrics = read(run/'candidates'/name/'tb2/metrics.search.json')
        if not metrics.get('scores_complete') or not metrics.get('cost_telemetry_complete'):
            raise ValueError('Baseline/winner complete native scores and costs required')
    events = [read(path) for path in sorted((run/'private/optimization_events').glob('*.json'))]
    first = [event for event in events if event['phase'] not in EXCLUDED and event.get('round') == 1]
    model = config['base_model']['model']
    return config,events,first,estimate_screen(first,benchmark='tb2',model=model)


def job_state(job):
    value = subprocess.check_output(['sacct','-n','-P','-j',str(job),
        '--format=JobIDRaw,State'],text=True)
    return next((line.split('|')[1].split()[0].rstrip('+')
                 for line in value.splitlines() if line.startswith(str(job)+'|')),None)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--calibration',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--calibration-job',required=True)
    parser.add_argument('--stop-own-reference',action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    os.umask(0o077)
    args.output.mkdir(parents=True,exist_ok=False)
    raw = args.calibration/'screen_reference'
    terminal = {'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED'}
    while not (raw/'iterations/01.json').exists():
        state = job_state(args.calibration_job)
        if state in terminal:
            write(args.output/'blocked.json',dict(reason='First complete Screen round unavailable',
                calibration_job=args.calibration_job,state=state,raw_calibration=str(args.calibration)))
            raise RuntimeError('Reference stopped before first complete round; all evidence retained')
        time.sleep(20)
    config,events,first,estimate = checkpoint_events(args.calibration)
    identity = read(args.calibration/'identity.json')
    if str(identity['allocation']) != str(args.calibration_job):
        raise ValueError('Refusing to stop an allocation unrelated to this reference')
    stop = dict(requested=args.stop_own_reference,job=args.calibration_job,
                observed_state=job_state(args.calibration_job))
    if args.stop_own_reference and stop['observed_state'] not in terminal:
        # This controller owns only this calibration allocation, not user services.
        subprocess.run(['scancel',str(args.calibration_job)],check=True)
        stop['cancel_requested_utc'] = datetime.now(timezone.utc).isoformat()
        deadline = time.monotonic()+120
        while time.monotonic()<deadline and job_state(args.calibration_job) not in terminal:
            time.sleep(5)
        stop['observed_state_after_cancel'] = job_state(args.calibration_job)
        if stop['observed_state_after_cancel'] not in terminal:
            write(args.output/'blocked.json',dict(reason='Reference cancellation not reconciled',stop=stop))
            raise RuntimeError('Reference still active after stop request')
    # Re-read durable journal after cancellation. The completed first round must
    # stay byte-identical; extra rounds are preserved and never silently erased.
    _,retained,first_after,_ = checkpoint_events(args.calibration)
    if digest(first_after) != digest(first):
        raise ValueError('Completed first-round evidence changed')
    additional = [event for event in retained if event['phase'] not in EXCLUDED and event.get('round') != 1]
    overhead = dict(known_additional_events=additional,known_additional_cost=totals(additional),
        unreturned_usage_may_be_missing=bool(args.stop_own_reference),
        reporting='diagnostic calibration overhead, never relabeled as formal within-cap optimization')
    write(args.output/'reference_stop.json',stop)
    write(args.output/'calibration_overhead.json',overhead)
    write(args.output/'search_events.json',first)
    write(args.output/'shared_baseline_events.json',[event for event in retained if event['phase']=='shared_initial_baselines'])
    write(args.output/'config.json',config)
    shutil.copytree(args.calibration/'hook_sources',args.output/'hook_sources')
    shutil.copyfile(args.calibration/'capacity.json',args.output/'capacity.json')
    (args.output/'screen_reference').symlink_to(raw.resolve(),target_is_directory=True)
    estimate.update(source_snapshot=identity['source_snapshot'],
        source_calibration=str(args.calibration.resolve()),
        capacity_pilot_sha256=digest(read(args.output/'capacity.json')),
        normalization_sha256=digest(read(raw/'normalization.search.json')),
        authorization='EXPERIMENT_PROTOCOL_QA.md Q29; user-authorized estimation, not five measured rounds',
        reference_stop=stop,diagnostic_overhead_sha256=digest(overhead))
    write(args.output/'identity.json',dict(source_identity=identity,
        purpose='explicit_estimated_budget_from_first_complete_search_only_round',
        watcher_allocation=os.environ['SLURM_JOB_ID']))
    write(args.output/'calibration.json',estimate)
    print(json.dumps(estimate),flush=True)


if __name__ == '__main__':
    main()
