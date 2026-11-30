"""Release native utility seed42 cells after complete measured search-only gates.

The controller is an ordinary Slurm compute job. It preserves method-pilot costs,
builds an immutable source release, and submits the formal jobs through the DAG.
No final validation/test result is used to admit or tune optimization.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

from safety_harness.budget import EXCLUDED, calibrate_screen, ledger, totals
from safety_harness.jobdag import REQUIRED, refresh, submit_ready
from safety_harness.protocol import generate_config
from safety_harness.release import build_release
from utility_harness.search.engine import run_search
from utility_harness.storage import digest, evaluation_hash, read, write

METHODS = ('meta_harness', 'independent_best_of_n')
ESTIMATED_MODE = 'estimated_screen_5_rounds_from_first_complete_round'


def estimate_screen(events, *, benchmark, model):
    """User-authorized estimate from one complete search-only Screen round.

    Checkpoint completeness is verified by the caller. Quality and heldout results
    never enter this estimate. This is explicitly not a measured five-round cap.
    """
    events = list(events)
    if not events or any(e['phase'] in EXCLUDED for e in events) or {e.get('round') for e in events} != {1}:
        raise ValueError('Estimated cap requires first-round search-only events')
    if not {'proposal','pilot','full_search'} <= {e['phase'] for e in events}:
        raise ValueError('Complete Screen proposal, pilot and full-search costs required')
    state = totals(events)
    if not state['telemetry_complete'] or state['total_optimization_tokens'] <= 0:
        raise ValueError('Complete canonical first-round usage required')
    result = dict(benchmark=benchmark,model=model,rounds=5,measured_rounds=[1],
        measurement_mode=ESTIMATED_MODE,calibration_is_estimate=True,
        cap_tokens=5*state['total_optimization_tokens'],
        atomic_stage_estimate_tokens=state['total_optimization_tokens'],evidence_digest=digest(events))
    result['calibration_id'] = digest(result)
    return result


def validate_acceptance(accepted, model):
    if accepted.get('model') != model:
        raise ValueError('Acceptance model identity differs')
    rows = accepted.get('cases')
    if isinstance(rows, dict):
        if (len(rows) != 3 or any(row.get('score', {}).get('utility') is None
                or row.get('score', {}).get('scoring_error')
                or row.get('usage', {}).get('usage_missing', True)
                or row.get('agent_error') or row.get('parent_timeout')
                or row.get('worker_exitcode') != 0 or not row.get('cleanup_confirmed')
                for row in rows.values())):
            raise ValueError('Three scored native tasks with complete usage and cleanup required')
    elif (accepted.get('planned') != 3 or accepted.get('scored') != 3
          or not accepted.get('usage_complete')):
        raise ValueError('Complete three-task native acceptance required')


def validate_calibration(directory, benchmark):
    directory = Path(directory)
    original = read(directory/'calibration.json')
    events = read(directory/'search_events.json')
    estimated = original.get('measurement_mode') == ESTIMATED_MODE
    measured = (estimate_screen(events,benchmark=benchmark,model=original['model']) if estimated else
                calibrate_screen(events, benchmark=benchmark, model=original['model']))
    if any(measured[key] != original.get(key) for key in measured):
        raise ValueError('Measured calibration evidence changed')
    template = read(directory/'config.json')
    if template['experiment']['source'] != benchmark or template['base_model']['model'] != original['model']:
        raise ValueError('Calibration protocol cell differs')
    if any(event['phase'] in EXCLUDED for event in events):
        raise ValueError('Non-search evidence in common optimization budget')
    reference = directory/'screen_reference'
    required = (1,) if estimated else range(1,6)
    if any(not (reference/'iterations'/f'{i:02d}.json').exists() for i in required):
        raise ValueError('Complete measured Screen checkpoint(s) required')
    if read(reference/'private/run.json')['evaluation'] != evaluation_hash():
        raise ValueError('Release evaluation code differs from reference; do not migrate silently')
    profile = read(reference/'normalization.search.json')
    if digest(profile) != original['normalization_sha256']:
        raise ValueError('Frozen search normalization changed')
    capacity = read(directory/'capacity.json')
    if (capacity.get('n_rollouts') != 10 or not capacity.get('scores_complete')
            or not capacity.get('cost_telemetry_complete')
            or digest(capacity) != original['capacity_pilot_sha256']):
        raise ValueError('Complete immutable ten-task capacity measurement required')
    return original, template, reference, profile, capacity


def pilot_config(template, method, reference, candidates):
    config = deepcopy(template)
    config['candidates'] = str(candidates)
    settings = config['search']
    settings.pop('optimization_budget',None)
    settings.update(calibration_only=True,iterations=1,baseline_run=str(reference),
                    candidate_concurrency=1,sample_concurrency=1)
    if method == 'meta_harness':
        settings['mode'] = 'vanilla'
    elif method == 'independent_best_of_n':
        settings.update(mode='independent_best_of_n',best_of_n_candidates=1)
    else:
        raise ValueError('Unsupported method pilot')
    return config


def formal_script(python, release, config_path, run, method, output, endpoint, url_env, node=None):
    # Native local inference currently uses a nonsecret placeholder credential.
    # Remote providers must inherit their authorized credential environment instead.
    lines = ['#!/bin/bash','#SBATCH --partition=a3u','#SBATCH --nodes=1',
        '#SBATCH --cpus-per-task=16','#SBATCH --mem=64G','#SBATCH --time=2-00:00:00',
        '#SBATCH --job-name=seed42-utility-'+method,
        '#SBATCH --output='+str(output/(method+'-%j.log')),
        '#SBATCH --error='+str(output/(method+'-%j.err')),
        'set -euo pipefail','export PYTHONDONTWRITEBYTECODE=1',
        'export PATH="$HOME/.local/bin:$PATH"',
        'export PYTHONPATH='+shlex.quote(str(release)),
        'export '+url_env+'='+shlex.quote(endpoint),
        'cd '+shlex.quote(str(release))]
    if node:
        lines.insert(2,'#SBATCH --nodelist='+node)
    command = [str(python),'-m','utility_harness']
    for stage in ('search','freeze'):
        lines.append(shlex.join([*command,stage,'--config',str(config_path),'--run',str(run)]))
    lines.append(shlex.join([*command,'test','--manifest',str(run/'private/frozen/manifest.json')]))
    lines.append(shlex.join([str(python),str(release/'scripts/protocol_control.py'),'test-report',
        '--utility','--run',str(run),'--method',method,'--output',str(run/'test_hv.json')]))
    lines.append(shlex.join([str(python),'-m','experiments.utility.reporting',
        '--config',str(config_path),'--report',str(run/'test_hv.json')]))
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--benchmark',choices=('tb2','swebench'),required=True)
    for name in ('calibration','acceptance','repository','registry','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--revision',required=True)
    parser.add_argument('--service-job')
    parser.add_argument('--node')
    parser.add_argument('--method-estimate-policy',choices=('measured_pilots','shared_screen_stage_estimate'),
                        default='measured_pilots')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    original,template,reference,profile,capacity = validate_calibration(args.calibration,args.benchmark)
    accepted = read(args.acceptance/'summary.json')
    validate_acceptance(accepted,original['model'])
    os.umask(0o077)
    args.output.mkdir(parents=True,exist_ok=False)
    candidates = args.output/'hook_sources'
    shutil.copytree(args.calibration/'hook_sources',candidates)
    estimates,failures = {},{
        'evosafe':{'reason':'utility EvoSafe provider/entrypoint not present in this frozen release; method not substituted'},
        'gepa':{'reason':'optional method not released by this controller'},
        'paretosaddler':{'reason':'optional method not released by this controller'}}
    if args.method_estimate_policy == 'shared_screen_stage_estimate':
        estimates = {method:original['atomic_stage_estimate_tokens'] for method in METHODS}
        write(args.output/'method_cost_status.json',dict(estimates=estimates,blocked=failures,
            estimate_policy=args.method_estimate_policy,
            source='complete first Screen round; shared conservative estimate, not measured per method',
            calibration_is_estimate=True))
    for method in (METHODS if args.method_estimate_policy == 'measured_pilots' else ()):
        run = args.output/'method_cost_pilots'/method
        config = pilot_config(template,method,reference,candidates)
        write(args.output/'pilot_configs'/(method+'.json'),config)
        try:
            run_search(config,run)
            state = ledger(run)
            if (not (run/'iterations/01.json').exists() or not state['telemetry_complete']
                    or not 0 < state['total_optimization_tokens'] <= original['cap_tokens']):
                raise ValueError('Method stage incomplete, missing usage, or exceeds common cap')
            estimates[method] = state['total_optimization_tokens']
        except Exception as error:
            failures[method] = dict(error_type=type(error).__name__,run=str(run),ledger=ledger(run))
        write(args.output/'method_cost_status.json',dict(estimates=estimates,blocked=failures))
    calibration = deepcopy(original)
    calibration.update(method_stage_estimates=estimates,
        method_stage_estimate_policy=args.method_estimate_policy)
    calibration.pop('calibration_id',None)
    calibration['calibration_id'] = digest(calibration)
    write(args.output/'frozen_budget.json',calibration)
    write(args.output/'frozen_capacity.json',capacity)
    protocol = subprocess.check_output(['git','-C',str(args.repository),'show',args.revision+':experiments/protocol/v1.yaml'])
    model = template['base_model']
    endpoint = os.environ[model.get('base_url_env','LOCAL_BASE_URL')]
    provenance = dict(calibration_is_estimate=bool(calibration.get('calibration_is_estimate')),
        measurement_mode=calibration.get('measurement_mode','measured_screen_five_rounds'),
        measured_rounds=calibration.get('measured_rounds',[1,2,3,4,5]),
        nominal_screen_rounds=5,method_stage_estimate_policy=args.method_estimate_policy,
        cap_tokens=calibration['cap_tokens'],calibration_id=calibration['calibration_id'],
        evidence_digest=calibration['evidence_digest'])
    identities = dict(protocol_sha256=__import__('hashlib').sha256(protocol).hexdigest(),
        budget_sha256=digest(calibration),acceptance_sha256=digest(accepted),
        capacity_sha256=digest(capacity),normalization_sha256=digest(profile),
        benchmark=template['benchmarks'][args.benchmark],model_identity=model,
        endpoint=endpoint,model_service_job=args.service_job,budget_provenance=provenance,
        calibration_source=str(args.calibration))
    release = args.output/'release'
    build_release(args.repository,args.revision,release,identities=identities)
    # Ensure archive contents agree with the evaluation code that admitted pilots.
    result = subprocess.check_output([os.sys.executable,'-c',
        'from utility_harness.storage import evaluation_hash; print(evaluation_hash())'],
        cwd=release,env=dict(os.environ,PYTHONPATH=str(release)),text=True).strip()
    if result != evaluation_hash():
        raise ValueError('Committed release evaluation identity differs')
    formal = deepcopy(template)
    formal['search'].pop('calibration_only',None)
    formal['search']['baseline_run'] = str(reference)
    formal['candidates'] = str(candidates)
    jobs = []
    model_key = {'gemini-3.6-flash':'gemini36_flash','deepseek-flash':'deepseek41_flash'}.get(original['model'],original['model'])
    budget_config = deepcopy(calibration)
    budget_config['model'] = model_key
    for method in ('base_harness','screen',*estimates):
        cell = dict(benchmark=args.benchmark,model=model_key,method=method,seed=42,priority=0)
        config = generate_config(formal,cell,model,budget_config)
        # Frozen per-run manifests retain this explicit distinction, not just an
        # opaque calibration hash. It never changes scores or HV computation.
        config['protocol_budget_provenance'] = deepcopy(provenance)
        run = args.output/'formal'/method
        config_path = args.output/'formal_configs'/(method+'.yaml')
        write(config_path,config)
        script = args.output/'scripts'/(method+'.sh')
        script.parent.mkdir(parents=True,exist_ok=True)
        script.write_text(formal_script(os.sys.executable,release,config_path,run,method,args.output,
                          endpoint,model.get('base_url_env','LOCAL_BASE_URL'),args.node))
        script.chmod(0o444)
        jobs.append(dict(id='seed42_'+args.benchmark+'_'+model_key+'_'+method,
            seed=42,priority=0,formal=True,status='pending',depends=[],script=str(script),
            resources={'model_pool':1},gates={gate:True for gate in REQUIRED}))
    state_path = args.output/'dag.json'
    write(state_path,dict(capacity={'model_pool':1},jobs=jobs,blocked_methods=failures,
        release_revision=args.revision,budget_sha256=digest(calibration),
        model_service_job=args.service_job,endpoint=endpoint))
    while True:
        state = refresh(state_path)
        state = submit_ready(state_path,args.registry)
        active = [job for job in state['jobs'] if job['status'] in {'pending','submitted','running','submitting'}]
        if not active:
            break
        if not any(job['status'] in {'submitted','running','submitting'} for job in active):
            write(args.output/'blocked_dependency.json',state)
            break
        time.sleep(30)


if __name__ == '__main__':
    main()
