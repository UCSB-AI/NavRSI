"""Continue accepted AgentDyn cells from measured calibration, using ordinary jobs.

Only seed42 is released here. Stage costs can use a declared shared Screen
estimate. Completed reference searches can be adopted without repeated rounds.
"""
import argparse
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

from safety_harness.budget import EXCLUDED, calibrate_screen, ledger
from safety_harness.jobdag import REQUIRED, refresh, submit_ready
from safety_harness.protocol import generate_config
from safety_harness.release import build_release
from safety_harness.search.engine import run_search
from safety_harness.storage import digest, read, write

METHODS = ('minus_guidance', 'minus_skill', 'minus_both', 'meta_harness', 'independent_best_of_n', 'evosafe')


def pilot_config(template, method, baseline, candidates):
    config = deepcopy(template)
    config['candidates'] = str(candidates)
    settings = config['search']
    settings.update(calibration_only=True, iterations=1, baseline_run=str(baseline))
    if method in {'meta_harness', 'evosafe'}:
        settings['mode'] = 'vanilla'
    elif method == 'independent_best_of_n':
        settings.update(mode='independent_best_of_n', best_of_n_candidates=1)
    else:
        settings.update(mode='parent_skill_screen', screen_guidance=method != 'minus_guidance' and method != 'minus_both',
                        screen_skill=method != 'minus_skill' and method != 'minus_both')
    return config


def resource_plan(measured_concurrency, method_concurrency, formal_slots):
    if any(type(value) is not int or value < 1 for value in
           (measured_concurrency, method_concurrency, formal_slots)):
        raise ValueError('Positive integer worker counts required')
    workers = max(method_concurrency, formal_slots)
    if workers > measured_concurrency:
        raise ValueError('Parallel runs exceed measured endpoint capacity')
    return dict(evaluation_concurrency=measured_concurrency // workers,
                method_concurrency=method_concurrency, formal_slots=formal_slots,
                measured_endpoint_concurrency=measured_concurrency)


def measure_method(payload):
    method, template, reference, candidates, output, cap_tokens = payload
    run = output/'method_cost_pilots'/method
    config = pilot_config(template, method, reference, candidates)
    write(output/'pilot_configs'/(method+'.json'), config)
    try:
        if method == 'evosafe':
            from safety_harness.evosafe.engine import run_search as evo_search
            from safety_harness.evosafe.providers import make_provider
            from safety_harness.evosafe.service import EvaluationService
            from safety_harness.scheduling import run_lock
            settings = dict(seed=42, smoke_cases=3, mid_cases=12, probe=False,
                restart_every=4, smoke_transient_retries=1, roles={})
            with run_lock(run):
                evo_search(EvaluationService(config, settings, run, make_provider(config, settings)))
        else:
            run_search(config, run)
        state = ledger(run)
        if (not (run/'iterations/01.json').exists() or not state['telemetry_complete']
            or not 0 < state['total_optimization_tokens'] <= cap_tokens):
            raise ValueError('Method stage incomplete, missing usage, or exceeds common cap')
        return method, state['total_optimization_tokens'], None
    except Exception as error:
        # Detailed failed attempts and costs remain in the private run; do not
        # relabel a different algorithm or silently omit this cell.
        return method, None, dict(error_type=type(error).__name__, ledger=ledger(run), run=str(run))


def method_cost_results(template, reference, candidates, output, cap_tokens, workers):
    payloads = [(method, template, reference, candidates, output, cap_tokens) for method in METHODS]
    if workers == 1:
        yield from map(measure_method, payloads)
    else:
        with ProcessPoolExecutor(max_workers=workers,
                mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(measure_method, payload) for payload in payloads]
            for future in as_completed(futures):
                yield future.result()


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ('calibration', 'acceptance', 'repository', 'registry', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--method-concurrency', type=int, default=1)
    p.add_argument('--formal-slots', type=int, default=1)
    p.add_argument('--capacity-probe', type=Path)
    p.add_argument('--method-estimate-policy', choices=('measured_pilots','shared_screen_stage_estimate'), default='measured_pilots')
    p.add_argument('--reuse-screen-reference', action='store_true')
    p.add_argument('--adoption-helper', type=Path)
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    original = read(args.calibration/'calibration.json')
    events = read(args.calibration/'search_events.json')
    measured = calibrate_screen(events, benchmark='agentdyn', model=original['model'])
    if any(measured[k] != original[k] for k in measured):
        raise ValueError('Measured calibration evidence changed')
    accepted = read(args.acceptance/'summary.json')
    if accepted.get('scored') != 3 or not accepted.get('usage_complete') or accepted['model'] != original['model']:
        raise ValueError('Live acceptance identity incomplete')
    template = read(args.calibration/'config.json')
    reference = args.calibration/'screen_reference'
    throughput = read(args.calibration/'throughput/summary.json')
    if throughput['scored'] != 10 or not throughput['usage_complete']:
        raise ValueError('Incomplete ten-task capacity evidence')
    if any(e['phase'] in EXCLUDED for e in events):
        raise ValueError('Heldout or baseline evidence in search budget')
    profile = read(reference/'normalization.search.json')
    if digest(profile) != original['normalization_sha256']:
        raise ValueError('Normalization identity changed')
    candidates = args.output/'hook_sources'
    shutil.copytree(args.calibration/'hook_sources', candidates)
    measured_concurrency = template['evaluation']['concurrency']
    capacity_probe = None
    if args.capacity_probe:
        capacity_probe = read(args.capacity_probe)
        if (not capacity_probe.get('scores_complete') or not capacity_probe.get('cost_telemetry_complete')
            or capacity_probe.get('n_rollouts') != 10
            or capacity_probe.get('model_config') != template['base_model']
            or capacity_probe.get('endpoint') != os.environ.get(template['base_model']['base_url_env'])):
            raise ValueError('Parallel capacity probe identity, scores or usage incomplete')
        measured_concurrency = capacity_probe['concurrency']
    resources = resource_plan(measured_concurrency, args.method_concurrency, args.formal_slots)
    if resources['evaluation_concurrency'] != template['evaluation']['concurrency']:
        raise ValueError('Parallel release must preserve baseline evaluation configuration; measure larger endpoint capacity first')
    if args.reuse_screen_reference and (not args.adoption_helper or not args.adoption_helper.is_file()):
        raise ValueError('Reference reuse requires the frozen verified adoption helper')
    if args.reuse_screen_reference:
        frozen_helper = args.output/'orchestration/search_adoption.py'
        frozen_helper.parent.mkdir(parents=True)
        shutil.copy2(args.adoption_helper, frozen_helper)
        frozen_helper.chmod(0o444)
        args.adoption_helper = frozen_helper
    method_estimates, failures = {}, {}
    if args.method_estimate_policy == 'shared_screen_stage_estimate':
        method_estimates = {method: original['atomic_stage_estimate_tokens'] for method in METHODS}
        write(args.output/'method_cost_status.json', dict(estimates=method_estimates, blocked=failures,
            estimate_policy=args.method_estimate_policy,
            source='Maximum complete measured Screen round; shared estimate, not separately measured per method'))
    results = (method_cost_results(template, reference, candidates, args.output,
                original['cap_tokens'], args.method_concurrency)
               if args.method_estimate_policy == 'measured_pilots' else ())
    for method, estimate, failure in results:
        if failure is None:
            method_estimates[method] = estimate
        else:
            failures[method] = failure
        write(args.output/'method_cost_status.json', dict(estimates=method_estimates, blocked=failures))
    model_key = {'gemini-3.6-flash':'gemini36_flash', 'deepseek-flash':'deepseek41_flash'}.get(original['model'], original['model'])
    calibration = deepcopy(original)
    calibration.update(model=model_key, runtime_model=original['model'], method_stage_estimates=method_estimates,
        method_stage_estimate_policy=args.method_estimate_policy,
        screen_reference_reused_as_seed42=args.reuse_screen_reference)
    calibration.pop('calibration_id', None)
    calibration['calibration_id'] = digest(calibration)
    write(args.output/'frozen_budget.json', calibration)
    capacity = dict(**resources, capacity_probe=capacity_probe, concurrency=template['evaluation']['concurrency'],
        throughput=throughput, measured_search_elapsed_seconds=original['search_elapsed_seconds'])
    write(args.output/'frozen_capacity.json', capacity)
    protocol_bytes = subprocess.check_output(['git', '-C', str(args.repository), 'show', args.revision+':experiments/protocol/v1.yaml'])
    identities = dict(protocol_sha256=__import__('hashlib').sha256(protocol_bytes).hexdigest(),
        budget_sha256=digest(calibration), acceptance_sha256=digest(accepted), capacity_sha256=digest(capacity),
        normalization_sha256=digest(profile), benchmark=template['benchmarks']['agentdyn'],
        model_identity=template['base_model'], calibration_source=str(args.calibration),
        screen_reference_reused_as_seed42=args.reuse_screen_reference,
        adoption_helper_sha256=(__import__('hashlib').sha256(args.adoption_helper.read_bytes()).hexdigest()
                              if args.reuse_screen_reference else None))
    release = args.output/'release'
    build_release(args.repository, args.revision, release, identities=identities)
    formal_template = deepcopy(template)
    formal_template['search'].pop('calibration_only', None)
    formal_template['search']['baseline_run'] = str(reference)
    formal_template['candidates'] = str(candidates)
    jobs = []
    methods = ['base_harness', 'screen', *method_estimates]
    for method in methods:
        cell = dict(benchmark='agentdyn', model=model_key, method=method, seed=42, priority=0)
        config = generate_config(formal_template, cell, template['base_model'], calibration)
        run = args.output/'formal'/method
        config_path = args.output/'formal_configs'/(method+'.yaml')
        config['protocol_budget_provenance'] = dict(calibration_is_estimate=False,
            measurement_mode='measured_screen_five_rounds', cap_tokens=calibration['cap_tokens'],
            method_stage_estimate_policy=args.method_estimate_policy,
            screen_reference_reused_as_seed42=args.reuse_screen_reference and method=='screen')
        write(config_path, config)
        script = args.output/'scripts'/(method+'.sh')
        script.parent.mkdir(parents=True, exist_ok=True)
        python = os.path.abspath(os.sys.executable)
        command = [python, '-m', 'safety_harness.evosafe' if method=='evosafe' else 'safety_harness']
        lines = ['#!/bin/bash', '#SBATCH --partition=a3u', '#SBATCH --cpus-per-task=8',
            '#SBATCH --mem=32G', '#SBATCH --time=12:00:00', '#SBATCH --job-name=seed42-'+model_key+'-'+method,
            '#SBATCH --output='+str(args.output/(method+'-%j.log')), 'set -euo pipefail',
            'export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH='+shlex.quote(str(release)), 'cd '+shlex.quote(str(release))]
        if method == 'screen' and args.reuse_screen_reference:
            lines.append(shlex.join([python, str(args.adoption_helper.resolve()),
                '--package', 'safety_harness', '--origin', str(reference.resolve()),
                '--destination', str(run), '--config', str(config_path)]))
        for stage in ('search', 'freeze'):
            lines.append(shlex.join([*command, stage, '--config', str(config_path), '--run', str(run)]))
        lines.append(shlex.join([*command, 'test', '--manifest', str(run/'private/frozen/manifest.json')]))
        lines.append(shlex.join([python, str(release/'scripts/protocol_control.py'), 'test-report', '--run', str(run), '--method', method, '--output', str(run/'test_hv.json')]))
        script.write_text('\n'.join(lines)+'\n'); script.chmod(0o444)
        identity='seed42_agentdyn_'+model_key+'_'+method
        jobs.append(dict(id=identity, seed=42, priority=0, formal=True, status='pending',
            script=str(script), resources={'model_pool':1}, gates={gate:True for gate in REQUIRED},
            depends=[]))
    state_path=args.output/'dag.json'
    write(state_path, dict(capacity={'model_pool':args.formal_slots}, jobs=jobs,
        blocked_methods=failures,
        release_revision=args.revision, budget_sha256=digest(calibration)))
    while True:
        state=refresh(state_path)
        state=submit_ready(state_path, args.registry)
        active=[j for j in state['jobs'] if j['status'] in {'pending','submitted','running','submitting'}]
        if not active:
            break
        if not any(j['status'] in {'submitted','running','submitting'} for j in active):
            # Dependency failure is retained; never retry a failed experiment until success.
            write(args.output/'blocked_dependency.json', state)
            break
        time.sleep(30)


if __name__ == '__main__':
    main()
