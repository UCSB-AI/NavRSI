"""Restart a TB2 reference under a declared longer client transport deadline.

Never edits/relabels the failed run or reuses its caches under new fingerprints.
The old known tokens and unknown timeout usage remain explicit predecessor costs.
All inference and native execution require an allocated Slurm compute job.
"""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


def extended_timeout_config(config, seconds):
    if type(seconds) is not int or seconds <= config['base_model']['request_timeout_seconds']:
        raise ValueError('Recovery must strictly extend the transport deadline')
    result = deepcopy(config)
    result['base_model']['request_timeout_seconds'] = seconds
    return result


def predecessor_costs(run):
    known = missing = timeout_attempts = count = 0
    errors = []
    for path in sorted((Path(run)/'candidates/no_defense/tb2/rollouts/search').glob('*.json')):
        row = json.loads(path.read_text())
        count += 1
        known += row.get('total_tokens',0)
        missing += bool(row.get('usage_missing',True))
        timeout_attempts += sum(a.get('error') == 'APITimeoutError' for a in row.get('model_attempts',[]))
        if row.get('error'):
            errors.append(dict(case_id=row['case_id'],error=row['error'],usage_missing=row.get('usage_missing')))
    return dict(evaluated_episodes=count,known_total_tokens=known,usage_missing_episodes=missing,
        unknown_timeout_attempts=timeout_attempts,errors=errors,
        accounting='Retained predecessor shared-baseline diagnostic cost; known tokens are a lower bound, not zero or complete telemetry')


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('runtime','reference-helper','failed-calibration','acceptance','prior-capacity','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--request-timeout-seconds',type=int,default=900)
    parser.add_argument('--model-service-job',required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Recovery requires Slurm compute allocation')
    sys.path.insert(0,str(args.runtime.resolve()))
    from experiments.tb2.calibrate import accepted_model
    from utility_harness.storage import digest, read, write, evaluation_hash
    from experiments.runtime.identity import validate_target
    accepted = read(args.acceptance/'summary.json')
    prior_capacity = read(args.prior_capacity/'summary.json')
    prior_identity = read(args.prior_capacity/'identity.json')
    old_model = accepted_model(accepted,prior_identity,prior_capacity)
    original = read(args.failed_calibration/'config.json')
    if original['base_model'] != old_model:
        raise ValueError('Failed reference target differs from accepted fixed target')
    if read(args.failed_calibration/'screen_reference/private/run.json')['evaluation'] != evaluation_hash():
        raise ValueError('Recovery evaluator differs; use the original frozen runtime')
    config = extended_timeout_config(original,args.request_timeout_seconds)
    validate_target(config['base_model'])
    provider = config['benchmarks']['tb2']
    manifest = read(provider['split_manifest'])
    corpus = provider['tasks_root']
    if (subprocess.check_output(['git','-C',corpus,'rev-parse','HEAD'],text=True).strip() != manifest['corpus_revision']
            or subprocess.check_output(['git','-C',corpus,'status','--porcelain','--untracked-files=no'],text=True).strip()):
        raise ValueError('Fixed native corpus changed')
    # The acceptance proved this exact model/tools/scorer before this monotone
    # timeout extension; the first ten fresh baseline episodes requalify capacity.
    provenance = dict(allocation=os.environ['SLURM_JOB_ID'],purpose='declared_transport_timeout_recovery',
        failed_calibration=str(args.failed_calibration.resolve()),failed_config_sha256=digest(original),
        predecessor_costs=predecessor_costs(args.failed_calibration/'screen_reference'),
        transport_change=dict(old_request_timeout_seconds=old_model['request_timeout_seconds'],
                              new_request_timeout_seconds=args.request_timeout_seconds,
                              no_other_model_or_native_loop_change=True),
        acceptance_reused_under_monotone_client_timeout_extension=True,
        original_acceptance_sha256=digest(accepted),prior_capacity_sha256=digest(prior_capacity),
        reference_helper_sha256=hashlib.sha256(args.reference_helper.read_bytes()).hexdigest(),
        target_endpoint=os.environ.get(config['base_model']['base_url_env']),
        model_service_job=args.model_service_job,no_old_cache_retagging=True)
    spec = importlib.util.spec_from_file_location('frozen_reference_helper',args.reference_helper)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    os.umask(0o077)
    # Five fixed rounds remain the same Screen search; eventual adoption reuses
    # these completed rounds rather than launching a second Screen optimization.
    helper.run_reference(config,args.output,'tb2',source_root=args.runtime,
                         provenance=provenance,estimated=False)


if __name__ == '__main__':
    main()
