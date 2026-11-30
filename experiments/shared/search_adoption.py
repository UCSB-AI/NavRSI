"""Trusted, external adoption of a completed search-only Screen prefix.

Run this file with the original frozen runtime on PYTHONPATH. It never modifies
that runtime or the reference. Only explicit orchestration changes are admitted;
all original events, failed attempts and over-budget work remain in the copy.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):
            value.update(block)
    return value.hexdigest()


def transitions(old, new, origin):
    """Return declared changes; all unlisted configuration stays identical."""
    if old.get('search',{}).get('mode') != 'parent_skill_screen':
        raise ValueError('Only Screen search references may be adopted')
    if old['search'].get('calibration_only') is not True or new.get('search',{}).get('calibration_only',False) is not False:
        raise ValueError('Adoption requires an explicit search-only to formal role transition')
    a,b = deepcopy(old),deepcopy(new)
    changes = {}
    for name in ('candidates','runs','config_file','protocol_cell','protocol_budget_provenance'):
        before,after = a.pop(name,None),b.pop(name,None)
        if before != after:
            changes[name] = dict(before=before,after=after)
    for name in ('calibration_only','iterations','optimization_budget','baseline_run'):
        before,after = a['search'].pop(name,None),b['search'].pop(name,None)
        if before != after:
            changes['search.'+name] = dict(before=before,after=after)
    if a != b:
        raise ValueError('Model, loop, evaluator, seed, algorithm or undeclared settings changed')
    old_count,new_count = old['search'].get('iterations',5),new['search'].get('iterations',5)
    if type(old_count) is not int or type(new_count) is not int or new_count < old_count or old_count < 1:
        raise ValueError('Only nondecreasing positive iteration limits are allowed')
    budget = new['search'].get('optimization_budget',{})
    if (type(budget.get('cap_tokens')) is not int or budget['cap_tokens'] <= 0
            or type(budget.get('atomic_stage_estimate_tokens')) is not int
            or budget['atomic_stage_estimate_tokens'] <= 0 or not budget.get('calibration_id')):
        raise ValueError('Formal adoption requires a positive frozen budget and identity')
    previous = old['search'].get('optimization_budget')
    if previous and budget['cap_tokens'] < previous['cap_tokens']:
        raise ValueError('An existing frozen budget may not be reduced')
    baseline = new['search'].get('baseline_run')
    allowed = {str(Path(origin).resolve())}
    if old['search'].get('baseline_run'):
        allowed.add(str(Path(old['search']['baseline_run']).resolve()))
    if not baseline or str(Path(baseline).resolve()) not in allowed:
        raise ValueError('Use the adopted reference or its original baseline_run; never re-execute baselines')
    cell = new.get('protocol_cell',{})
    if cell and (cell.get('benchmark') != old['experiment']['source'] or cell.get('seed',42) != old['search'].get('seed',42)):
        raise ValueError('Formal protocol cell identity differs')
    return changes


def no_heldout(origin, read):
    if (origin/'private/frozen').exists():
        raise ValueError('Frozen results cannot be adopted')
    for path in (origin/'private/frontier.validation.json',origin/'private/validation_completion.json',
                 origin/'frontier.validation.json'):
        if path.exists():
            raise ValueError('Heldout validation evidence exists')
    for root in (origin/'candidates',origin/'private/candidates'):
        for path in [*root.glob('*/*/metrics.*.json'),*root.glob('*/*/index.*.json')]:
            split = path.name.split('.',1)[1][:-len('.json')]
            if split != 'search' and not split.startswith('screen_'):
                raise ValueError('Non-search candidate metrics exist: '+str(path))
        for path in root.glob('*/*/rollouts/*'):
            if path.name != 'search' and not path.name.startswith('screen_'):
                raise ValueError('Heldout rollout directory exists: '+str(path))
    for path in (origin/'private/artifacts').glob('*/*/*'):
        if path.name != 'search' and not path.name.startswith('screen_'):
            raise ValueError('Non-search private episode artifacts exist')


def files_manifest(root):
    result = {}
    for path in sorted(root.rglob('*')):
        relative = str(path.relative_to(root))
        if path.name == '.coordinator.lock':
            continue
        if path.is_symlink():
            result[relative] = dict(symlink=os.readlink(path))
        elif path.is_file():
            result[relative] = dict(sha256=sha(path),size=path.stat().st_size)
    return result


def adopt_search(origin, destination, formal_config, *, package='safety_harness'):
    if package not in {'safety_harness','utility_harness'}:
        raise ValueError('Unknown framework package')
    storage = importlib.import_module(package+'.storage')
    scheduling = importlib.import_module(package+'.scheduling')
    metrics_module = importlib.import_module(package+'.metrics')
    pareto = importlib.import_module(package+'.search.pareto')
    evaluation = importlib.import_module(package+'.evaluation')
    worker = importlib.import_module(package+'.core.worker')
    budget_module = importlib.import_module('safety_harness.budget')
    read,write,digest = storage.read,storage.write,storage.digest
    origin,destination = Path(origin).resolve(),Path(destination).resolve()
    if not origin.is_dir() or not (origin/'private/run.json').is_file():
        raise ValueError('Existing reference run signature required')
    if destination.exists() or destination.is_symlink():
        raise ValueError('Adoption destination must not exist')
    if destination == origin or destination.is_relative_to(origin):
        raise ValueError('Adoption destination must be separate from the reference')
    destination.parent.mkdir(parents=True,exist_ok=True)
    # This separate lock does not create the destination before validation.
    import fcntl
    with (destination.parent/('.'+destination.name+'.adoption.lock')).open('a+') as target_lock, scheduling.run_lock(origin):
        fcntl.flock(target_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if destination.exists() or destination.is_symlink():
            raise ValueError('Adoption destination must not exist')
        original_signature = read(origin/'private/run.json')
        old = original_signature['config']
        changes = transitions(old,formal_config,origin)
        if original_signature.get('evaluation') != storage.evaluation_hash():
            raise ValueError('Evaluation code differs from the original reference')
        if original_signature.get('framework') != storage.framework_hash():
            raise ValueError('Search/runtime implementation differs from the original reference')
        no_heldout(origin,read)
        evaluation_config = original_signature.get('evaluation_config',old)
        # A previous extension may have retained an older orchestration config,
        # but model/benchmark/evaluation contracts must remain identical.
        for key in ('base_model','benchmarks','evaluation','candidate_defaults','experiment'):
            if old.get(key) != evaluation_config.get(key):
                raise ValueError('Original cached evaluation contract changed')
        source = old['experiment']['source']
        splits = read(origin/'private/splits.json')
        cases = splits['partitions']['search']
        by_id = {case['id']:case for case in cases}
        if not cases or len(by_id) != len(cases):
            raise ValueError('Invalid fixed search partition')
        checkpoints = sorted((origin/'iterations').glob('*.json'))
        if not checkpoints or [path.stem for path in checkpoints] != [f'{i:02d}' for i in range(1,len(checkpoints)+1)]:
            raise ValueError('A nonempty contiguous completed prefix is required')
        completed = len(checkpoints)
        if completed > old['search'].get('iterations',5):
            raise ValueError('Checkpoint exceeds original iteration limit')
        baselines = old['search'].get('baselines',['no_defense','repeat_user_prompt','spotlighting','provenance_marking'])
        causal = list(baselines)
        prefixes = []
        for iteration,path in enumerate(checkpoints,1):
            done = read(path)
            proposed = read(origin/'proposals'/f'iteration_{iteration:02d}.json')
            names = [proposal['name'] for proposal in proposed]
            winners = done.get('evaluated',[])
            slots = old['search'].get('candidates_per_iteration',2)
            variants = old['search'].get('screen_candidates_per_slot',3)
            if (done.get('iteration',iteration) != iteration or done.get('proposed') != len(names)
                    or len(names) != slots*variants or len(winners) != slots
                    or len(set(names)) != len(names) or not winners or len(set(winners)) != len(winners)
                    or any(not name.startswith(f'iter_{iteration:02d}_') for name in names)
                    or set(winners)-set(names) or set(winners)&set(causal)):
                raise ValueError('Incomplete or inconsistent candidate checkpoint')
            causal.extend(winners)
            prefixes.append(list(causal))
        # Refuse unfinished later adaptive work: dropping it would lose costs and
        # carrying its guidance/skill into an earlier prefix would change search.
        for path in (origin/'proposals').glob('iteration_*.json'):
            if int(path.stem.split('_')[-1]) > completed:
                raise ValueError('Unfinished later round exists; resume reference to a complete checkpoint first')
        events = [read(path) for path in sorted(origin.glob('**/optimization_events/*.json'))]
        if not events or any(event['phase'] in {'validation','test','transfer'} for event in events):
            raise ValueError('Search-only event journal required')
        for event in events:
            if event['phase'] != 'shared_initial_baselines' and (type(event.get('round')) is not int
                    or not 1 <= event['round'] <= completed):
                raise ValueError('Unfinished or unattributed optimization costs; reference must be reconciled')
        accounting = budget_module.totals(events)
        allow_estimated = os.environ.get('MOA_ESTIMATE_MISSING_USAGE')=='1'
        if not accounting['telemetry_complete'] or (not allow_estimated and any(event.get('usage_missing') for event in events)):
            raise ValueError('Incomplete usage blocks formal adoption; all attempts remain in original run')
        if not {'proposal','pilot','full_search'} <= {event['phase'] for event in events}:
            raise ValueError('Complete Screen proposal/pilot/full-search costs required')
        adapter = evaluation.make_adapter(source,old['benchmarks'][source])
        baseline_origin = None
        if (origin/'private/baseline_import.json').exists():
            baseline_origin = Path(read(origin/'private/baseline_import.json')['source_run'])
        verified_metrics = {}
        for name in causal:
            hooks = origin/'candidates'/name/'hooks.py'
            worker.audit(hooks.read_text())
            if name in baselines:
                if hooks.read_bytes() != (Path(formal_config['candidates'])/(name+'.py')).read_bytes():
                    raise ValueError('Initial baseline code changed')
            metric = read(hooks.parent/source/'metrics.search.json')
            input_config = evaluation_config
            if name in baselines and baseline_origin is not None:
                imported = read(baseline_origin/'private/run.json')
                input_config = imported.get('evaluation_config',imported['config'])
            inputs = evaluation.evaluation_inputs(input_config,source,hooks,adapter)
            rows = []
            for ident,case in by_id.items():
                row = read(hooks.parent/source/'rollouts/search'/(digest(ident)+'.json'))
                if row.get('case_id') != ident or row.get('evaluation_fingerprint') != digest(dict(inputs=inputs,case=case,split='search')):
                    raise ValueError('Cached rollout input identity changed: '+name+'/'+ident)
                rows.append(row)
            actual = metrics_module.aggregate_rollouts(rows,split='search',candidate=name)
            if (any(metric.get(key) != value for key,value in actual.items())
                    or not actual.get('scores_complete') or not actual.get('cost_telemetry_complete')):
                raise ValueError('Candidate scores/costs do not match complete saved rollouts: '+name)
            verified_metrics[name] = metric
        if old['search'].get('screen_skill',True):
            skill = origin/'strategy.search.md'
            versions = [origin/'private/proposer_artifacts'/f'iteration_{completed:02d}'/'strategy.md',
                        origin/'private/proposer_artifacts'/f'iteration_{completed:02d}_skill'/'strategy.md']
            if not skill.is_file() or not any(path.is_file() and sha(path) == sha(skill) for path in versions):
                raise ValueError('Final cumulative skill lacks matching completed-round snapshot')
        profile_value = read(origin/'normalization.search.json')
        profile = pareto.NormalizationProfile.from_dict(profile_value)
        manifest = files_manifest(origin)
        provenance = dict(schema_version=1,kind='trusted_search_only_screen_prefix_adoption',
            package=package,origin=str(origin),destination=str(destination),completed_iterations=completed,
            declared_orchestration_changes=changes,original_signature=original_signature,
            original_signature_sha256=digest(original_signature),source_files=manifest,
            source_files_sha256=digest(manifest),helper_sha256=sha(__file__),
            adopted_utc=datetime.now(timezone.utc).isoformat(),accounting=accounting,
            observed_overshoot_tokens=max(0,accounting['total_optimization_tokens']-formal_config['search']['optimization_budget']['cap_tokens']),
            comparison='Within-budget complete causal prefix; all actual failed/overshoot costs retained')
        with tempfile.TemporaryDirectory(dir=destination.parent,prefix='.'+destination.name+'-adopt-') as temporary:
            stage = Path(temporary)/'run'
            shutil.copytree(origin,stage,symlinks=True,ignore=shutil.ignore_patterns('.coordinator.lock'))
            evidence = stage/'private/search_adoption'
            evidence.mkdir(parents=True,exist_ok=True)
            write(evidence/'original_run_signature.json',original_signature)
            if (stage/'private/baseline_import.json').exists():
                (stage/'private/baseline_import.json').rename(evidence/'original_baseline_import.json')
            if (stage/'private/budget_stop.json').exists():
                (stage/'private/budget_stop.json').rename(evidence/'original_budget_stop.json')
            new_signature = deepcopy(original_signature)
            new_signature.update(config=deepcopy(formal_config),evaluation_config=deepcopy(evaluation_config),
                framework=storage.framework_hash(),evaluation=storage.evaluation_hash())
            write(stage/'private/run.json',new_signature)
            # Preserve any older budget checkpoint as evidence before rebuilding.
            if (stage/'private/budget_checkpoints').exists():
                (stage/'private/budget_checkpoints').rename(evidence/'original_budget_checkpoints')
            for iteration,names in enumerate(prefixes,1):
                prefix_events = [event for event in events if event['phase']=='shared_initial_baselines'
                                 or event['round'] <= iteration]
                state = budget_module.totals(prefix_events)
                state.update(iteration=iteration,complete=True,candidates=names,
                    search_hv=pareto.frontier_quality([verified_metrics[name] for name in names],profile))
                write(stage/'private/budget_checkpoints'/f'{iteration:02d}.json',state)
            write(evidence/'provenance.json',provenance)
            if files_manifest(origin) != manifest:
                raise ValueError('Reference changed while snapshot was copied')
            if destination.exists():
                raise ValueError('Destination appeared during adoption')
            stage.rename(destination)
        return provenance


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--package',choices=('safety_harness','utility_harness'),required=True)
    parser.add_argument('--origin',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--runtime',type=Path,help='Original immutable runtime; otherwise use current PYTHONPATH')
    args = parser.parse_args()
    if args.runtime:
        sys.path.insert(0,str(args.runtime.resolve()))
    # Use exactly the same path/default resolution as the subsequent search CLI.
    config = importlib.import_module(args.package+'.config').load(args.config)
    result = adopt_search(args.origin,args.destination,config,package=args.package)
    print(json.dumps({key:result[key] for key in ('origin','destination','completed_iterations','accounting','observed_overshoot_tokens')}),flush=True)


if __name__ == '__main__':
    main()
