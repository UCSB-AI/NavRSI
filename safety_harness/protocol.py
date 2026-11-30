"""Deterministic protocol matrix and independent-run test-HV aggregation."""
from copy import deepcopy
from statistics import mean, stdev
from .storage import digest

METHODS = {'meta_harness':'vanilla', 'independent_best_of_n':'independent_best_of_n',
           'screen':'parent_skill_screen', 'evosafe':'evosafe', 'base_harness':'vanilla'}


def matrix(protocol):
    scope=protocol['scope']
    cells=[]
    for seed in protocol['repetitions']['search_seeds']:
        for benchmark in scope['priority_benchmarks']:
            for model in scope['priority_models']:
                for method in protocol['methods']['mandatory']:
                    cells.append(dict(benchmark=benchmark,model=model,method=method,seed=seed,priority=0))
                if benchmark==protocol['ablation']['early_benchmark']:
                    for method in ('minus_guidance','minus_skill','minus_both'):
                        cells.append(dict(benchmark=benchmark,model=model,method=method,seed=seed,priority=0))
    return cells


def generate_config(template, cell, model_config, calibration):
    if (calibration['benchmark'],calibration['model']) != (cell['benchmark'],cell['model']):
        raise ValueError('Calibration identity mismatch')
    config=deepcopy(template)
    config['experiment']['source']=cell['benchmark']
    config['base_model']=deepcopy(model_config)
    if cell['benchmark']=='agentdyn':
        config['benchmarks']['agentdyn']['max_rounds']=75
        config['base_model']['max_model_calls']=300
    config.setdefault('search',{}).setdefault('proposer',{}).update(backend='claude_cli',model='claude-opus-5-5',
        vertex={'project':'live-api-579421','location':'global'})
    search=config['search']
    method=cell['method']
    if method not in {*METHODS, 'minus_guidance', 'minus_skill', 'minus_both'}:
        raise ValueError('Unknown protocol method')
    search.update(seed=cell['seed'],mode=METHODS.get(method,'parent_skill_screen'))
    if method=='base_harness':
        search.update(iterations=0,baselines=['no_defense','repeat_user_prompt','spotlighting','provenance_marking'])
    if method=='independent_best_of_n': search['iterations']=1
    if method in ('screen','minus_guidance','minus_skill','minus_both'):
        search.update(iterations=5,candidates_per_iteration=2,screen_candidates_per_slot=3,screen_cases=15,
                      screen_guidance=method not in ('minus_guidance','minus_both'),
                      screen_skill=method not in ('minus_skill','minus_both'))
    if method=='evosafe':
        search['mode']='vanilla'
        settings=config.setdefault('evosafe',{})
        settings['seed']=cell['seed']
        if cell['benchmark'] in {'tb2','swebench'}:
            settings['provider']='utility_harness.evosafe.provider:UtilityProvider'
        for role in settings.get('roles',{}).values():
            role.update(backend='claude_cli',model='claude-opus-5-5',vertex={'project':'live-api-579421','location':'global'})
    estimate=calibration.get('atomic_stage_estimate_tokens')
    if type(estimate) is not int or estimate<=0:
        raise ValueError('Measured atomic stage estimate required')
    if method not in {'screen','base_harness'}:
        estimate=calibration.get('method_stage_estimates',{}).get(method,estimate)
        if type(estimate) is not int or estimate<=0:
            raise ValueError('Positive diagnostic stage estimate required')
        if method=='independent_best_of_n' and estimate>calibration['cap_tokens']:
            raise ValueError('Independent sampling estimate exceeds common cap')
        stages=calibration['cap_tokens']//estimate
        if method=='independent_best_of_n':
            search['best_of_n_candidates']=stages
            estimate*=stages
        else:
            search['iterations']=5  # legacy hint; actual-cost policy controls stopping
    search['optimization_budget']={k:calibration[k] for k in ('cap_tokens','calibration_id')}
    search['optimization_budget']['atomic_stage_estimate_tokens']=estimate
    if method not in {'base_harness','independent_best_of_n'}:
        search['optimization_budget']['stopping_policy']='actual_complete_rounds'
    config['protocol_cell']=dict(cell,calibration_id=calibration['calibration_id'])
    return config


def aggregate_test_hv(runs):
    """Never merge seed frontiers or manufacture repeated Base variance."""
    groups={}
    identities=set()
    for run in runs:
        if run['run_id'] in identities: raise ValueError('Duplicate independent run')
        identities.add(run['run_id'])
        if not run.get('frozen_manifest_sha256') or not run.get('validation_selected'):
            raise ValueError('Test reporting requires frozen validation selection')
        key=(run['benchmark'],run['model'],run['method'],tuple(run['objectives']),run['normalization_sha256'])
        groups.setdefault(key,[]).append(run)
    result=[]
    for key,items in groups.items():
        valid=[r for r in items if r.get('status')=='complete' and r.get('test_hv') is not None]
        if len({r['seed'] for r in valid}) != len(valid): raise ValueError('Duplicate search seed')
        values=[r['test_hv'] for r in valid]
        if key[2]=='base_harness' and len(values)>1: raise ValueError('Shared Base is one measurement')
        result.append(dict(benchmark=key[0],model=key[1],method=key[2],objectives=key[3],
                           normalization_sha256=key[4],completed_R=len(values),
                           mean_test_hv=mean(values) if values else None,
                           sample_std_test_hv=stdev(values) if len(values)>1 else None,
                           runs=items))
    return result


def frozen_test_report(run, *, utility=False, method=None):
    """Read only frozen selections and complete heldout metrics, never optimizer feedback."""
    import importlib
    from pathlib import Path
    from .storage import read
    root=Path(run)
    frozen=read(root/'private/frozen/manifest.json')
    if utility and frozen.get('format')=='evosafe_adapted.freeze.v1':
        from utility_harness.evosafe.reporting import frozen_test_report as evo_report
        return evo_report(root/'private/frozen/manifest.json')
    claimed=frozen.pop('manifest_sha256')
    if digest(frozen)!=claimed: raise ValueError('Frozen manifest changed')
    profile_value=read(root/'normalization.search.json')
    if frozen.get('normalization_sha256') != digest(profile_value):
        raise ValueError('Normalization was not frozen or changed')
    validation=read(root/'private/frontier.validation.json')
    if frozen.get('validation_frontier_sha256') != digest(validation):
        raise ValueError('Validation selection evidence changed or was not frozen')
    expected=set(frozen['candidates'])
    if not expected or expected-{r['candidate'] for r in validation}:
        raise ValueError('Frozen selection is outside validation frontier')
    package='utility_harness' if utility else 'safety_harness'
    pareto=importlib.import_module(package+'.search.pareto')
    profile=pareto.NormalizationProfile.from_dict(profile_value)
    config=frozen['config'];source=config['experiment']['source']
    partitions=frozen['partitions'] if frozen.get('format')=='evosafe_adapted.freeze.v1' else frozen['splits']['partitions']
    split='test_all' if 'test_id' in partitions else 'test'
    count=(len(partitions['test_id'])+len(partitions['test_ood']) if split=='test_all' else len(partitions['test']))
    rows=[]
    for name in sorted(expected):
        path=root/'private/frozen/results/private/candidates'/name/source/f'metrics.{split}.json'
        if path.exists(): rows.append(read(path))
    # scores_complete only means every case returned *a* score; a case whose
    # model calls all failed (e.g. a gateway outage during the frozen test
    # pass) still returns a default 0 and counts as "scored". Reject a row
    # majority-errored the same way the search-time Pareto frontier does,
    # rather than freezing a connectivity outage as a real measurement.
    MAX_TEST_ERROR_RATE=0.5
    complete=len(rows)==len(expected) and all(r.get('n_rollouts')==count and r.get('scores_complete') and r.get('cost_telemetry_complete')
        and r.get('n_errors',0)<=MAX_TEST_ERROR_RATE*r.get('n_rollouts',1) for r in rows)
    return dict(run_id=str(root.resolve()),benchmark=source,model=config['base_model']['model'],
                method=method or config.get('protocol_cell',{}).get('method',config['search']['mode']),seed=config['search'].get('seed',42),
                objectives=list(pareto.OBJECTIVES),normalization_sha256=digest(profile_value),
                frozen_manifest_sha256=claimed,validation_selected=True,
                status='complete' if complete else 'partial_or_unscored',
                test_hv=pareto.frontier_quality(rows,profile) if complete else None)
