"""GEPA lifecycle using shared evaluation, baseline, validation, freeze and test.

The legacy one-iteration marker denotes one completed native optimizer invocation,
not a claim that GEPA's internal reflective iterations equal a Screen round.
"""
import argparse
import importlib
from pathlib import Path
import math
import inspect
import hashlib
from .provider import make_provider,selection_score
from .gepa_adapter import SearchAdapter,optimize_search
from .gepa_cli import ClaudeReflection
from safety_harness.storage import read,write,digest
from safety_harness.budget import ledger
from safety_harness.scheduling import run_lock

BASELINES=('no_defense','repeat_user_prompt','spotlighting','provenance_marking')



def optimizer_identity():
    import gepa
    from safety_harness.evosafe.roles import RoleRunner
    root=Path(gepa.__file__).parent
    files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob('*.py'))}
    local={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [Path(__file__),Path(__file__).with_name('gepa_adapter.py'),
         Path(__file__).with_name('gepa_cli.py'),Path(inspect.getsourcefile(RoleRunner))]}
    return dict(upstream=digest(files),bridge=digest(local))


def package(config):
    return 'utility_harness' if config['experiment']['source'] in {'tb2','swebench'} else 'safety_harness'


def acceptance_gate(proof,config):
    if (proof.get('status')!='passed' or not proof.get('genuine_upstream')
        or proof.get('reflection_events',0)<1 or proof.get('evaluated_candidates',0)<2
        or proof.get('benchmark')!=config['experiment']['source']
        or proof.get('model')!=config['base_model']['model']
        or proof.get('selection_score')!='product-of-applicable-safety-and-utility'):
        raise ValueError('GEPA requires matching live reflection and mutant benchmark acceptance')


def aggregate_complete(provider,run,names,cases,split,metrics):
    root=Path(run)/('candidates' if split=='search' else 'private/candidates')
    expected={c['id'] for c in cases};result=[]
    for name in sorted(names):
        files=root/name/provider.name/'rollouts'/split
        rows={row['case_id']:row for p in files.glob('*.json') if (row:=read(p))['case_id'] in expected}
        if rows.keys()!=expected:continue
        value=metrics.aggregate_rollouts([rows[k] for k in sorted(expected)],candidate=name,split=split)
        axes=(*metrics.QUALITY_MAXIMIZE,*metrics.COST_MINIMIZE)
        if not value.get('scores_complete') or any(value.get(k) is None or not math.isfinite(value[k]) for k in axes):continue
        if not (split=='search' and name in BASELINES):
            write(files.parent.parent/f'metrics.{split}.json',value)
        result.append(value)
    return result


def initialize(config,run):
    if config['search'].get('iterations')!=1 or config['search'].get('mode')!='vanilla':
        raise ValueError('GEPA lifecycle config requires vanilla/iterations=1 as invocation bookkeeping only')
    if config['search'].get('calibration_only'):raise ValueError('Diagnostic runs cannot enter formal lifecycle')
    name=package(config);engine=importlib.import_module(name+'.search.engine')
    engine.initialize(config,run)
    provider=make_provider(config);provider.preflight();return provider,provider.partitions(run)


def search(config,run,settings):
    with run_lock(run):
        acceptance_gate(read(settings['acceptance']),config)
        provider,parts=initialize(config,run);name=package(config)
        run=Path(run);identity=optimizer_identity()
        signature=run/'private/optional/gepa/identity.json'
        current=dict(config_sha256=digest(config),settings=settings,optimizer=identity)
        if signature.exists() and read(signature)!=current:raise ValueError('GEPA optimizer or settings changed')
        write(signature,current)
        import_baselines=importlib.import_module(name+'.search.baselines').import_baselines
        import_baselines(config,run,settings['baseline_run'],read(Path(run)/'private/splits.json'),provider.adapter,list(BASELINES))
        budget=config['search']['optimization_budget'];run=Path(run)
        metrics=importlib.import_module(name+'.metrics');state=run/'private/optional/gepa/search_complete.json'
        if state.exists():return read(state)
        checkpoints=run/'private/optional/gepa/full_search_checkpoints'
        def completed(candidate,code,rows):
            path=checkpoints/(candidate+'.json')
            if not path.exists():write(path,dict(candidate=candidate,code_sha256=digest(code),accounting=ledger(run)))
        adapter=SearchAdapter(provider,run,parts['search'],selection_score,budget,
            baseline_names=BASELINES,on_full_search=completed)
        seed=(run/'candidates'/settings.get('seed_candidate','repeat_user_prompt')/'hooks.py').read_text()
        max_calls=settings['max_metric_calls']
        if type(max_calls) is not int or max_calls<=2*len(parts['search']):
            raise ValueError('Metric-call safeguard must allow initial evaluation and reflective mutation')
        stop=None
        try:
            native=optimize_search(adapter,seed,ClaudeReflection(config,run,budget),max_metric_calls=max_calls,seed=config['search'].get('seed',42))
            native_summary=dict(pool_size=len(native.candidates),total_metric_calls=native.total_metric_calls)
        except RuntimeError as error:
            if not str(error).startswith('Canonical optimization budget exhausted'):raise
            stop=str(error);native_summary={}
        eligible=set(BASELINES)
        for path in checkpoints.glob('*.json'):
            item=read(path);accounting=item['accounting']
            if accounting['telemetry_complete'] and accounting['total_optimization_tokens']<=budget['cap_tokens']:
                code=(run/'candidates'/item['candidate']/'hooks.py').read_text()
                if digest(code)!=item['code_sha256']:raise ValueError('Evaluated GEPA candidate changed')
                eligible.add(item['candidate'])
        rows=aggregate_complete(provider,run,eligible,parts['search'],'search',metrics)
        if not rows:raise ValueError('No complete within-budget search candidates')
        frontier=metrics.pareto_frontier(rows);write(run/'frontier.search.json',frontier)
        value=dict(method='gepa',optimizer=identity,optimizer_invocations=1,native=native_summary,stop=stop,
            search_frontier_sha256=digest(frontier),eligible_candidates=sorted(eligible),accounting=ledger(run))
        write(state,value);return value


def validate(config,run):
    with run_lock(run):
        provider,parts=initialize(config,run);run=Path(run);name=package(config)
        state=read(run/'private/optional/gepa/search_complete.json');frontier=read(run/'frontier.search.json')
        if state['optimizer']!=optimizer_identity():raise ValueError('GEPA optimizer changed after search')
        if digest(frontier)!=state['search_frontier_sha256']:raise ValueError('Search frontier changed')
        for row in frontier:provider.evaluate(run,row['candidate'],parts['validation'],'validation')
        metrics=importlib.import_module(name+'.metrics')
        rows=aggregate_complete(provider,run,{r['candidate'] for r in frontier},parts['validation'],'validation',metrics)
        if len(rows)!=len(frontier):raise ValueError('Validation incomplete; preserve evidence and retry scoring')
        selected=metrics.pareto_frontier(rows);write(run/'private/frontier.validation.json',selected)
        write(run/'iterations/01.json',dict(method='gepa',optimizer_invocations=1,complete=True))
        write(run/'private/validation_completion.json',dict(iterations=1,search_frontier_digest=digest(frontier)))
        write(run/'private/optional/gepa/validation_complete.json',dict(frontier_sha256=digest(selected)))
        return selected


def freeze(config,run):
    run=Path(run);done=read(run/'private/optional/gepa/validation_complete.json')
    if read(run/'private/optional/gepa/search_complete.json')['optimizer']!=optimizer_identity():
        raise ValueError('GEPA optimizer changed after validation')
    if done['frontier_sha256']!=digest(read(run/'private/frontier.validation.json')):raise ValueError('Validation frontier changed')
    return importlib.import_module(package(config)+'.freeze').freeze(config,run)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['search','validate','freeze','test'])
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();raw=read(args.config);settings=raw.get('gepa',{})
    module='utility_harness' if raw['experiment']['source'] in {'tb2','swebench'} else 'safety_harness'
    config=importlib.import_module(module+'.config').load(args.config);config.pop('gepa',None)
    for key in ('acceptance','baseline_run'):
        if settings.get(key):settings[key]=str((args.config.parent/settings[key]).resolve())
    if args.command=='search':result=search(config,args.run,settings)
    elif args.command=='validate':result=validate(config,args.run)
    elif args.command=='freeze':result=str(freeze(config,args.run))
    else:result=importlib.import_module(module+'.freeze').frozen_test(args.run/'private/frozen/manifest.json')
    print(result)
if __name__=='__main__':main()
