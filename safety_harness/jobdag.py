"""Small persistent Slurm DAG, with measured pool limits and release gates."""
import os
import subprocess
from pathlib import Path
from .storage import read, write
from .scheduling import run_lock

REQUIRED = {'live_acceptance', 'frozen_budget', 'split_isolation', 'immutable_release', 'measured_capacity', 'usage_complete'}


def ready_jobs(jobs, capacity):
    by_id = {j['id']:j for j in jobs}
    if len(by_id) != len(jobs):
        raise ValueError('Duplicate job identity')
    used = {key:0 for key in capacity}
    for job in jobs:
        if set(job.get('resources', {}))-capacity.keys():
            raise ValueError('Unknown resource pool')
        if any(type(v) is not int or v < 0 for v in job.get('resources',{}).values()):
            raise ValueError('Invalid resource request')
        if any(dep not in by_id for dep in job.get('depends', [])):
            raise ValueError('Unknown dependency')
        if job['status'] in {'submitting','submitted','running'}:
            for key,value in job.get('resources',{}).items(): used[key] += value
    def visit(identity, trail):
        if identity in trail: raise ValueError('Dependency cycle')
        for dep in by_id[identity].get('depends',[]): visit(dep, trail|{identity})
    for identity in by_id: visit(identity,set())
    result=[]
    # Entire priority seed42 matrix precedes additional seeds, independent of quality.
    seed42_pending = any(j.get('seed') == 42 and j.get('priority',0)==0 and j['status'] not in {'complete','blocked','failed'} for j in jobs)
    for job in sorted(jobs,key=lambda j:(j.get('priority',0),j.get('seed',42),j['id'])):
        if job['status'] != 'pending' or any(by_id[d]['status']!='complete' for d in job.get('depends',[])): continue
        if seed42_pending and job.get('seed',42)>42: continue
        if job.get('formal') and not all(job.get('gates',{}).get(g) is True for g in REQUIRED): continue
        if any(used[k]+v>capacity[k] for k,v in job.get('resources',{}).items()): continue
        result.append(job)
        for key,value in job.get('resources',{}).items(): used[key]+=value
    return result


def submit_ready(state_path, registry_path, *, runner=subprocess.run):
    """Journal submission intent before sbatch; uncertain submissions need reconciliation."""
    with run_lock(Path(state_path).parent/'dag_lock'):
        state=read(state_path)
        for job in ready_jobs(state['jobs'],state['capacity']):
            script=Path(job['script']).resolve()
            if not script.is_file(): raise ValueError('Missing immutable job script')
            job['status']='submitting'
            write(state_path,state)
            result=runner(['sbatch','--parsable',str(script)],capture_output=True,text=True,check=True)
            identity=result.stdout.strip().split(';')[0]
            if not identity.isdigit(): raise ValueError('Unrecognized Slurm submission; reconcile before retry')
            job.update(status='submitted',slurm_id=identity)
            # Different per-model controllers share this registry. Read it only
            # inside the common lock, after sbatch, to retain concurrent entries.
            with run_lock(Path(registry_path).parent/'submitted_jobs_registry_lock'):
                registry=read(registry_path) if Path(registry_path).exists() else {}
                registry[job['id']]=dict(slurm_id=identity,script=str(script),status='submitted')
                write(registry_path,registry)
            write(state_path,state)
    return state


def refresh(state_path, *, runner=subprocess.run):
    """Reconcile only registered jobs; never mutate cluster state."""
    with run_lock(Path(state_path).parent/'dag_lock'):
        state=read(state_path)
        jobs=[j for j in state['jobs'] if j.get('slurm_id') and j['status'] in {'submitted','running','submitting'}]
        if not jobs: return state
        ids=','.join(str(j['slurm_id']) for j in jobs)
        response=runner(['sacct','-n','-P','-j',ids,'--format=JobIDRaw,State,ExitCode'],
                        capture_output=True,text=True,check=True)
        observed={}
        for line in response.stdout.splitlines():
            fields=line.strip().split('|')
            if len(fields)>=3: observed[fields[0]]=(fields[1].split()[0].rstrip('+'),fields[2])
        failed={'FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','PREEMPTED'}
        for job in jobs:
            value=observed.get(str(job['slurm_id']))
            if value is None: continue
            status,exitcode=value
            job['slurm_observed_state']=status
            if status=='COMPLETED':job['status']='complete' if exitcode=='0:0' else 'failed'
            elif status in failed:job['status']='failed'
            elif status in {'RUNNING','COMPLETING'}:job['status']='running'
        write(state_path,state)
    return state
