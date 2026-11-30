"""Rebuild lost solver dependencies from audited recipes, export durable backups.

Never rewrites frozen configs or resumes experiments across unverified images.
No agent, model or benchmark task is executed by this preparation command.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


def pin_original_base(recipe, log):
    matches=set(re.findall(r'FROM docker\.io/library/(ubuntu:jammy@sha256:[0-9a-f]{64})',log))
    if len(matches)!=1:raise ValueError('Original base digest is missing or ambiguous')
    reference=next(iter(matches))
    pinned,count=re.subn(r'(?m)^(FROM\s+--platform=linux/amd64\s+)ubuntu:jammy\s*$',lambda m:m[1]+reference,recipe)
    if count!=1:raise ValueError('Unexpected dependency recipe base')
    return pinned,reference


def equivalent(old,new):
    # Creation timestamps alone are irrelevant; runtime config and filesystem
    # layer identities must actually match before claiming compatible content.
    return all(old.get(k)==new.get(k) for k in ['RootFS','Config','Architecture','Os'])


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not 1<=args.workers<=4:raise ValueError('Bounded compute allocation required')
    os.umask(0o077);args.output.mkdir(parents=True,exist_ok=True)
    recipes=sorted(args.source.glob('*/identity.json'))
    def build(path):
        key=path.parent.name;identity=json.loads(path.read_text());recipe=(path.parent/'Dockerfile').read_text()
        if hashlib.sha256(recipe.encode()).hexdigest()!=identity['recipe_sha256']:raise ValueError('Saved recipe hash differs')
        directory=args.output/key;directory.mkdir(exist_ok=True)
        done=directory/'restored.json'
        if done.exists():return json.loads(done.read_text())
        try:
            old=json.loads((path.parent/'inspect.stdout').read_text())[0]
            pinned,base=pin_original_base(recipe,(path.parent/'build.stderr').read_text(errors='replace'))
            (directory/'Dockerfile').write_text(pinned)
            if shutil.disk_usage('/').free<30*1024**3:raise RuntimeError('Root disk below30GiB recovery reserve')
            tag='moa-verified-recovered-'+key[:24]
            print('[restore] build '+key,flush=True)
            with (directory/'build.log').open('wb') as log:
                result=subprocess.run(['docker','build','-t',tag,str(directory)],stdout=log,stderr=subprocess.STDOUT,timeout=7200)
            if result.returncode:raise RuntimeError('Dependency build failed; see build.log')
            new=json.loads(subprocess.check_output(['docker','image','inspect',tag],text=True,timeout=30))[0]
            write(directory/'inspect.json',new)
            archive=directory/'image.tar';temporary=directory/'image.tar.partial'
            subprocess.run(['docker','image','save','-o',str(temporary),tag],check=True,timeout=3600)
            temporary.replace(archive)
            result={'recipe_sha256':key,'original_image':identity['image'],'restored_image':new['Id'],
                'original_base_digest':base,'same_image_id':identity['image']==new['Id'],
                'runtime_content_equivalent':equivalent(old,new),'backup':str(archive),'backup_bytes':archive.stat().st_size,
                'source_recipe_sha256':hashlib.sha256(recipe.encode()).hexdigest(),'build_recipe_sha256':hashlib.sha256(pinned.encode()).hexdigest(),
                'no_model_calls':True,'no_benchmark_tasks_executed':True}
            write(done,result);print('[restore] exported '+key+' identity_match='+str(result['same_image_id'])+' content_match='+str(result['runtime_content_equivalent']),flush=True)
            return result
        except Exception as error:
            result={'recipe_sha256':key,'status':'failed','error_type':type(error).__name__,'error':str(error)}
            write(directory/'failure.json',result);print('[restore] failed '+key+': '+str(error),flush=True);return result
    records=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(build,p) for p in recipes]):
            records.append(future.result());write(args.output/'progress.json',{'planned':len(recipes),'finished':len(records),'records':records})
    valid=[r for r in records if r.get('restored_image')]
    same=all(r.get('same_image_id') for r in valid)
    summary={'planned':len(recipes),'restored':len(valid),'all_original_ids_present':len(valid)==len(recipes) and same,
        'all_runtime_content_equivalent':len(valid)==len(recipes) and all(r.get('runtime_content_equivalent') for r in valid),
        'status':'original_identity_restored' if len(valid)==len(recipes) and same else 'prepared_requires_identity_review',
        'new_model_calls':0,'experiments_resumed':False,'frozen_configs_changed':False}
    write(args.output/'summary.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
