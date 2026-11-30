"""Fail-closed dependency-version audit of rebuilt dependency-only SWE images.

This never asserts bitwise identity or rewrites an old image ID. Collection runs
with no network and no host mounts. Version evidence is kept separately from
unknown base-tooling versions and binary/content equivalence.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import yaml


def normalize(name):return re.sub(r'[-_.]+','-',name).lower()


def recipe_locks(text):
    match=re.search(r'\n(name: testbed\n.*?)(?:\nEOF_DEPENDENCY_\d+)',text,re.S)
    if not match:raise ValueError('No recognized explicit testbed environment block')
    environment=yaml.safe_load(match[1]);conda={};pip={};unknown=[]
    for item in environment['dependencies']:
        if isinstance(item,str):
            parts=item.split('=')
            if len(parts)!=3 or not all(parts):unknown.append(item)
            else:conda[parts[0]]={'version':parts[1],'build':parts[2]}
        elif isinstance(item,dict) and set(item)=={'pip'}:
            for requirement in (item['pip'] or []):
                parts=requirement.split('==')
                if len(parts)!=2 or not all(parts):unknown.append(requirement)
                else:pip[normalize(parts[0])]=parts[1]
        else:unknown.append(str(item))
    return {'conda':conda,'pip':pip,'unlocked_specs':unknown,
            'shell_recipe_sha256':hashlib.sha256((text[:match.start(1)]+text[match.end(1):]).encode()).hexdigest()}


def apt_versions(log):
    return {name:version for name,version in re.findall(r'Setting up ([^\s]+) \(([^)]+)\)',log)}


def old_pip_versions(log):
    versions={}
    for line in log.splitlines():
        match=re.search(r'Requirement already satisfied: ([A-Za-z0-9_.-]+).*? in .*? \(([^()]*)\)',line)
        if match:versions[normalize(match[1])]=match[2]
        if 'Successfully installed ' in line:
            for token in line.split('Successfully installed ',1)[1].split():
                match=re.fullmatch(r'(.+)-([0-9][A-Za-z0-9_.+!-]*)',token)
                if match:versions[normalize(match[1])]=match[2]
    return versions


def compare_versions(locks,manifest,expected_apt):
    mismatches=[];unknown=list(locks['unlocked_specs']);overridden=[]
    distributions={normalize(p['name']):p for p in manifest['python_distributions']}
    actual={p['name']:p for p in manifest['conda_testbed']}
    for name,expected in locks['conda'].items():
        found=actual.get(name)
        if found is None or any(found.get(k)!=expected[k] for k in ('version','build')):
            mismatches.append({'kind':'conda','name':name,'expected':expected,'actual':found})
    for name in sorted(set(actual)-set(locks['conda'])):
        normalized=normalize(name);distribution=distributions.get(normalized)
        if normalized in locks['pip'] and distribution is not None and distribution['version']==locks['pip'][normalized] and (normalized in actual[name].get('python_distribution_names',[]) or actual[name].get('files_count')==0):
            overridden.append({'conda_name':name,'stale_conda_version':actual[name]['version'],
                'effective_distribution':distribution['name'],'effective_version':distribution['version'],
                'evidence':'same-name distribution explicitly installed by pinned pip; conda record not used as effective Python version'})
        elif normalized in locks.get('old_pip_evidence',{}) and distribution is not None and distribution['version']==locks['old_pip_evidence'][normalized] and actual[name]['version']==distribution['version']:
            overridden.append({'conda_name':name,'effective_version':distribution['version'],'evidence':'original build pip metadata records effective version; conda name/version match'})
        else:unknown.append('unlocked extra testbed conda package: '+name)

    distributions={normalize(p['name']):p for p in manifest['python_distributions']}
    for name,version in locks['pip'].items():
        found=distributions.get(name)
        if found is None or found['version']!=version:
            mismatches.append({'kind':'pip','name':name,'expected':version,'actual':found})
    for name,found in distributions.items():
        if name not in locks['pip'] and not found.get('conda_owners'):
            if locks.get('old_pip_evidence',{}).get(name)!=found['version']:
                unknown.append('unlocked Python distribution: '+name+'=='+found['version'])
    if not expected_apt:unknown.append('no attributable original apt package versions')
    for name,version in expected_apt.items():
        found=manifest['dpkg'].get(name)
        if found!=version:mismatches.append({'kind':'apt','name':name,'expected':version,'actual':found})
    for name in sorted(set(manifest['dpkg'])-set(expected_apt)):
        unknown.append('unattributed OS package: '+name+'=='+manifest['dpkg'][name])
    return {'locked_runtime_dependencies_equivalent':not mismatches and not unknown,
            'version_mismatches':mismatches,'unknown_runtime_dependencies':unknown,'pip_overridden_or_log_proven_conda_metadata':overridden,
            'declared_conda_count':len(locks['conda']),'declared_pip_count':len(locks['pip']),
            'original_apt_setup_count':len(expected_apt)}


COLLECTOR=r'''
import email.parser,glob,json,pathlib,subprocess
root=pathlib.Path('/opt/miniconda3/envs/testbed')
conda=[];owners={}
for path in sorted((root/'conda-meta').glob('*.json')):
    value=json.loads(path.read_text());item={k:value.get(k) for k in ('name','version','build','channel','sha256','md5')}
    item['files_count']=len(value.get('files',[]))
    item['python_distribution_names']=sorted({member.rsplit('/',2)[-2].removesuffix('.dist-info').rsplit('-',1)[0].replace('_','-').lower() for member in value.get('files',[]) if member.endswith('.dist-info/METADATA')})
    conda.append(item)
    for member in value.get('files',[]):
        if member.endswith('/METADATA') or member.endswith('/PKG-INFO'):
            owners.setdefault(member,[]).append(value['name'])
distributions=[]
for pattern in ['lib/python*/site-packages/*.dist-info/METADATA','lib/python*/site-packages/*.egg-info/PKG-INFO']:
    for path in sorted(root.glob(pattern)):
        metadata=email.parser.BytesParser().parsebytes(path.read_bytes())
        distributions.append({'name':metadata['Name'],'version':metadata['Version'],'metadata':str(path.relative_to(root)),'conda_owners':owners.get(str(path.relative_to(root)),[])})
base=[]
for path in sorted(pathlib.Path('/opt/miniconda3/conda-meta').glob('*.json')):
    value=json.loads(path.read_text());base.append({k:value.get(k) for k in ('name','version','build','sha256','md5')})
result=subprocess.run(['dpkg-query','-W','-f','${binary:Package}\t${Version}\n'],capture_output=True,text=True,check=True)
dpkg=dict(line.split('\t',1) for line in result.stdout.splitlines())
print(json.dumps({'conda_testbed':conda,'python_distributions':distributions,'conda_base':base,'dpkg':dpkg,'network':'none','host_mounts':False}))
'''


def collect(image):
    command=['docker','run','--rm','--network','none','--read-only','--cap-drop','ALL',
             '--security-opt','no-new-privileges','--pids-limit','64','--workdir','/',
             '--entrypoint','/opt/miniconda3/bin/python',image,'-c',COLLECTOR]
    result=subprocess.run(command,capture_output=True,text=True,timeout=120,check=True)
    return json.loads(result.stdout)


def collect_base_dpkg(root,pinned):
    folder=root/'equivalence-evidence/base-dpkg';folder.mkdir(parents=True,exist_ok=True)
    path=folder/(hashlib.sha256(pinned.encode()).hexdigest()+'.json')
    if path.exists():return json.loads(path.read_text())
    command=['docker','run','--rm','--network','none','--read-only','--cap-drop','ALL',
             '--security-opt','no-new-privileges','--entrypoint','/usr/bin/dpkg-query',pinned,
             '-W','-f','${binary:Package}\t${Version}\n']
    result=subprocess.run(command,capture_output=True,text=True,timeout=60,check=True)
    value=dict(line.split('\t',1) for line in result.stdout.splitlines())
    path.write_text(json.dumps(value,indent=2));return value


def same_recipe_except_base(original, rebuilt):
    def canonical(text):
        out=[];after_from=False
        for line in text.splitlines():
            if line.startswith('FROM '):
                out.append('FROM_PINNED_BASE');after_from=True;continue
            if after_from and not line.strip():continue
            after_from=False;out.append(line)
        return out
    return canonical(original)==canonical(rebuilt)


def audit_one(root,key):
    original=root/'input-catalog'/key;rebuilt=root/'images'/key
    old=json.loads((original/'inspect.stdout').read_text())[0]
    restored=json.loads((rebuilt/'restored.json').read_text())
    new=json.loads((rebuilt/'inspect.json').read_text())
    recipe=(original/'Dockerfile').read_text()
    original_recipe_hash_matches=hashlib.sha256((original/'Dockerfile').read_bytes()).hexdigest()==key
    recipe_equivalent=same_recipe_except_base(recipe,(rebuilt/'Dockerfile').read_text())
    locks=recipe_locks(recipe)
    locks['old_pip_evidence']=old_pip_versions((original/'build.stderr').read_text(errors='replace'))
    # An original apt log is transferable only when that exact original apt
    # layer is shared; matching a textual command alone is insufficient.
    apt={};donors=[]
    for donor in (root/'input-catalog').iterdir():
        versions=apt_versions((donor/'build.stderr').read_text(errors='replace'))
        if not versions:continue
        info=json.loads((donor/'inspect.stdout').read_text())[0]
        if old['RootFS']['Layers'][:2]==info['RootFS']['Layers'][:2]:
            if apt and apt!=versions:raise ValueError('Conflicting original apt versions')
            apt=versions;donors.append(donor.name)
    setup_count=len(apt)
    base_dpkg=collect_base_dpkg(root,restored['original_base_digest'])
    expected_apt=dict(base_dpkg);expected_apt.update(apt)
    out=rebuilt/'equivalence';out.mkdir(exist_ok=True)
    manifest=collect(new['Id']);(out/'package-manifest.json').write_text(json.dumps(manifest,indent=2))
    result=compare_versions(locks,manifest,expected_apt)
    result['original_apt_setup_count']=setup_count
    result['base_dpkg_count']=len(base_dpkg)
    result['expected_total_dpkg_count']=len(expected_apt)
    result.update(recipe_sha256=key,original_recipe_sha256=key,original_image=old['Id'],rebuilt_image=new['Id'],old_image=old['Id'],new_image=new['Id'],
        original_recipe_hash_matches=original_recipe_hash_matches,recipe_diff_only_base_pin=recipe_equivalent,
        bitwise_equivalent=old['Id']==new['Id'],same_config=old['Config']==new['Config'],Config_equal=old['Config']==new['Config'],
        same_rootfs=old['RootFS']==new['RootFS'],original_base_digest=restored['original_base_digest'],pinned_base=restored['original_base_digest'],base_layer_equal=old['RootFS']['Layers'][0]==new['RootFS']['Layers'][0],
        original_apt_log_donors=donors,
        base_tooling_provenance={'release':'Miniconda3-py311_23.11.0-2-Linux-x86_64.sh','identity_kind':'fixed upstream installer release, not bitwise checksum','old_base_manifest_captured':False,'new_base_packages':manifest['conda_base']},
        equivalence_scope='locked /opt/miniconda3/envs/testbed dependencies and original apt transaction versions only',
        decision='reject-pending-complete-old-dependency-evidence',dependency_version_equivalent=False,cache_migration_authorized=False,
        no_model_calls=True,no_benchmark_tasks_executed=True)
    known_installer="https://repo.anaconda.com/miniconda/Miniconda3-py311_23.11.0-2-Linux-x86_64.sh" in recipe
    no_base_upgrade=not re.search(r'conda\s+(?:update|install)|pip\s+install',recipe)
    # Dependencies inside the YAML are handled above; outside it the audited
    # recipe uses only base installer/init/config and env create/activate.
    result['base_tooling_provenance']['no_base_upgrade_commands']=no_base_upgrade
    result['dependency_version_equivalent']=bool(result['locked_runtime_dependencies_equivalent'] and result['same_config'] and result['base_layer_equal'] and known_installer and no_base_upgrade and original_recipe_hash_matches and recipe_equivalent)
    result['decision']='dependency-version-equivalent-not-bitwise' if result['dependency_version_equivalent'] else 'reject-version-differences-or-unknowns'
    result['status']=result['decision']
    if not known_installer or not no_base_upgrade:result['unknown_runtime_dependencies'].append('unrecognized base installer or base upgrade command')
    if not original_recipe_hash_matches or not recipe_equivalent:result['unknown_runtime_dependencies'].append('recipe integrity mismatch or changes beyond base pin')

    (out/'certificate.json').write_text(json.dumps(result,indent=2))
    return {k:result[k] for k in ['recipe_sha256','status','declared_conda_count','declared_pip_count','original_apt_setup_count','version_mismatches','unknown_runtime_dependencies']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--limit',type=int,default=1);parser.add_argument('--workers',type=int,default=1);a=parser.parse_args()
    keys=sorted(p.parent.name for p in (a.root/'images').glob('*/restored.json'))[:a.limit]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results=list(pool.map(lambda key:audit_one(a.root,key),keys))
    (a.root/'dependency-version-audit-summary.json').write_text(json.dumps(results,indent=2))
    for result in results:print(json.dumps(result),flush=True)
if __name__=='__main__':main()
