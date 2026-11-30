"""Prepare immutable v3 runtime identities without executing any benchmark task.

Build dependency-only images once per normalized recipe. Freeze all official
grading images by registry manifest HEAD, without downloading their layers.
Local disk admission and bounded parallelism prevent unbounded image pulls.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from experiments.swebench.verified_pilot import command, dependency_dockerfile, write


def normalize_delimiters(recipe):
    names = {}
    def replace(match):
        name = match.group()
        return names.setdefault(name, 'EOF_DEPENDENCY_' + str(len(names)))
    return re.sub(r'EOF_[0-9a-f]+', replace, recipe)


def normalized_recipe(text):
    return normalize_delimiters(dependency_dockerfile(text))


def registry_digest(image):
    if not image.startswith('swebench/') or '@' in image:
        raise ValueError('Expected an official SWE-bench registry tag')
    repository, tag = image.rsplit(':', 1)
    query = urlencode(dict(service='registry.docker.io', scope='repository:' + repository + ':pull'))
    # Anonymous pull token is kept only in memory, never logged or serialized.
    with urlopen('https://auth.docker.io/token?' + query, timeout=30) as response:
        token = json.load(response)['token']
    request = Request('https://registry-1.docker.io/v2/' + repository + '/manifests/' + tag,
        method='HEAD', headers={'Authorization': 'Bearer ' + token,
        'Accept': ', '.join(('application/vnd.oci.image.index.v1+json',
            'application/vnd.docker.distribution.manifest.list.v2+json',
            'application/vnd.oci.image.manifest.v1+json',
            'application/vnd.docker.distribution.manifest.v2+json'))})
    with urlopen(request, timeout=30) as response:
        digest = response.headers['Docker-Content-Digest']
    if not re.fullmatch(r'sha256:[0-9a-f]{64}', digest or ''):
        raise ValueError('Registry returned no immutable official image digest')
    return repository + '@' + digest


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('private', 'tasks', 'manifest', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--minimum-free-gb', type=int, default=100)
    parser.add_argument('--reuse-pilot', type=Path)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not 1 <= args.workers <= 16:
        raise ValueError('Compute allocation and bounded worker count required')
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = json.loads(args.manifest.read_text())
    all_rows = {}
    rows_by_partition = {}
    for name in ('search', 'validation', 'test'):
        rows = json.loads((args.private / (name + '.json')).read_text())
        if {row['instance_id'] for row in rows} != set(manifest['partitions'][name]):
            raise ValueError('Private rows differ from frozen partition')
        rows_by_partition[name] = rows
        all_rows.update((row['instance_id'], row) for row in rows)
    if set(all_rows) != set(manifest['canonical_case_ids']):
        raise ValueError('Full frozen 500-case corpus required')
    root_result = subprocess.check_output(['docker', 'info', '--format', '{{.DockerRootDir}}'], text=True).strip()
    disk_path = root_result if Path(root_result).exists() else '/'
    def admit_disk():
        free = shutil.disk_usage(disk_path).free
        if free < args.minimum_free_gb * 1024**3:
            raise RuntimeError('Docker disk reserve reached; no further image build admitted')
        return free
    recipes, recipe_for_case = {}, {}
    for ident in sorted(all_rows):
        recipe = normalized_recipe((args.tasks / 'tasks' / ident / 'Dockerfile').read_text())
        key = hashlib.sha256(recipe.encode()).hexdigest()
        recipes[key] = recipe
        recipe_for_case[ident] = key
    write(args.output / 'plan.json', dict(cases=500, dependency_recipes=len(recipes),
        workers=args.workers, minimum_free_gb=args.minimum_free_gb,
        no_task_execution=True, no_model_calls=True, no_grading_layer_downloads=True,
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest()))
    print(json.dumps(dict(stage='metadata_preparation', cases=500, dependency_recipes=len(recipes))), flush=True)
    started = time.monotonic()
    reusable_images, reusable_checkouts = {}, {}
    if args.reuse_pilot and (args.reuse_pilot / 'prepare-summary.json').exists():
        prior = json.loads((args.reuse_pilot / 'prepare-summary.json').read_text())
        if prior['manifest_sha256'] != hashlib.sha256(args.manifest.read_bytes()).hexdigest():
            raise ValueError('Pilot cache belongs to another frozen corpus')
        for audit in prior['audits']:
            text = (args.reuse_pilot / audit['case_id'] / 'Dockerfile').read_text()
            key = hashlib.sha256(normalize_delimiters(text).encode()).hexdigest()
            reusable_images[key] = audit['agent_image']
        reusable_checkouts = json.loads((args.reuse_pilot / 'runtime.json').read_text())['checkouts']
    def head(row):
        path = args.output / 'grading_references' / (row['instance_id'] + '.json')
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            record = json.loads(path.read_text())
            if record['original_reference'] != row['image']:
                raise ValueError('Original grading image reference changed')
            return record['reference']
        error = None
        for retry in range(4):
            try:
                reference = registry_digest(row['image'])
                write(path, dict(original_reference=row['image'], reference=reference))
                return reference
            except Exception as failure:
                error = type(failure).__name__
                time.sleep(min(30, 5 * (retry + 1)))
        raise RuntimeError('Official image metadata HEAD failed: ' + row['instance_id'] + ':' + error)
    def build(item):
        key, recipe = item
        directory = args.output / 'dependency_images' / key
        directory.mkdir(parents=True, exist_ok=True)
        complete = directory / 'identity.json'
        if complete.exists():
            record = json.loads(complete.read_text())
            subprocess.run(['docker', 'image', 'inspect', record['image']], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            return record['image']
        if key in reusable_images:
            image = reusable_images[key]
            subprocess.run(['docker', 'image', 'inspect', image], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            write(complete, dict(image=image, recipe_sha256=key, source='reused_clean_native_pilot_image'))
            return image
        admit_disk()
        (directory / 'Dockerfile').write_text(recipe)
        tag = 'moa-verified-v3-dependencies-' + key[:24]
        command(['docker', 'build', '-t', tag, str(directory)], directory / 'build', timeout=3600)
        image = json.loads(command(['docker', 'image', 'inspect', tag], directory / 'inspect'))[0]['Id']
        write(complete, dict(image=image, recipe_sha256=key, disk_free_bytes=admit_disk()))
        return image
    repos = sorted({row['repo'] for row in all_rows.values()})
    def acquire(repo):
        directory = Path(reusable_checkouts.get(repo, args.output / 'repositories' / repo.replace('/', '__')))
        directory.parent.mkdir(exist_ok=True)
        if not directory.exists():
            command(['git', 'clone', '--no-checkout', '--filter=blob:none',
                'https://github.com/' + repo + '.git', str(directory)],
                directory.parent / (repo.replace('/', '__') + '.clone'), timeout=1800)
        # Fetch public base trees before offline agent episodes. Only source
        # archive is exposed; host Git history never enters dependency images.
        for row in sorted((row for row in all_rows.values() if row['repo'] == repo), key=lambda row: row['base_commit']):
            subprocess.run(['git', '-C', str(directory), 'archive', row['base_commit']],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True, timeout=600)
        return str(directory)
    # Independent bounded pools overlap metadata, source acquisition and image
    # builds. Image layers are built at most args.workers at once, never 500.
    with ThreadPoolExecutor(max_workers=args.workers) as metadata_pool, \
         ThreadPoolExecutor(max_workers=args.workers) as image_pool, \
         ThreadPoolExecutor(max_workers=min(4, args.workers)) as source_pool:
        metadata_futures = [metadata_pool.submit(head, all_rows[key]) for key in sorted(all_rows)]
        image_futures = {key: image_pool.submit(build, (key, recipe)) for key, recipe in recipes.items()}
        source_futures = {repo: source_pool.submit(acquire, repo) for repo in repos}
        metadata = [future.result() for future in metadata_futures]
        images = {key: future.result() for key, future in image_futures.items()}
        checkouts = {repo: future.result() for repo, future in source_futures.items()}
    grading = dict(zip(sorted(all_rows), metadata))
    for name, rows in rows_by_partition.items():
        runtime = dict(images={row['instance_id']: images[recipe_for_case[row['instance_id']]] for row in rows},
            checkouts={repo: path for repo, path in checkouts.items() if any(row['repo'] == repo for row in rows)},
            cpus=2, memory='8g', command_timeout=90)
        write(args.output / (name + '.runtime.json'), runtime)
        enriched = deepcopy(rows)
        for row in enriched:
            row['image'] = grading[row['instance_id']]
        write(args.output / (name + '.scorer.json'), enriched)
    write(args.output / 'summary.json', dict(complete=True, cases=500, dependency_images=len(images),
        no_task_execution=True, no_model_calls=True, no_grading_layer_downloads=True,
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        elapsed_seconds=time.monotonic() - started, disk_free_bytes=admit_disk(),
        allocation=os.environ['SLURM_JOB_ID']))
    print(json.dumps(dict(complete=True, cases=500, dependency_images=len(images))), flush=True)


if __name__ == '__main__':
    main()
