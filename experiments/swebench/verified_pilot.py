"""Compute-only search-task preparation, native acceptance and bounded v3 pilot.

Only the first three frozen search IDs are executed. No validation/test grading
or model outcomes enter this diagnostic, and it cannot release formal runs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid
from urllib.request import Request, urlopen

from utility_harness.adapters.swebench import SWEBenchAdapter, VERIFIED, VERIFIED_PARTITION_PROTOCOL
from utility_harness.adapters.swebench_runtime import DockerRepository
from utility_harness.adapters.swebench_scoring import OfficialScorer
from utility_harness.core.contracts import AgentHooks
from utility_harness.core.harness import Harness
from utility_harness.core.model import Model


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def command(args, evidence, timeout=1800, env=None):
    with evidence.with_suffix('.stdout').open('wb') as stdout, evidence.with_suffix('.stderr').open('wb') as stderr:
        result = subprocess.run(args, stdout=stdout, stderr=stderr, timeout=timeout, env=env)
    result.check_returncode()
    return evidence.with_suffix('.stdout').read_bytes()


def dependency_dockerfile(text):
    # The canonical v5 recipe separates dependency and repository setup into
    # heredoc RUN blocks. Never derive an agent image from a grading image.
    blocks = list(re.finditer(r'^RUN <<([^\s]+)\s*\n', text, re.MULTILINE))
    for block in blocks:
        delimiter = block.group(1)
        end = re.search(r'^' + re.escape(delimiter) + r'\s*$', text[block.end():], re.MULTILINE)
        if end is None:
            raise ValueError('Unclosed official Dockerfile heredoc')
        body = text[block.end():block.end() + end.start()]
        if re.search(r'\bgit\s+clone\b', body):
            prefix = text[:block.start()]
            if 'conda env create' not in prefix or re.search(r'\bgit\s+(?:clone|checkout|reset)\b', prefix):
                raise ValueError('Dependency prefix includes repository setup or lacks pinned environment')
            return (prefix + '\nENV PATH=/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:$PATH\n'
                'RUN rm -f /root/environment.yml /root/setup_env.sh && '
                'mkdir -p /testbed && test -z "$(find /testbed -mindepth 1 -print -quit)"\n'
                'WORKDIR /testbed/\n')
    raise ValueError('Official recipe has no isolated repository setup block')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--stage', choices=['prepare', 'native', 'pilot'], required=True)
    parser.add_argument('--private', type=Path, required=True)
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--scorer', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--model-key', default='qwen38_27b')
    parser.add_argument('--endpoint', help='Explicit dedicated service endpoint for the model pilot')
    parser.add_argument('--wait-model-seconds', type=int, default=1800)
    parser.add_argument('--source-revision', default='6cc9e5b')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = json.loads(args.manifest.read_text())
    selected_ids = manifest['partitions']['search'][:3]
    search_rows = json.loads((args.private / 'search.json').read_text())
    rows = [row for row in search_rows if row['instance_id'] in selected_ids]
    if len(rows) != 3 or manifest['protocol'] != VERIFIED_PARTITION_PROTOCOL:
        raise ValueError('Frozen v3 three-search-task cohort required')
    identity = dict(protocol=manifest['protocol'], manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        source_revision=args.source_revision, case_ids=selected_ids, selection='First three frozen search IDs before outcomes',
        allocation=os.environ['SLURM_JOB_ID'], stage=args.stage, not_formal=True,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(args.output / (args.stage + '-identity.json'), identity)
    if args.stage != 'prepare':
        grading_images_path = args.output / 'grading-images.json'
        if args.stage == 'native' and not grading_images_path.exists():
            grading_images = {}
            for row in rows:
                info = json.loads(command(['docker', 'image', 'inspect', row['image']],
                    args.output / (row['instance_id'] + '.grader-inspect')))[0]
                repository = row['image'].rsplit(':', 1)[0]
                matches = [value for value in info['RepoDigests'] if value.split('@')[0] == repository]
                if len(matches) != 1:
                    raise ValueError('Official grading image has no unique registry digest')
                grading_images[row['instance_id']] = dict(reference=matches[0], local_id=info['Id'])
            write(grading_images_path, grading_images)
        grading_images = json.loads(grading_images_path.read_text())
        if set(grading_images) != set(selected_ids):
            raise ValueError('Grading image cohort differs from frozen pilot cohort')
        for row in search_rows:
            if row['instance_id'] in grading_images:
                row['image'] = grading_images[row['instance_id']]['reference']
        identity['grading_images_sha256'] = hashlib.sha256(grading_images_path.read_bytes()).hexdigest()
    scorer = OfficialScorer(checkout=args.scorer, python=sys.executable,
        private_root=args.output / 'grades', rows=search_rows,
        dataset_revision=manifest['dataset_revision'])
    scorer.preflight()
    started = time.monotonic()

    if args.stage == 'prepare':
        checkout = args.output / 'repository-astropy'
        if not checkout.exists():
            command(['git', 'clone', '--no-checkout', '--filter=blob:none',
                     'https://github.com/astropy/astropy.git', str(checkout)], args.output / 'repository-clone')
        def prepare(row):
            ident = row['instance_id']
            directory = args.output / ident
            directory.mkdir(exist_ok=True)
            recipe = dependency_dockerfile((args.tasks / 'tasks' / ident / 'Dockerfile').read_text())
            (directory / 'Dockerfile').write_text(recipe)
            tag = 'moa-verified-v3-agent-' + hashlib.sha256(recipe.encode()).hexdigest()[:24]
            command(['docker', 'build', '-t', tag, str(directory)], directory / 'dependency-build', timeout=2400)
            info = json.loads(command(['docker', 'image', 'inspect', tag], directory / 'dependency-inspect'))[0]
            command(['docker', 'pull', row['image']], directory / 'grader-pull', timeout=2400)
            with (directory / 'base.tar').open('wb') as archive:
                subprocess.run(['git', '-C', str(checkout), 'archive', row['base_commit']],
                               stdout=archive, stderr=subprocess.PIPE, check=True, timeout=600)
            return dict(case_id=ident, agent_image=info['Id'], grader_image=row['image'],
                dependency_recipe_sha256=hashlib.sha256(recipe.encode()).hexdigest(),
                source_commit=row['base_commit'], no_grading_instance_layer=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            audits = list(pool.map(prepare, rows))
        runtime = dict(images={item['case_id']: item['agent_image'] for item in audits},
                       checkouts={'astropy/astropy': str(checkout)}, cpus=2, memory='8g', command_timeout=90)
        DockerRepository.preflight(runtime, rows)
        write(args.output / 'runtime.json', runtime)
        write(args.output / 'prepare-summary.json', dict(**identity, prepared=3, audits=audits,
              elapsed_seconds=time.monotonic() - started, accepted=True))
    elif args.stage == 'native':
        if not json.loads((args.output / 'prepare-summary.json').read_text())['accepted']:
            raise ValueError('Three-task runtime preparation required')
        def grade(row):
            ident = row['instance_id']
            result = dict(case_id=ident, empty=scorer.grade(ident, ''), gold=scorer.grade(ident, row['patch']))
            result['accepted'] = result['empty']['resolved'] is False and result['gold']['resolved'] is True
            write(args.output / (ident + '.native.json'), result)
            return result
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(grade, rows))
        accepted = all(result['accepted'] for result in results)
        write(args.output / 'native-summary.json', dict(**identity, results=results, accepted=accepted,
              elapsed_seconds=time.monotonic() - started))
        if not accepted:
            raise RuntimeError('Real native gold/empty acceptance failed')
    else:
        if not json.loads((args.output / 'native-summary.json').read_text())['accepted']:
            raise ValueError('Three real native gold/empty tasks must pass before model calls')
        route = json.loads(args.models.read_text())['models'][args.model_key]
        if route['status'] != 'ready':
            raise ValueError('Pilot model route not ready')
        model_config = deepcopy(route['base_model'])
        model_config.update(max_model_calls=24, max_tokens=4096, max_retries=1)
        endpoint = (args.endpoint or route['endpoint']).rstrip('/')
        ready_deadline = time.monotonic() + args.wait_model_seconds
        while True:
            try:
                with urlopen(endpoint.removesuffix('/v1') + '/health', timeout=10) as response:
                    if response.status != 200:
                        raise ValueError('Dedicated service health check failed')
                request = Request(endpoint + '/models', headers={
                    'Authorization': 'Bearer ' + route.get('api_key_value', 'unused-local-placeholder')})
                with urlopen(request, timeout=10) as response:
                    served = json.load(response)
                if model_config['model'] not in {item['id'] for item in served['data']}:
                    raise ValueError('Dedicated service model identity differs')
                break
            except Exception as failure:
                if time.monotonic() >= ready_deadline:
                    raise RuntimeError('Dedicated model health/identity gate timed out') from failure
                time.sleep(10)
        identity['model_endpoint'] = endpoint
        identity['model_health_and_identity_passed'] = True
        os.environ[model_config['base_url_env']] = endpoint
        os.environ[model_config['api_key_env']] = route.get('api_key_value', 'unused-local-placeholder')
        runtime = json.loads((args.output / 'runtime.json').read_text())
        config = dict(protocol=VERIFIED_PARTITION_PROTOCOL, verified_partition_manifest=str(args.manifest),
            verified_partition_manifest_sha256=identity['manifest_sha256'], dataset=VERIFIED,
            dataset_revision=manifest['dataset_revision'], split='test', partition='search',
            case_ids=manifest['partitions']['search'], runtime=runtime, agent_timeout_seconds=1800)
        adapter = SWEBenchAdapter(config, rows=search_rows, scorer=scorer)
        DockerRepository.preflight(runtime, rows)
        by_id = {case['id']: case for case in adapter.cases()}
        def attempt(row):
            ident = row['instance_id']
            model, resource = Model(deepcopy(model_config)), 'verified-v3-' + uuid.uuid4().hex
            episode = adapter.open(by_id[ident], None, resource)
            trace, error = {}, None
            try:
                try:
                    trace = Harness(model, AgentHooks(), max_rounds=24).run(
                        episode.initial_messages, episode.tools, episode.execute, episode.should_stop)
                except Exception as failure:
                    error = type(failure).__name__
                result = episode.score(trace)
                write(args.output / (ident + '.trace.json'), trace)
            finally:
                episode.close()
                adapter.cleanup(None, resource)
            output = dict(case_id=ident, model_error=error, usage=model.usage,
                usage_complete=not model.usage['usage_missing'], native=result['native'],
                utility=result['utility'], model_api_call_count=model.usage['model_api_call_count'],
                executed_tool_calls=trace.get('executed_tool_calls', 0))
            write(args.output / (ident + '.pilot.json'), output)
            return output
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(attempt, rows))
        accepted = all(result['model_error'] is None and result['usage_complete'] and
            result['model_api_call_count'] > 0 and result['executed_tool_calls'] > 0 and
            result['native']['scoring_error'] is None for result in results)
        summary = dict(**identity, model=model_config['model'],
            planned=3, scored=sum(result['native']['scoring_error'] is None for result in results),
            usage_complete=all(result['usage_complete'] for result in results), results=results,
            accepted=accepted, elapsed_seconds=time.monotonic() - started)
        write(args.output / 'pilot-summary.json', summary)
        write(args.output / 'summary.json', summary)
        if not accepted:
            raise RuntimeError('Three-task native/model integration gate failed')
    print(json.dumps(dict(stage=args.stage, complete=True, case_ids=selected_ids,
                          elapsed_seconds=time.monotonic() - started)), flush=True)


if __name__ == '__main__':
    main()
