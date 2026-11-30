"""Run three predetermined real training tasks with clean dependency images.

Run on the compute node where native gold/empty acceptance was performed. This
is a bounded integration pilot, not a formal search or heldout evaluation.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from utility_harness.adapters.swebench import SWEBenchAdapter, SWEGYM
from utility_harness.adapters.swebench_scoring import OfficialScorer
from utility_harness.core.contracts import AgentHooks
from utility_harness.core.harness import Harness
from utility_harness.core.model import Model

DATA_REVISION = 'bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb'


def run(command, **kwargs):
    return subprocess.run(command, check=True, capture_output=True, timeout=600, **kwargs)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--private', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--model-key', default='qwen38_27b')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    os.umask(0o077)
    acceptance = json.loads((args.private / 'native-smoke-summary.json').read_text())
    if not acceptance['accepted']:
        raise ValueError('Real native gold/empty acceptance must pass before pilot')
    # These three tasks were fixed before any model outcomes, in the first
    # metadata-compatible export. Later addition of case-mapped MONAI rows must
    # not silently change an already registered pilot cohort.
    pilot_ids = {'bokeh__bokeh-12779', 'bokeh__bokeh-12841', 'bokeh__bokeh-12867'}
    rows = sorted((row for row in json.loads((args.private / 'protocol-v2/search.json').read_text())
                   if row['instance_id'] in pilot_ids), key=lambda row: row['instance_id'])
    if len(rows) != 3:
        raise ValueError('The predetermined three-task pilot cohort is unavailable')
    route = json.loads(args.models.read_text())['models'][args.model_key]
    if route['status'] != 'ready':
        raise ValueError('Pilot model route must be ready')
    model_config = dict(route['base_model'])
    model_config.update(max_model_calls=12, max_tokens=4096, max_retries=1)
    os.environ[model_config['base_url_env']] = route['endpoint']
    os.environ[model_config['api_key_env']] = route.get('api_key_value', 'unused-local-placeholder')
    pilot = args.private / ('pilot-' + uuid.uuid4().hex)
    pilot.mkdir(mode=0o700)
    sys.path.insert(0, str((args.private / 'evaluator').resolve()))
    from swebench.harness.test_spec import make_test_spec
    from swebench.harness.docker_build import build_env_images
    import docker
    previous_directory = Path.cwd()
    os.chdir(pilot)
    try:
        # Each issue can have different historical dependencies despite sharing
        # its repository/version. Prepare all three genuine environment layers.
        _, failed = build_env_images(docker.from_env(), rows, max_workers=3)
        if failed:
            raise RuntimeError('Official dependency environment build failed')
    finally:
        os.chdir(previous_directory)
    images, checkouts, audits = {}, {}, []
    for row in rows:
        spec = make_test_spec(row)
        # This is the dependency-only environment layer, not the private
        # instance/grading image. Bind by immutable local digest.
        image = json.loads(run(['docker', 'image', 'inspect', spec.env_image_key]).stdout)[0]
        digest = image['Id']
        # BuildKit treats a bare sha256:ID FROM as a Docker Hub repository.
        # Use a task-private local tag bound to the inspected immutable ID.
        parent_tag = 'moa-swegym-env-' + digest.split(':')[1] + ':audited'
        run(['docker', 'tag', digest, parent_tag])
        context = pilot / row['instance_id']
        context.mkdir()
        (context / 'Dockerfile').write_text('FROM ' + parent_tag + '\n'
            'ENV PATH=/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:$PATH\n'
            'RUN rm -f /root/setup_env.sh && test ! -e /testbed/.git && '
            'test -z "$(find /testbed -mindepth 1 -print -quit)"\n')
        built = 'swegym-agent-' + pilot.name + '-' + row['instance_id']
        build_env = dict(os.environ, DOCKER_BUILDKIT='0')
        try:
            run(['docker', 'build', '--pull=false', '-t', built, str(context)], env=build_env)
        except subprocess.CalledProcessError as failure:
            (context / 'build.stdout').write_bytes(failure.stdout or b'')
            (context / 'build.stderr').write_bytes(failure.stderr or b'')
            raise
        parent_after = json.loads(run(['docker', 'image', 'inspect', parent_tag]).stdout)[0]['Id']
        if parent_after != digest:
            raise ValueError('Dependency image parent tag changed while building')
        info = json.loads(run(['docker', 'image', 'inspect', built]).stdout)[0]
        images[row['instance_id']] = info['Id']
        checkout = pilot / ('repository-' + row['repo'].replace('/', '__'))
        if not checkout.exists():
            run(['git', 'clone', '--no-checkout', '--filter=blob:none',
                 'https://github.com/' + row['repo'] + '.git', str(checkout)])
        run(['git', '-C', str(checkout), 'cat-file', '-e', row['base_commit'] + '^{commit}'])
        # Force acquisition of source blobs before offline episode launch.
        with (context / 'base.tar').open('wb') as archive:
            subprocess.run(['git', '-C', str(checkout), 'archive', row['base_commit']],
                           stdout=archive, stderr=subprocess.PIPE, check=True, timeout=600)
        checkouts[row['repo']] = str(checkout)
        audits.append(dict(case_id=row['instance_id'], environment_image=digest,
                           agent_image=info['Id'], no_grading_instance_layer=True,
                           source_commit=row['base_commit']))
    (pilot / 'image-audit.json').write_text(json.dumps(audits, indent=2))

    def attempt(row):
        scorer = OfficialScorer(checkout=args.private / 'evaluator', python=sys.executable,
            private_root=pilot / ('grades-' + row['instance_id']), rows=[row],
            dataset_revision=DATA_REVISION, profile='swegym-legacy')
        adapter = SWEBenchAdapter(dict(dataset=SWEGYM, split='train', partition='search',
            dataset_revision=DATA_REVISION, case_ids=[row['instance_id']],
            agent_timeout_seconds=1200, runtime=dict(images=images, checkouts=checkouts,
            memory='8g', cpus=2, command_timeout=90)), rows=[row], scorer=scorer)
        adapter.preflight()
        model = Model(dict(model_config))
        resource = pilot.name + '-' + row['instance_id']
        episode = adapter.open(adapter.cases()[0], None, resource)
        trace, error = {}, None
        try:
            try:
                trace = Harness(model, AgentHooks(), max_rounds=12).run(
                    episode.initial_messages, episode.tools, episode.execute, episode.should_stop)
            except Exception as failure:
                error = type(failure).__name__
            result = episode.score(trace)
            (pilot / (row['instance_id'] + '.trace.json')).write_text(json.dumps(trace))
        finally:
            episode.close()
            adapter.cleanup(None, resource)
        return dict(case_id=row['instance_id'], model_error=error, usage=model.usage,
            usage_complete=not model.usage['usage_missing'],
            model_api_call_count=model.usage['model_api_call_count'],
            native=result['native'], utility=result['utility'],
            requested_tool_calls=trace.get('requested_tool_calls', 0),
            executed_tool_calls=trace.get('executed_tool_calls', 0))

    def safe_attempt(row):
        try:
            result = attempt(row)
        except Exception as failure:
            result = dict(case_id=row['instance_id'], infrastructure_error=type(failure).__name__)
        (pilot / (row['instance_id'] + '.result.json')).write_text(json.dumps(result, indent=2))
        return result

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(safe_attempt, rows))
    summary = dict(protocol='swegym-dev-verified-v2', not_formal=True, model_key=args.model_key,
        model=model_config['model'], allocation=os.environ['SLURM_JOB_ID'],
        case_selection='Bokeh 12779/12841/12867 fixed before outcomes in initial eligible export',
        concurrency=3, results=results, private_evidence=str(pilot),
        integration_passed=all('infrastructure_error' not in result and
            result['model_error'] is None and
            result['usage_complete'] and result['model_api_call_count'] > 0 and
            result['native']['scoring_error'] is None for result in results))
    (args.private / 'three-task-pilot-summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
