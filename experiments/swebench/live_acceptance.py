"""Opt-in real Docker/common-loop/official CLI synthetic acceptance, no search.

All fixture tests, native datasets, submitted patches and CLI logs stay private.
Only the summary contains public acceptance results. Run from repository root.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import socket
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import uuid

from utility_harness.adapters.swebench import SWEBenchAdapter, STANDARD
from utility_harness.adapters.swebench_runtime import DockerRepository, container_name
from utility_harness.adapters.swebench_scoring import OfficialScorer
from utility_harness.core.contracts import AgentHooks
from utility_harness.core.harness import Harness
from utility_harness.core.model import ScriptedModel


def run(command, **kwargs):
    return subprocess.run(command, check=True, capture_output=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--summary', type=Path, required=True)
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    private = runtime / 'private' / ('acceptance-' + uuid.uuid4().hex)
    private.mkdir(mode=0o700, parents=True)
    image = run(['docker', 'image', 'inspect', 'utility-swe-dependencies:20261106',
                 '--format', '{{.Id}}']).stdout.decode().strip()
    # Export the entire merged filesystem; no deletion-only sanitization claim.
    audit_name = 'swe-audit-' + uuid.uuid4().hex
    run(['docker', 'create', '--name', audit_name, image])
    try:
        snapshot = run(['docker', 'export', audit_name]).stdout
    finally:
        run(['docker', 'rm', audit_name])
    with tarfile.open(fileobj=io.BytesIO(snapshot)) as archive:
        names = archive.getnames()
        forbidden = [n for n in names if n == 'testbed' or '.git' in Path(n).parts
                     or n.startswith(('root/.aws', 'root/.config/gcloud', 'root/.ssh',
                                      'root/.cache/huggingface', 'swebench', 'eval.sh'))]
        assert not forbidden, 'Dependency filesystem audit failed'
    package_manifest = run(['docker', 'run', '--rm', '--network=none', image,
        'sh', '-c', 'dpkg-query -W && python -m pip freeze']).stdout.decode()
    (runtime / 'dependency-packages.txt').write_text(package_manifest)
    repo = private / 'repository'
    repo.mkdir()
    (repo / 'answer.py').write_text('def answer():\n    return 0\n')
    run(['git', 'init', str(repo)])
    run(['git', '-C', str(repo), 'add', '.'])
    run(['git', '-C', str(repo), '-c', 'user.name=fixture', '-c',
         'user.email=fixture@localhost', 'commit', '-m', 'synthetic base'])
    base = run(['git', '-C', str(repo), 'rev-parse', 'HEAD']).stdout.decode().strip()
    # Evaluator-only fixture image; NEVER used as the agent dependency image.
    context = private / 'evaluator-image'
    context.mkdir()
    (context / 'Dockerfile').write_text('FROM utility-swe-dependencies:20261106\nCOPY repository /testbed\nWORKDIR /testbed\n')
    import shutil
    shutil.copytree(repo, context / 'repository')
    (context / 'repository' / 'test_answer.py').write_text(
        'from answer import answer\ndef test_answer():\n    assert answer() == 42\n')
    evaluator_image = 'utility-swe-synthetic-evaluator:' + uuid.uuid4().hex
    built = run(['docker', 'build', '-t', evaluator_image, str(context)])
    (private / 'build.log').write_bytes(built.stdout + built.stderr)
    evaluator_image = run(['docker', 'image', 'inspect', evaluator_image,
                           '--format', '{{.Id}}']).stdout.decode().strip()
    native = dict(instance_id='synthetic__fixture-1', repo='synthetic/fixture',
        base_commit=base, problem_statement='Change answer() to return 42.', version='1',
        image=evaluator_image, eval_script='cd /testbed\necho ">>>>> Start Test Output"\npython -m pytest -rA test_answer.py\necho ">>>>> End Test Output"',
        log_parser='parse_log_pytest', eval_type='pass_and_fail',
        FAIL_TO_PASS=['test_answer.py::test_answer'], PASS_TO_PASS=[], patch='', test_patch='')
    scorer = OfficialScorer(checkout=runtime / 'scorer', python=runtime / 'venv/bin/python',
        private_root=private / 'grades', rows=[native], dataset_revision='synthetic-fixture')
    config = dict(dataset=STANDARD, split='train', partition='search',
        dataset_revision='synthetic-fixture', case_ids=[native['instance_id']],
        runtime=dict(image=image, checkouts={'synthetic/fixture': str(repo)}, command_timeout=1))
    adapter = SWEBenchAdapter(config, rows=[native], scorer=scorer)
    adapter.preflight()
    attempt = 'synthetic-' + uuid.uuid4().hex
    episode = adapter.open(adapter.cases()[0], None, attempt)
    try:
        model = ScriptedModel([dict(role='assistant', content='', tool_calls=[dict(
            id='edit', type='function', function=dict(name='edit', arguments=json.dumps(dict(
                path='answer.py', content='def answer():\n    return 42\n'))))]),
            dict(role='assistant', content='done')])
        trace = Harness(model, AgentHooks()).run(episode.initial_messages, episode.tools,
                                                episode.execute, episode.should_stop)
        patch = episode.repository.patch()
        result = episode.score(trace)
        assert result['utility'] == 1.0, result
    finally:
        episode.close()
    # Direct official invocation, separate fresh private cwd, identical patch/row.
    direct = private / 'direct'
    direct.mkdir(mode=0o700)
    (direct / 'dataset.json').write_text(json.dumps([native]))
    (direct / 'predictions.jsonl').write_text(json.dumps(dict(instance_id=native['instance_id'],
        model_name_or_path='direct', model_patch=patch)) + '\n')
    run_id = 'direct-' + uuid.uuid4().hex
    command = [str(runtime / 'venv/bin/python'), '-m', 'swebench.harness.run_evaluation',
        '--dataset_name', str(direct / 'dataset.json'), '--predictions_path', str(direct / 'predictions.jsonl'),
        '--run_id', run_id, '--max_workers', '1', '--timeout', '60']
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'DOCKER_HOST') if k in os.environ}
    env['PYTHONPATH'] = str(runtime / 'scorer')
    completed = run(command, cwd=direct, env=env, timeout=180)
    (direct / 'stdout').write_bytes(completed.stdout)
    (direct / 'stderr').write_bytes(completed.stderr)
    report = json.loads((direct / 'logs/evaluation' / run_id / 'direct' /
                         native['instance_id'] / 'report.json').read_text())
    assert report[native['instance_id']]['resolved'] == result['native']['resolved']
    # Actual timeout, cleanup and task reset in a fresh offline container.
    second = adapter.open(adapter.cases()[0], None, attempt + '-reset')
    try:
        assert second.repository.shell('python -c "from answer import answer; assert answer() == 0"')['exit_code'] == 0
        assert second.repository.shell('sleep 10')['exit_code'] == 137
    finally:
        second.close()
        adapter.cleanup(None, attempt + '-reset')
    assert run(['docker', 'ps', '-aq', '--filter', 'name=' + container_name(attempt)]).stdout.strip() == b''
    summary = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
        compute_host=socket.gethostname(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        official_scorer_revision=scorer.fingerprint['evaluator_revision'],
        package_manifest_sha256=hashlib.sha256(package_manifest.encode()).hexdigest(),
        synthetic=True, official_patch_parity='passed', native_resolved=True,
        timeout_cleanup='passed', fresh_task_reset='passed', dependency_filesystem_audit='passed',
        dependency_image=image, tool_calls=trace['executed_tool_calls'], usage=model.usage,
        private_evidence=str(private), real_benchmark_nonempty_patch='blocked_missing_v5_task_assets')
    args.summary.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
