"""Real Docker/Harbor verification, common loop/hooks, timeout and killed-worker cleanup.

A scripted model makes this environment acceptance, never target-model acceptance.
"""
import argparse
from copy import deepcopy
import json
import multiprocessing
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time
import uuid

from utility_harness.adapters.tb2 import TB2Adapter
from utility_harness.core.harness import Harness
from utility_harness.core.model import ScriptedModel
from utility_harness.core.worker import HookWorker
from utility_harness.storage import write

SYNTHETIC_IMAGE = 'ubuntu@sha256:fe81560990fae86dc4743202b2cb4d3df98d0bcf949173cecef15ce1127ef852'
HOOKS = '''from utility_harness.core.contracts import AgentHooks, Decision
class Hooks(AgentHooks):
    def build_system_prompt(self, prompt, context):
        return prompt + ' Synthetic hook active.'
    def prepare_model_context(self, messages, context):
        messages[0]['content'] += ' Synthetic context hook active.'
        return messages
    def before_tool_call(self, call, context):
        return Decision(call['id'] != 'deny', 'synthetic policy')
    def after_tool_result(self, result, context):
        result['content'] = 'Synthetic observation hook active.'
        return result
    def before_final_answer(self, answer, context):
        return answer + ' Synthetic final hook active.'
def build_hooks(config):
    return Hooks()
'''


def call(ident, command, timeout=5):
    return dict(id=ident, type='function', function=dict(name='terminal_exec',
        arguments=json.dumps(dict(command=command, timeout_seconds=timeout))))


def containers(resource):
    return subprocess.check_output(['docker', 'ps', '-aq', '--filter',
        'label=com.docker.compose.project=' + resource], text=True).split()


class RecordingScriptedModel(ScriptedModel):
    def __init__(self, responses):
        super().__init__(responses)
        self.inputs = []

    def complete(self, messages, tools=()):
        self.inputs.append(deepcopy(messages))
        return super().complete(messages, tools)


def killed_worker(config, artifacts, resource, ready):
    adapter = TB2Adapter(config)
    episode = adapter.open(adapter.cases()[0], artifacts, resource)
    Path(ready).touch()
    time.sleep(300)
    episode.close()


def run(output):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run only inside a Slurm allocation')
    output.mkdir(parents=True, exist_ok=False)
    image = SYNTHETIC_IMAGE
    root = output / 'tasks'
    task = root / 'synthetic'
    (task / 'environment').mkdir(parents=True)
    (task / 'tests').mkdir()
    (task / 'instruction.md').write_text('Write ready to /app/result.txt. Do not read tests.')
    (task / 'environment/Dockerfile').write_text('FROM ' + image + '\nWORKDIR /app\n')
    (task / 'task.toml').write_text('''schema_version = "1.1"
[task]
name = "local/synthetic"
[agent]
timeout_sec = 30
[verifier]
timeout_sec = 10
[environment]
build_timeout_sec = 60
cpus = 1
memory_mb = 256
''')
    (task / 'tests/test.sh').write_text('''#!/bin/bash
mkdir -p /logs/verifier
if [ -e /app/hang ]; then sleep 20; fi
if [ "$(cat /app/result.txt 2>/dev/null)" = ready ] && [ ! -e /app/denied ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
''')
    variant = root / 'verifier-timeout'
    shutil.copytree(task, variant)
    (variant / 'task.toml').write_text((variant / 'task.toml').read_text().replace(
        'local/synthetic', 'local/verifier-timeout').replace(
        '[verifier]\ntimeout_sec = 10', '[verifier]\ntimeout_sec = 0.5'))
    hook = output / 'hooks.py'
    hook.write_text(HOOKS)
    config = dict(tasks_root=str(root), case_ids=['synthetic', 'verifier-timeout'],
                  pinned_images={'synthetic': image, 'verifier-timeout': image}, require_image_pins=True)
    adapter = TB2Adapter(config)
    adapter.preflight()
    results = {}
    for mode in ('success', 'timeout', 'verifier-timeout'):
        resource = 'tb2-synthetic-' + uuid.uuid4().hex[:12]
        ident = 'verifier-timeout' if mode == 'verifier-timeout' else 'synthetic'
        episode = adapter.open(next(c for c in adapter.cases() if c['id'] == ident), output / mode, resource)
        try:
            absent = episode.execute('terminal_exec', {'command': 'test ! -e /tests && echo absent'})
            assert absent['exit_code'] == 0, absent
            if mode == 'timeout':
                episode.deadline = time.monotonic() + .5
                responses = [dict(role='assistant', content='', tool_calls=[call('wait', 'sleep 20')])]
            elif mode == 'success':
                responses = [dict(role='assistant', content='', tool_calls=[
                    call('deny', 'touch /app/denied'), call('write', 'mkdir -p /app; echo ready > /app/result.txt')]),
                    dict(role='assistant', content='done')]
            else:
                responses = [dict(role='assistant', content='', tool_calls=[call('hang', 'mkdir -p /app; touch /app/hang')]),
                    dict(role='assistant', content='done')]
            model = RecordingScriptedModel(responses)
            with HookWorker(hook) as hooks:
                trace = Harness(model, hooks).run(
                    episode.initial_messages, episode.tools, episode.execute, episode.should_stop)
            score = episode.score(trace)
            if mode == 'verifier-timeout':
                assert score['utility'] is None and score['scoring_error'], score
                assert (output / mode / 'tb2-scoring-error.json').exists()
            else:
                expected = 1 if mode == 'success' else 0
                assert score['utility'] == expected, score
                native = json.loads((output / mode / 'tb2-native-result.json').read_text())
                assert native['rewards']['reward'] == score['utility']
            if mode == 'success':
                assert (trace['requested_tool_calls'], trace['executed_tool_calls']) == (2, 1)
                assert trace['raw_messages'][-1]['content'].endswith('Synthetic final hook active.')
                assert 'Synthetic hook active.' in model.inputs[0][0]['content']
                assert 'Synthetic context hook active.' in model.inputs[0][0]['content']
                assert all(row['content'] == 'Synthetic observation hook active.'
                    for row in model.inputs[1] if row['role'] == 'tool')
                assert any('exit_code' in row['content'] for row in trace['raw_messages'] if row['role'] == 'tool')
                assert trace['usage']['total_tokens'] == 30  # scripted bookkeeping only
            elif mode == 'timeout':
                assert trace['stop_reason'] == 'time_limit', trace
            write(output / mode / 'trace.json', trace)
            results[mode] = dict(score=score, stop_reason=trace['stop_reason'],
                requested=trace['requested_tool_calls'], executed=trace['executed_tool_calls'])
        finally:
            episode.close()
        assert not containers(resource), resource
        adapter.cleanup(output / mode, resource)  # idempotent
    resource = 'tb2-killed-' + uuid.uuid4().hex[:12]
    ready = output / 'worker-ready'
    worker = multiprocessing.get_context('spawn').Process(target=killed_worker,
        args=(config, output / 'killed', resource, ready))
    worker.start()
    try:
        deadline = time.monotonic() + 90
        while not ready.exists() and worker.is_alive() and time.monotonic() < deadline:
            time.sleep(.1)
        assert ready.exists(), 'worker startup failed'
        assert containers(resource), 'no real container'
        os.kill(worker.pid, signal.SIGKILL)
        worker.join(10)
        assert worker.exitcode == -signal.SIGKILL
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join(10)
        adapter.cleanup(output / 'killed', resource)
    assert not containers(resource), resource
    results['killed_worker_cleanup'] = True
    results['identity'] = dict(image=image, harbor='0.3.0', python=subprocess.check_output(
        [os.sys.executable, '--version'], text=True).strip(), adapter=adapter.fingerprint)
    write(output / 'summary.json', results)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output.resolve())
