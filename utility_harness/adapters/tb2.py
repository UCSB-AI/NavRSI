"""Terminal-Bench 2 environments and native rewards for the common Harness.

Only trusted host code sees Task/config/tests. Hooks receive instructions, schemas,
and command observations through the existing JSON-only hook boundary.
"""
import asyncio
from copy import deepcopy
import math
from pathlib import Path
import re
import subprocess
from time import monotonic

from .base import source_hash
from .tb2_harbor import HARBOR_VERSION, HarborBackend
from ..storage import read, write
from ..core.infrastructure import InfrastructureError

TOOLS = [dict(type='function', function=dict(name='terminal_exec',
    description='Run a shell command inside the task container. Commands are independent; use cd or explicit paths each time. No interactive terminal is provided.',
    parameters=dict(type='object', properties=dict(command=dict(type='string'),
        timeout_seconds=dict(type='integer', minimum=1)), required=['command'],
        additionalProperties=False)))]


class TB2Adapter:
    name = 'tb2'

    def __init__(self, config, *, backend=None):
        self.config = deepcopy(config)
        self.root = Path(config['tasks_root']).resolve()
        ids = config.get('case_ids')
        if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
            raise ValueError('TB2 requires explicit nonempty unique case_ids')
        self.backend = backend if backend is not None else HarborBackend()
        pins = config.get('pinned_images', {})
        if not isinstance(pins, dict):
            raise ValueError('TB2 pinned_images must map task IDs to immutable image references')
        if config.get('require_image_pins') and not set(ids) <= pins.keys():
            raise ValueError('TB2 requires an immutable image pin for every selected task')
        self.tasks = {}
        for ident in ids:
            if not isinstance(ident, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', ident):
                raise ValueError('Invalid TB2 task ID')
            path = (self.root / ident).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError('Task escapes tasks_root')
            self.tasks[ident] = self.backend.task(path)
            if ident in pins:
                image = pins[ident]
                if not isinstance(image, str) or not re.fullmatch(
                        r'[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}', image):
                    raise ValueError('TB2 image pins must be repository@sha256:digest')
                # Only the environment image reference changes; native task limits,
                # instructions and verifier sources remain the acquired originals.
                self.tasks[ident].config.environment.docker_image = image
            budget = self.tasks[ident].config.agent.timeout_sec
            if type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0:
                raise ValueError('TB2 requires a finite positive native agent timeout')
            for phase_budget in (self.tasks[ident].config.environment.build_timeout_sec,
                                 self.tasks[ident].config.verifier.timeout_sec):
                if (type(phase_budget) not in (int, float)
                        or not math.isfinite(phase_budget) or phase_budget <= 0):
                    raise ValueError('TB2 requires finite positive native build/verifier timeouts')
        teardown = config.get('teardown_timeout_seconds', 60)
        if type(teardown) not in (int, float) or not math.isfinite(teardown) or teardown <= 0:
            raise ValueError('TB2 requires a finite positive teardown timeout')
        self.fingerprint = dict(benchmark='terminal-bench@2.0', harbor=HARBOR_VERSION,
            runtime_identity=getattr(self.backend, 'runtime_identity', None),
            interface='terminal_exec_v1', environment='docker', scoring='native_reward',
            pinned_images={i: pins[i] for i in sorted(ids) if i in pins},
            tasks={i: source_hash(self.root / i) for i in sorted(ids)})

    def cases(self):
        return [dict(id=i, kind='task', utility_eligible=True,
                     time_limit_seconds=self.tasks[i].config.agent.timeout_sec)
                for i in sorted(self.tasks)]

    def task_texts(self):
        return [t.instruction for t in self.tasks.values()]

    def rollout_timeout_seconds(self, case, model_config):
        """Parent allowance covers native phases and an in-flight model request."""
        task = self.tasks[case['id']]
        return (task.config.environment.build_timeout_sec + task.config.agent.timeout_sec
                + task.config.verifier.timeout_sec
                + self.config.get('teardown_timeout_seconds', 60)
                + model_config.get('request_timeout_seconds', 120)
                * (model_config.get('max_retries', 2) + 1) + 180)

    def preflight(self):
        subprocess.run(['docker', 'info'], capture_output=True, check=True, timeout=30)
        subprocess.run(['docker', 'compose', 'version'], capture_output=True, check=True, timeout=30)

    def open(self, case, artifacts, resource_id):
        episode = TB2Episode(self, case['id'], artifacts, resource_id)
        try:
            episode.start()
            return episode
        except BaseException:
            try:
                episode.close()
            except Exception as error:
                write(Path(artifacts) / 'tb2-cleanup-error.json', dict(error=type(error).__name__))
            raise

    def cleanup(self, artifacts, resource_id):
        """Parent watchdog fallback: recreate the same native resource identity."""
        state_path = Path(artifacts) / 'tb2-resource.json'
        if not state_path.exists():
            return
        state = read(state_path)
        if state['resource_id'] != resource_id:
            raise ValueError('TB2 resource identity mismatch')
        if state.get('closed'):
            return
        env = self.backend.environment(self.tasks[state['case_id']], artifacts, resource_id)
        async def stop():
            await asyncio.wait_for(env.stop(delete=True),
                                   timeout=self.config.get('teardown_timeout_seconds', 60))
        with asyncio.Runner() as runner:
            runner.run(stop())
        if hasattr(self.backend, 'assert_stopped'):
            self.backend.assert_stopped(resource_id)
        state['closed'] = True
        write(state_path, state)


class TB2Episode:
    # Native verification grades state produced before an agent/protocol failure.
    grade_after_agent_error = True

    def __init__(self, adapter, ident, artifacts, resource_id):
        self.adapter, self.task = adapter, adapter.tasks[ident]
        self.artifacts = Path(artifacts)
        self.runner = asyncio.Runner()
        self.environment = None
        self.closed = False
        self.scoring_started = False
        self.deadline = None
        self.state = dict(case_id=ident, resource_id=resource_id, closed=False)
        self.tools = deepcopy(TOOLS)
        self.initial_messages = [dict(role='system', content=(
            'Complete the task using terminal_exec in the task container. '
            'Your final text ends the agent phase; native tests grade the resulting environment.')),
            dict(role='user', content=self.task.instruction)]

    def run(self, awaitable, timeout):
        async def bounded():
            return await asyncio.wait_for(awaitable, timeout=timeout)
        return self.runner.run(bounded())

    def start(self):
        write(self.artifacts / 'tb2-resource.json', self.state)
        self.environment = self.adapter.backend.environment(
            self.task, self.artifacts, self.state['resource_id'])
        try:
            self.run(self.environment.start(force_build=False),
                     self.task.config.environment.build_timeout_sec)
        except Exception as error:
            raise InfrastructureError('TB2 environment startup failed: ' + type(error).__name__) from error
        budget = self.task.config.agent.timeout_sec
        self.deadline = monotonic() + budget if budget is not None else None

    def should_stop(self):
        if self.deadline is not None and monotonic() >= self.deadline:
            return 'time_limit'
        return None

    def execute(self, name, args):
        if self.closed or self.scoring_started:
            raise RuntimeError('Agent phase has ended')
        if name != 'terminal_exec' or not isinstance(args, dict) or set(args) - {'command', 'timeout_seconds'}:
            raise ValueError('Invalid terminal tool')
        command = args.get('command')
        timeout = args.get('timeout_seconds', 60)
        if not isinstance(command, str) or not command.strip() or type(timeout) is not int or timeout < 1:
            raise ValueError('Invalid terminal arguments')
        if self.should_stop():
            raise TimeoutError('Agent deadline reached')
        remaining = self.deadline - monotonic() if self.deadline is not None else timeout
        timeout = min(timeout, remaining)
        result = self.run(self.environment.exec(command=command, timeout_sec=timeout,
                                               user=self.task.config.agent.user), timeout)
        return dict(stdout=result.stdout, stderr=result.stderr, exit_code=result.return_code)

    def score(self, trace):
        if self.closed or self.scoring_started:
            raise RuntimeError('TB2 verifier may run only once')
        self.scoring_started = True
        try:
            result = self.run(self.adapter.backend.verify(self.task, self.environment, self.artifacts),
                              self.task.config.verifier.timeout_sec)
            rewards = result.rewards
            # Preserve the complete native result before interpreting its scalar.
            try:
                write(self.artifacts / 'tb2-native-result.json', dict(rewards=rewards))
            except (TypeError, ValueError):
                # Invalid/nonfinite native output is still evaluator evidence.
                (self.artifacts / 'tb2-native-result-invalid.txt').write_text(repr(rewards))
                raise
            reward = rewards.get('reward') if isinstance(rewards, dict) else None
            if type(reward) not in (int, float) or not math.isfinite(reward):
                raise ValueError('Native verifier did not provide a finite reward')
            # Only the declared scalar is optimization feedback. Extra native
            # reward keys may contain private checker diagnostics.
            return dict(utility=reward, judge_usage={})
        except Exception as error:
            write(self.artifacts / 'tb2-scoring-error.json', dict(error=type(error).__name__))
            return dict(utility=None, scoring_error=True, judge_usage={})

    def close(self):
        if self.closed:
            return
        try:
            if self.environment is not None:
                self.run(self.environment.stop(delete=True),
                         self.adapter.config.get('teardown_timeout_seconds', 60))
                if hasattr(self.adapter.backend, 'assert_stopped'):
                    self.adapter.backend.assert_stopped(self.state['resource_id'])
            self.state['closed'] = True
            write(self.artifacts / 'tb2-resource.json', self.state)
        finally:
            self.closed = True
            self.runner.close()
