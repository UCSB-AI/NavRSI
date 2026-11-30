"""Check production binding keywords against inspected Harbor 0.3.0 APIs."""
import asyncio
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

from utility_harness.adapters.tb2_harbor import HarborBackend


class HarborBindingTests(unittest.TestCase):
    def test_teardown_confirmation_uses_native_project_normalization(self):
        backend = HarborBackend.__new__(HarborBackend)
        with patch('utility_harness.adapters.tb2_harbor.subprocess.run') as run:
            run.return_value.stdout = ''
            backend.assert_stopped('.Task.ID')
            self.assertEqual(run.call_args_list[0].args[0], ['docker', 'ps', '-aq', '--filter',
                'label=com.docker.compose.project=0-task-id'])
            self.assertEqual(run.call_count, 3)
            run.return_value.stdout = 'container-id\n'
            with self.assertRaisesRegex(RuntimeError, 'resources present'):
                backend.assert_stopped('.Task.ID')

    def test_version_gate_before_import(self):
        with patch('utility_harness.adapters.tb2_harbor.version', return_value='0.4.0'):
            with self.assertRaises(RuntimeError):
                HarborBackend()

    def test_native_environment_and_verifier_binding(self):
        names = ['harbor.models.task.task', 'harbor.environments.factory',
                 'harbor.models.environment_type', 'harbor.models.trial.paths',
                 'harbor.verifier.verifier']
        modules = {n: ModuleType(n) for n in names}
        task_type = Mock()
        modules[names[0]].Task = task_type
        factory = Mock()
        modules[names[1]].EnvironmentFactory = factory
        modules[names[2]].EnvironmentType = NS(DOCKER='docker')
        paths = Mock()
        modules[names[3]].TrialPaths = paths
        verifier = Mock()
        verifier.return_value.verify = AsyncMock(return_value=NS(rewards={'reward': 1}))
        modules[names[4]].Verifier = verifier
        with patch.dict('sys.modules', modules), patch(
                'utility_harness.adapters.tb2_harbor.version', return_value='0.3.0'), patch(
                'utility_harness.adapters.tb2_harbor.dependency_identity', return_value={'python': 'pinned'}):
            backend = HarborBackend()
            self.assertEqual(backend.runtime_identity, {'python': 'pinned'})
            backend.task(Path('/tasks/one'))
            task_type.assert_called_once_with(Path('/tasks/one'))
            task = NS(name='one', paths=NS(environment_dir=Path('/tasks/one/environment')),
                      config=NS(environment=object()))
            env = backend.environment(task, Path('/private'), 'resource')
            factory.create_environment.assert_called_once_with(type='docker',
                environment_dir=task.paths.environment_dir, environment_name='one',
                session_id='resource', trial_paths=paths.return_value,
                task_env_config=task.config.environment)
            paths.return_value.mkdir.assert_called_once_with()
            with asyncio.Runner() as runner:
                result = runner.run(backend.verify(task, env, Path('/private')))
            self.assertEqual(result.rewards, {'reward': 1})
            verifier.assert_called_once_with(task=task, environment=env,
                                              trial_paths=paths.return_value)
            paths.assert_called_with(trial_dir=Path('/private/harbor'))
