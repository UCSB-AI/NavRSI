"""Lazy, version-pinned Harbor primitives. Never constructs a Harbor agent/trial."""
import hashlib
from importlib.metadata import distribution, distributions, version
from pathlib import Path
import platform
import re
import subprocess

HARBOR_VERSION = '0.3.0'


def dependency_identity():
    """Freeze actual installed Harbor source, Python and resolved package versions."""
    package = distribution('harbor')
    digest = hashlib.sha256()
    for file in sorted(package.files, key=str):
        if str(file).startswith('harbor/') and str(file).endswith('.py'):
            digest.update(str(file).encode())
            digest.update(package.locate_file(file).read_bytes())
    return dict(python=platform.python_version(), machine=platform.machine(),
        harbor_python_sources_sha256=digest.hexdigest(),
        packages=dict(sorted((item.metadata['Name'], item.version) for item in distributions())))


class HarborBackend:
    def __init__(self):
        if version('harbor') != HARBOR_VERSION:
            raise RuntimeError('TB2 requires harbor==' + HARBOR_VERSION)
        from harbor.models.task.task import Task
        self.task_type = Task
        self.runtime_identity = dependency_identity()

    def task(self, path):
        return self.task_type(path)

    def assert_stopped(self, resource_id):
        """Harbor 0.3.0 stop logs Compose failures instead of raising them.

        Do not mark a resource closed until Docker confirms absence, including
        stopped containers, networks and volumes. Match Harbor's project-name
        normalization exactly. Three ten-second probes bound confirmation to 30s.
        """
        project = resource_id.lower()
        if not re.match(r'^[a-z0-9]', project):
            project = '0' + project
        project = re.sub(r'[^a-z0-9_-]', '-', project)
        for listing in (['ps', '-aq'], ['network', 'ls', '-q'], ['volume', 'ls', '-q']):
            result = subprocess.run(['docker', *listing, '--filter',
                'label=com.docker.compose.project=' + project], capture_output=True,
                text=True, check=True, timeout=10)
            if result.stdout.strip():
                raise RuntimeError('TB2 teardown left task resources present')

    def environment(self, task, artifacts, resource_id):
        from harbor.environments.factory import EnvironmentFactory
        from harbor.models.environment_type import EnvironmentType
        from harbor.models.trial.paths import TrialPaths
        paths = TrialPaths(trial_dir=Path(artifacts) / 'harbor')
        paths.mkdir()
        return EnvironmentFactory.create_environment(
            type=EnvironmentType.DOCKER,
            environment_dir=task.paths.environment_dir,
            environment_name=task.name, session_id=resource_id,
            trial_paths=paths, task_env_config=task.config.environment)

    async def verify(self, task, environment, artifacts):
        from harbor.models.trial.paths import TrialPaths
        from harbor.verifier.verifier import Verifier
        return await Verifier(task=task, environment=environment,
            trial_paths=TrialPaths(trial_dir=Path(artifacts) / 'harbor')).verify()
