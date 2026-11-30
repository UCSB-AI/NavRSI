"""Capture nonsecret dependency and acquired source identities, never task contents."""
import hashlib
from importlib.metadata import distribution, version
import json
from pathlib import Path
import platform
import subprocess
import sys

from utility_harness.adapters.base import source_hash
from utility_harness.adapters.tb2_harbor import dependency_identity

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    manifest = json.loads((ROOT / 'split_manifest.json').read_text())
    package = distribution('harbor')
    harbor_sources = hashlib.sha256()
    for file in sorted(package.files, key=str):
        if str(file).startswith('harbor/') and str(file).endswith('.py'):
            harbor_sources.update(str(file).encode())
            harbor_sources.update(package.locate_file(file).read_bytes())
    data = dict(python=platform.python_version(), python_implementation=platform.python_implementation(),
        runtime_backend_identity=dependency_identity(),
        machine=platform.machine(), harbor=version('harbor'), harbor_python_sources_sha256=harbor_sources.hexdigest(),
        uv=subprocess.check_output([str(ROOT / '.tools/uv'), '--version'], text=True).strip(),
        uv_binary_sha256=digest(ROOT / '.tools/uv'),
        docker_server=subprocess.check_output(['docker', 'version', '--format', '{{.Server.Version}}'], text=True).strip(),
        docker_compose=subprocess.check_output(['docker', 'compose', 'version', '--short'], text=True).strip(),
        files={name: digest(ROOT / name) for name in ('requirements.lock', 'split_manifest.json',
            'framework_manifest.json', 'image_manifest.json', 'acceptance_cases.json')},
        corpus_revision=manifest['revision'],
        task_sources={ident: source_hash(ROOT / '.corpus' / ident)
            for ids in manifest['splits'].values() for ident in sorted(ids)},
        environment_base_is_worktree_local=Path(sys.base_prefix).is_relative_to(ROOT),
        initial_worktree_commit='07f23388f0b062172307d3b6f08a806f293727bd')
    (ROOT / 'runtime_identity.json').write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
