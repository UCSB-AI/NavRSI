"""Trusted environment interface; optimization code is benchmark independent."""
from pathlib import Path
from typing import Protocol
import hashlib
import subprocess


class Episode(Protocol):
    initial_messages: list
    tools: list
    def execute(self, name, args): ...
    def should_stop(self): ...
    def score(self, trace): ...
    def close(self): ...


class BenchmarkAdapter(Protocol):
    fingerprint: dict
    def cases(self): ...
    def task_texts(self): ...
    def open(self, case, artifacts, resource_id): ...
    def cleanup(self, artifacts, resource_id): ...


def checkout(path, revision=None):
    root = Path(path).resolve()
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if revision and commit != subprocess.check_output(['git', '-C', str(root), 'rev-parse', revision], text=True).strip():
        raise ValueError('Benchmark revision mismatch: ' + commit)
    return root, commit


def source_hash(path):
    root = Path(path)
    files = [p for p in root.rglob('*') if p.is_file() and not
             any(v in {'.git', '.venv', '__pycache__', 'node_modules', 'test-output'} for v in p.parts)]
    digest = hashlib.sha256()
    for p in sorted(files):
        digest.update(str(p.relative_to(root)).encode())
        digest.update(p.read_bytes())
    return digest.hexdigest()


_FACTORIES = {}


def register_adapter(name, factory):
    """Register trusted adapter code at import time, including spawned workers."""
    if name == 'clawbench' or name in _FACTORIES:
        raise ValueError('Adapter already registered: ' + name)
    _FACTORIES[name] = factory


def make_adapter(name, config):
    if name in _FACTORIES:
        return _FACTORIES[name](config)
    if name == 'clawbench':
        from .clawbench import ClawBenchAdapter
        return ClawBenchAdapter(config)
    if name == 'tb2':
        from .tb2 import TB2Adapter
        return TB2Adapter(config)
    if name == 'swebench':
        from .native_factories import swebench_factory
        return swebench_factory(config)
    if name == 'clawmark':
        raise ValueError('ClawMark is experimental: live transport, exclusive service '
                         'provisioning and whole-task CLI integration are not ready; '
                         'see utility_harness/docs/CLAWMARK.md')
    raise ValueError('Unsupported benchmark: ' + name)
