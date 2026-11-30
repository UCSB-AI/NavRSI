"""Pinned ClawMark tasks and native staged evaluation, independent of OpenClaw.

The async driver deliberately requires an episode backend lease and an agent
bridge. It must not be routed through the current single-stage Episode loop.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
import importlib
from pathlib import Path
import sys
from uuid import uuid4

from .base import checkout, source_hash
from ..storage import write
from ..core.infrastructure import InfrastructureError

SOURCE_URL = 'https://github.com/evolvent-ai/ClawMark'
SOURCE_REVISION = 'd1b641b3171e584e69a3763c269069f32a13b574'


def native_loader(root):
    """Load only native task models/loader; do not import credentialed managers."""
    existing = sys.modules.get('clawmark')
    if existing and not Path(existing.__file__).resolve().is_relative_to(root):
        raise ValueError('A different ClawMark installation is already loaded')
    source = str(root / 'src')
    if source not in sys.path:
        sys.path.insert(0, source)
    return importlib.import_module('clawmark.task_loader')


class ClawMarkAdapter:
    name = 'clawmark'

    def __init__(self, config):
        self.root, revision = checkout(config['checkout'], SOURCE_REVISION)
        if config.get('revision', SOURCE_REVISION) != SOURCE_REVISION:
            raise ValueError('Unsupported ClawMark revision')
        # A commit alone does not pin locally modified trusted task/checker code.
        import subprocess
        dirty = subprocess.check_output(['git', '-C', str(self.root), 'status',
                                         '--porcelain', '--untracked-files=normal'], text=True)
        if dirty:
            raise ValueError('ClawMark checkout must be clean')
        loader = native_loader(self.root)
        tasks = [loader.load_task_py(p.parent) for p in sorted((self.root / 'tasks').rglob('task.py'))]
        self.tasks = {}
        for task in tasks:
            if task.id in self.tasks:
                raise ValueError('Duplicate ClawMark task ID: ' + task.id)
            self.tasks[task.id] = task
        selected = config.get('case_ids', list(self.tasks))
        if not selected or len(set(selected)) != len(selected) or set(selected) - self.tasks.keys():
            raise ValueError('Unknown, empty or duplicate ClawMark case IDs')
        self.selected = sorted(selected)
        self.fingerprint = dict(benchmark=self.name, url=SOURCE_URL, commit=revision,
                                source=source_hash(self.root / 'src'),
                                corpus=source_hash(self.root / 'tasks'),
                                skills=source_hash(self.root / 'skills'),
                                protocol='native-staged-checkers-v1', case_ids=self.selected)

    def cases(self):
        return [dict(id=t.id, category=t.category, environments=list(t.environments),
                     mm_level=t.mm_level, stages=len(t.stage_fns),
                     time_limit_seconds=t.timeout_seconds) for t in
                (self.tasks[i] for i in self.selected)]

    def task_texts(self):
        # Restrict optimizer-visible prompts to the explicitly selected cases.
        return [self.tasks[i].prompt for i in self.selected]

    async def evaluate(self, case_id, artifacts, backend_factory, agent):
        """Run one complete episode; factories receive a unique namespace.

        Backend contract: async start/close/snapshot, context, and isolated=True.
        start prepares native managers + sandbox. snapshot returns a local Path
        copied from /workspace. close cleans partial setup too. The factory must
        allocate exclusive service roots (especially Notion's destructive hub).
        Agent contract: async run_stage(notification, backend, timeout_seconds).
        One agent object/session is used throughout this episode, never OpenClaw.
        """
        if case_id not in self.selected:
            raise ValueError('Case is outside the selected manifest')
        task = self.tasks[case_id]
        artifacts = Path(artifacts)
        artifacts.mkdir(parents=True, exist_ok=True)
        namespace = 'clawmark-' + uuid4().hex
        backend = backend_factory(task, namespace, artifacts)
        if getattr(backend, 'isolated', False) is not True:
            raise ValueError('An exclusive episode backend lease is required')
        stages = []
        try:
            try:
                await backend.start()
            except InfrastructureError:
                raise
            except Exception as error:
                raise InfrastructureError('ClawMark backend setup failed') from error
            ctx = backend.context
            for i, stage_fn in enumerate(task.stage_fns):
                stage_id = f'stage{i}'
                try:
                    notification = parse_notification(await stage_fn(ctx))
                    if i == 0:
                        notification = task.prompt + '\n\n' + notification
                    output = await asyncio.wait_for(
                        agent.run_stage(notification, backend, task.timeout_seconds),
                        timeout=task.timeout_seconds)
                    snapshot = Path(await backend.snapshot(stage_id))
                    ctx.workspace = snapshot
                    ctx.snapshots[stage_id] = snapshot
                    items, score = await run_checkers(task.rubric.get(stage_id, []), ctx)
                    stages.append(dict(id=stage_id, agent_output=output, success=True,
                                       error='', verification=items, verification_score=score))
                except (InfrastructureError, ConnectionError) as error:
                    raise InfrastructureError('ClawMark stage infrastructure failed') from error
                except Exception as error:
                    stages.append(dict(id=stage_id, success=False, error=type(error).__name__,
                                       verification=[], verification_score=-1.0))
                    break
                finally:
                    write(artifacts / 'stages.json', stages)
                    if hasattr(agent, 'traces'):
                        write(artifacts / 'agent-traces.json', agent.traces)
            # Native semantics: final checkers run even after a stage failure.
            if task.rubric.get('final'):
                items, score = await run_checkers(task.rubric['final'], ctx)
                stages.append(dict(id='final', success=True, error='', verification=items,
                                   verification_score=score))
            items = [v for s in stages for v in s['verification']]
            total = sum(v['weight'] for v in items)
            score = sum(v['weight'] for v in items if v['passed']) / total if total > 0 else 0.0
            result = dict(task_id=task.id, score=score, stages=stages, rubric=items,
                          namespace=namespace, fingerprint=self.fingerprint)
            write(artifacts / 'native-result.json', result)
            return result
        finally:
            # Infrastructure/setup/cleanup errors propagate; never invent zero scores.
            await backend.close()


def parse_notification(ret):
    """Matches pinned Orchestrator._parse_notification, including logical time."""
    if isinstance(ret, str):
        return ret
    if isinstance(ret, dict):
        msg = ret.get('notification', '')
        if ret.get('time', ''):
            msg += f"\n（当前时间：{ret['time']}）"
        return msg
    return str(ret)


async def run_checkers(entries, ctx):
    """Pinned deterministic checker semantics; exceptions count as failed items."""
    results = []
    for entry in entries:
        error = ''
        try:
            passed = bool(await entry.checker(ctx))
        except Exception as exc:
            passed, error = False, type(exc).__name__
        results.append(dict(id=entry.id, passed=passed, weight=entry.weight,
                            method='rule', detail='', checker_error=error))
    total = sum(r['weight'] for r in results)
    return results, (sum(r['weight'] for r in results if r['passed']) / total if total > 0 else 0.0)
