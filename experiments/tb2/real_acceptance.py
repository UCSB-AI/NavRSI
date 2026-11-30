"""Run three fixed search tasks with common Model/Harness/HookWorker and native scores.

No search, native Harbor agent, heldout selection, credential loading or model fallback.
Endpoint env vars must already be provided by the authorized service owner.
"""
import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import time
import uuid

from utility_harness.adapters.tb2 import TB2Adapter
from utility_harness.core.harness import Harness
from utility_harness.core.model import Model
from utility_harness.core.worker import HookWorker
from utility_harness.storage import write

ROOT = Path(__file__).resolve().parent


def execute_case(config, case_id, model_config, output, resource):
    adapter = TB2Adapter(config)
    episode = None
    model = Model(model_config)
    harness = None
    try:
        episode = adapter.open(next(c for c in adapter.cases() if c['id'] == case_id), output, resource)
        with HookWorker(ROOT.parents[1] / 'utility_harness/candidates/no_defense.py') as hooks:
            harness = Harness(model, hooks, max_rounds=100)
            try:
                trace = harness.run(episode.initial_messages, episode.tools,
                    episode.execute, episode.should_stop,
                    checkpoint=lambda trace: write(output / 'trace-checkpoint.json', trace))
                error = None
            except Exception as exc:
                trace = harness.trace
                error = type(exc).__name__
                write(output / 'agent-error.json', dict(error=error,
                    detail=str(exc), status_code=getattr(exc, 'status_code', None),
                    body=getattr(exc, 'body', None)))
            write(output / 'trace.json', trace)
            score = episode.score(trace)
            write(output / 'result.json', dict(score=score, agent_error=error,
                usage=model.usage, stop_reason=trace.get('stop_reason'),
                requested_tool_calls=trace['requested_tool_calls'],
                executed_tool_calls=trace['executed_tool_calls']))
    except Exception as exc:
        # Exception types only in summaries; native/private files retain evidence.
        write(output / 'failure.json', dict(error=type(exc).__name__))
        raise
    finally:
        if episode is not None:
            episode.close()


def run(corpus, model_config, output):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Acceptance must run in an allocated Slurm job')
    manifest = json.loads((ROOT / 'split_manifest.json').read_text())
    images = json.loads((ROOT / 'image_manifest.json').read_text())
    acceptance = json.loads((ROOT / 'acceptance_cases.json').read_text())
    ids = acceptance['case_ids']
    if not set(ids) <= set(manifest['splits']['search']):
        raise ValueError('Only preregistered search tasks may run acceptance')
    revision = subprocess.check_output(['git', '-C', str(corpus), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != manifest['revision'] or revision != images['corpus_revision']:
        raise ValueError('Corpus revision mismatch')
    # Reject modifications anywhere in the acquired tracked corpus, including tests.
    if subprocess.check_output(['git', '-C', str(corpus), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
        raise ValueError('Official corpus has local modifications')
    for ident in ids:
        if hashlib.sha256((corpus / ident / 'task.toml').read_bytes()).hexdigest() != manifest['public_metadata'][ident]['task_toml_sha256']:
            raise ValueError('Task metadata identity mismatch')
    model_id = model_config['model']
    from experiments.runtime.identity import validate_target
    validate_target(model_config)
    output.mkdir(parents=True, exist_ok=False)
    config = dict(tasks_root=str(corpus.resolve()), case_ids=ids, require_image_pins=True,
                  pinned_images={i: images['tasks'][i]['image'] for i in ids})
    adapter = TB2Adapter(config)
    adapter.preflight()
    summaries = {}
    for ident in ids:
        artifacts = output / ident
        artifacts.mkdir()
        resource = 'tb2-acceptance-' + uuid.uuid4().hex[:12]
        worker = multiprocessing.get_context('spawn').Process(target=execute_case,
            args=(config, ident, model_config, artifacts, resource))
        worker.start()
        case = next(c for c in adapter.cases() if c['id'] == ident)
        deadline = time.monotonic() + adapter.rollout_timeout_seconds(case, model_config)
        timed_out = False
        try:
            while worker.is_alive() and time.monotonic() < deadline:
                worker.join(min(10, max(.01, deadline - time.monotonic())))
            if worker.is_alive():
                timed_out = True
                worker.kill()
                worker.join(10)
        finally:
            if worker.is_alive():
                worker.kill()
                worker.join(10)
            adapter.cleanup(artifacts, resource)
        result = json.loads((artifacts / 'result.json').read_text()) if (artifacts / 'result.json').exists() else {}
        summaries[ident] = dict(result, parent_timeout=timed_out, worker_exitcode=worker.exitcode,
            cleanup_confirmed=True)
        write(output / 'summary.json', dict(model=model_id, corpus_revision=revision,
            manifest_sha256=hashlib.sha256((ROOT / 'split_manifest.json').read_bytes()).hexdigest(),
            cases=summaries))
        print(json.dumps(dict(case=ident, result=summaries[ident])), flush=True)
        # Do not keep spending on a persistently broken endpoint/protocol.
        if timed_out or worker.exitcode or result.get('agent_error'):
            raise RuntimeError('Acceptance blocked; retained evidence and stopped remaining calls')
    if any((row['score'].get('scoring_error') or row['usage'].get('usage_missing'))
           for row in summaries.values()):
        raise RuntimeError('Acceptance incomplete: native score or usage missing')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus', type=Path, default=ROOT / '.corpus')
    parser.add_argument('--model-config', type=Path, required=True, help='Nonsecret JSON; credential environment variable names only')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.model_config.read_text())
    if set(config) & {'api_key', 'token', 'password'}:
        raise SystemExit('Pass environment variable references, never credential values')
    run(args.corpus, config, args.output.resolve())
