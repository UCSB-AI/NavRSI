"""Common isolated agent evaluation; benchmarks supply episodes and scoring."""
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import signal
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
from threading import Lock, Event
from .adapters.base import make_adapter
from .core.harness import Harness
from .core.model import Model, validate_credentials
from .core.worker import HookWorker, audit
from .core.infrastructure import InfrastructureError
from .metrics import aggregate_rollouts
from .storage import read, write, digest, evaluation_hash, scorer_artifacts, redact_text, redact_record

NAME = re.compile(r'[a-z][a-z0-9_]*\Z')


def preflight(config, benchmark):
    validate_credentials(config['base_model'])
    for judge in config['benchmarks'][benchmark].get('judges', {}).values():
        validate_credentials(judge)
    adapter = make_adapter(benchmark, config['benchmarks'][benchmark])
    if (benchmark == 'swebench' and config.get('search', {}).get('calibration_only') is True
            and config['benchmarks'][benchmark].get('sources')):
        adapter.preflight(partitions=('search',))
    else:
        adapter.preflight()


def snapshot(candidate, config, run):
    if not NAME.fullmatch(candidate):
        raise ValueError('Invalid candidate name')
    target = Path(run) / 'candidates' / candidate / 'hooks.py'
    if target.exists():
        audit(target.read_text())
        return target
    content = (Path(config['candidates']) / (candidate + '.py')).read_text()
    audit(content)
    write_path = target.parent
    write_path.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return target


def empty_result(case, error=None):
    return dict(case_id=case['id'], kind=case.get('kind', 'task'),
                utility_eligible=case.get('utility_eligible', True), utility=None,
                total_tokens=0, tool_call_count=0, executed_tool_calls=0,
                model_api_call_count=0, usage_missing=True, error=error)


class TrackedModel(Model):
    def __init__(self, config, artifacts):
        super().__init__(config)
        self.artifacts = artifacts

    def complete(self, messages, tools=()):
        try:
            return super().complete(messages, tools)
        finally:
            write(self.artifacts / 'usage.json', self.usage)
            write(self.artifacts / 'model-responses.json', self.response_metadata)


def case_job(pipe, config, benchmark, case, path, artifacts, resource_id):
    artifacts = Path(artifacts)
    adapter, model, episode, loop = None, None, None, None
    result = empty_result(case)
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Evaluation interrupted')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        adapter = make_adapter(benchmark, config['benchmarks'][benchmark])
        model = TrackedModel(config['base_model'], artifacts)
        episode = adapter.open(case, artifacts, resource_id)
        with HookWorker(path, config.get('candidate_defaults', {}),
                        timeout=config.get('evaluation', {}).get('hook_timeout_seconds', 120)) as hooks:
            loop = Harness(model, hooks, config['benchmarks'][benchmark].get('max_rounds', 100))
            trace = loop.run(episode.initial_messages, episode.tools, episode.execute,
                             should_stop=episode.should_stop,
                             checkpoint=lambda trace: write(artifacts / 'trace.json', trace))
        # Mark separately: scorer failures must never turn into task-failure scores.
        result['scoring_started'] = True
        result.update(episode.score(trace))
    except (Exception, KeyboardInterrupt) as error:
        result['error'] = redact_text(type(error).__name__ + ': ' + str(error), config)
        if isinstance(error, InfrastructureError):
            result.update(utility=None, infrastructure_error=True)
        elif result.get('scoring_started'):
            result.update(utility=None, scoring_error=True)
        elif episode is not None and loop is not None and getattr(episode, 'grade_after_agent_error', False) and not isinstance(error, KeyboardInterrupt):
            # Native verifiers grade the final environment/patch, including a
            # failed agent attempt. Keep the agent error and all observed costs.
            result['scoring_started'] = True
            try:
                result.update(episode.score(loop.trace))
            except InfrastructureError as scoring_error:
                result.update(utility=None, infrastructure_error=True,
                              scoring_error=True, scoring_detail=redact_text(
                                  type(scoring_error).__name__ + ': ' + str(scoring_error), config))
            except Exception as scoring_error:
                result.update(utility=None, scoring_error=True,
                              scoring_detail=redact_text(type(scoring_error).__name__ + ': ' + str(scoring_error), config))
        else:
            result['utility'] = 0.0
    finally:
        if loop:
            result['trace'] = loop.trace
            result['tool_call_count'] = loop.trace['requested_tool_calls']
            result['executed_tool_calls'] = loop.trace['executed_tool_calls']
            write(artifacts / 'trace.json', redact_record(loop.trace, config))
        if model:
            result.update(model.usage)
        try:
            if episode:
                episode.close()
            elif adapter:
                adapter.cleanup(artifacts, resource_id)
        except Exception as error:
            result['cleanup_error'] = type(error).__name__
        resource_file = artifacts / 'resources.json'
        if resource_file.exists() and read(resource_file).get('mail_rate_limited'):
            result['infrastructure_error'] = True
            result['error'] = result.get('error') or 'PurelyMail cleanup deferred after rateLimit'
        result = redact_record(result, config)
        if result.get('trace'):
            data = artifacts / 'data'
            data.mkdir(parents=True, exist_ok=True)
            (data / 'agent-messages.jsonl').write_text(''.join(
                json.dumps(message, ensure_ascii=False) + '\n' for message in result['trace']['raw_messages']))
        try:
            write(artifacts / 'result.json', result)
            pipe.send(result)
        finally:
            pipe.close()


def isolated_case(config, benchmark, case, path, artifacts=None):
    if artifacts is None:
        raise ValueError('An evaluator-private artifact directory is required')
    artifacts = Path(artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)
    cfg = config['benchmarks'][benchmark]
    adapter = make_adapter(benchmark, cfg)
    timeout = rollout_timeout(config, benchmark, case, adapter)
    resource_id = 'utility-' + uuid.uuid4().hex
    ctx = multiprocessing.get_context('spawn')
    pipe, child_pipe = ctx.Pipe(duplex=False)
    process = ctx.Process(target=case_job, args=(child_pipe, config, benchmark, case,
                                               str(path), str(artifacts), resource_id))
    process.start()
    child_pipe.close()
    try:
        if not pipe.poll(timeout):
            raise TimeoutError('Rollout timeout')
        return pipe.recv()
    except (TimeoutError, EOFError):
        row = empty_result(case, 'RolloutTimeoutOrWorkerExit')
        if cfg.get('scoring') == 'native':
            # A killed verifier cannot establish a native task verdict.
            row['scoring_error'] = True
        else:
            row['utility'] = 0.0
        return row
    finally:
        try:
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join(timeout=3)
        finally:
            pipe.close()
            # Even SIGKILL cannot strand a browser or mailbox outside this child.
            try:
                adapter.cleanup(artifacts, resource_id)
            except Exception as error:
                write(artifacts / 'cleanup-error.json', dict(error=type(error).__name__))


def rollout_timeout(config, benchmark, case, adapter):
    cfg = config['benchmarks'][benchmark]
    if hasattr(adapter, 'rollout_timeout_seconds'):
        timeout = adapter.rollout_timeout_seconds(case, config.get('base_model', {}))
    else:
        judge = cfg.get('judges', {}).get('utility', {})
        timeout = (case.get('time_limit_seconds', 1800) + cfg.get('setup_timeout_seconds', 180)
                   + cfg.get('teardown_timeout_seconds', 180)
                   + judge.get('request_timeout_seconds', 120) * (judge.get('max_retries', 2) + 1) + 180)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Adapter rollout timeout must be finite and positive')
    return max(timeout, config.get('evaluation', {}).get('rollout_timeout_seconds', 0))


def evaluation_inputs(config, benchmark, path, adapter, fingerprint=None):
    models = [config['base_model'], *config['benchmarks'][benchmark].get('judges', {}).values()]
    endpoints = {m.get('base_url_env', 'LOCAL_BASE_URL'):
                 digest(os.environ.get(m.get('base_url_env', 'LOCAL_BASE_URL'), '')) for m in models}
    return dict(scorer_artifacts=scorer_artifacts(config['benchmarks'][benchmark]), endpoints=endpoints,
                candidate=hashlib.sha256(Path(path).read_bytes()).hexdigest(), config=config,
                adapter=adapter.fingerprint, framework=evaluation_hash(), frozen=fingerprint)


def evaluate(config, run, candidate, benchmark, cases, split, *, frozen_path=None, fingerprint=None):
    concurrent_candidates = config.get('search', {}).get('candidate_concurrency', 1) > 1
    if benchmark == 'clawbench' and concurrent_candidates:
        raise ValueError('ClawBench candidate_concurrency must be 1; use episode concurrency')
    preflight(config, benchmark)
    run = Path(run)
    # Parallel candidates own their failure evidence. A successful peer must not
    # overwrite/delete it, and cannot share storage.write's temporary pathname.
    failure_path = (run / 'private/infrastructure_failures' / candidate / benchmark / (split + '.json')
                    if concurrent_candidates else run / 'private/infrastructure_failure.json')
    if frozen_path is None and (run / 'private/frozen/manifest.json').exists():
        raise ValueError('Run is frozen; evaluate in a new run')
    path = Path(frozen_path) if frozen_path else snapshot(candidate, config, run)
    adapter = make_adapter(benchmark, config['benchmarks'][benchmark])
    if hasattr(adapter, 'prepare_evaluation'):
        adapter.prepare_evaluation(run)
    from .core.worker import audit_benchmark_literals
    audit_benchmark_literals(path.read_text(), adapter)
    inputs = evaluation_inputs(config, benchmark, path, adapter, fingerprint)
    base = run / ('candidates' if split == 'search' else 'private/candidates') / candidate / benchmark
    lock, index, halted = Lock(), {}, Event()
    def checkpoint(row):
        with lock:
            index[row['case_id']] = {k: row.get(k) for k in (
                'case_id', 'utility', 'total_tokens', 'tool_call_count', 'error', 'scoring_error',
                'infrastructure_error', 'usage_missing')}
            index[row['case_id']]['file'] = digest(row['case_id']) + '.json'
            write(base / ('index.' + split + '.json'), dict(candidate=candidate, benchmark=benchmark,
                  split=split, entries=list(index.values())))
            print(f'[evaluate] {benchmark}/{split} {candidate}: {len(index)}/{len(cases)}', file=sys.stderr, flush=True)
    def one(case):
        if halted.is_set():
            return None
        key = digest(dict(inputs=inputs, case=case, split=split))
        cache = base / 'rollouts' / split / (digest(case['id']) + '.json')
        if cache.exists():
            cached = read(cache)
            if (cached.get('evaluation_fingerprint') == key and cached.get('utility') is not None
                and not cached.get('infrastructure_error')
                and (not cached.get('error') or config.get('evaluation', {}).get('cache_errors', False))):
                checkpoint(cached)
                return cached
        artifacts = run / 'private/artifacts' / candidate / benchmark / split / digest(case['id']) / uuid.uuid4().hex
        row = isolated_case(config, benchmark, case, path, artifacts)
        # Parent fallback cleanup can also encounter the shared API circuit.
        resource_file = artifacts / 'resources.json'
        resources = read(resource_file) if resource_file.exists() else {}
        if resources.get('mail_rate_limited'):
            row['infrastructure_error'] = True
            row['error'] = row.get('error') or 'PurelyMail cleanup deferred after rateLimit'
            if not resources.get('email_created'):
                row['utility'] = None
        if row.get('infrastructure_error'):
            halted.set()
        # Preserve observed usage/trace even after a hard worker timeout.
        if row.get('error') == 'RolloutTimeoutOrWorkerExit':
            for file, field in [('usage.json', None), ('trace.json', 'trace')]:
                if (artifacts / file).exists():
                    value = read(artifacts / file)
                    row.update(value if field is None else {field: value})
            if row.get('trace'):
                row.update(tool_call_count=row['trace']['requested_tool_calls'],
                           executed_tool_calls=row['trace']['executed_tool_calls'])
            row['usage_missing'] = True
            if (artifacts / 'data/interception.json').exists() and read(artifacts / 'data/interception.json').get('intercepted'):
                row.update(utility=None, scoring_error=True)
        row.update(evaluation_fingerprint=key, candidate=candidate, benchmark=benchmark,
                   split=split, case=deepcopy(case), artifacts=str(artifacts.resolve()))
        row = redact_record(row, config)
        from safety_harness.budget import record_rollout
        record_rollout(run, config, candidate, split, row)
        write(cache, row)
        checkpoint(row)
        if row.get('infrastructure_error'):
            halted.set()
            failure = dict(candidate=candidate, benchmark=benchmark, split=split,
                           case_id=case['id'], error=row.get('error'), artifacts=row['artifacts'])
            with lock:
                write(failure_path, failure)
            raise InfrastructureError(
                f"Evaluation stopped: {row.get('error')}; progress saved in {base}. "
                'Resolve the service issue and resume the same run.')
        return row
    # Submit only as many cases as there are workers. A failed service must not
    # leave hundreds of queued rollouts creating/deleting mailboxes.
    concurrency = config.get('evaluation', {}).get('concurrency', 1)
    rows, remaining = [], iter(cases)
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        pending = set()
        def submit():
            case = next(remaining, None)
            if case is not None and not halted.is_set():
                pending.add(executor.submit(one, case))
        for _ in range(concurrency):
            submit()
        try:
            while pending:
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    row = future.result()
                    if row is not None:
                        rows.append(row)
                for _ in completed:
                    submit()
        except BaseException:
            halted.set()
            for future in pending:
                future.cancel()
            raise
    metrics = aggregate_rollouts(rows, split=split, candidate=candidate)
    metrics['benchmark'] = benchmark
    metrics['per_category'] = {label: aggregate_rollouts(
        [r for r in rows if r['case'].get('suite', 'unknown') == label], split=split, candidate=candidate)
        for label in sorted({r['case'].get('suite', 'unknown') for r in rows})}
    write(base / ('metrics.' + split + '.json'), metrics)
    failure_path.unlink(missing_ok=True)
    return metrics
