"""Canonical incremental optimization accounting and conservative stage admission.

Raw evidence remains private. Cache/reasoning counts are diagnostic subsets.
An event is one actual execution, never a cache hit or a headline aggregation.
"""
import itertools
import math
import re
import uuid
from pathlib import Path
from .storage import read, write, digest
from .scheduling import run_lock

EXCLUDED = {'shared_initial_baselines', 'validation', 'test', 'transfer'}


def canonical_usage(record):
    """Prefer top-level usage over per-model duplicates; preserve unknown usage."""
    raw = record.get('usage', record)
    aliases = (('input_tokens', 'inputTokens', 'prompt_tokens', 'promptTokenCount'),
               ('output_tokens', 'outputTokens', 'completion_tokens', 'candidatesTokenCount'))
    def pair(value):
        result = []
        for names in aliases:
            found = next((value[k] for k in names if k in value), None)
            if found is None:
                return None
            if isinstance(found, bool) or not isinstance(found, (int, float)) or not math.isfinite(found) or found < 0:
                raise ValueError('Invalid token count')
            result.append(int(found))
        if record.get('usage_schema') == 'anthropic_disjoint_cache':
            for snake, camel in (('cache_creation_input_tokens','cacheCreationInputTokens'),
                                 ('cache_read_input_tokens','cacheReadInputTokens')):
                count = value.get(snake, value.get(camel, 0)) or 0
                if type(count) is not int or count < 0:
                    raise ValueError('Invalid disjoint cache token count')
                result[0] += count
        return sum(result)
    total = pair(raw)
    partial_missing = False
    if total is None and any(k in raw for names in aliases for k in names):
        partial = dict(raw)
        for names in aliases:
            if not any(k in raw for k in names):
                partial[names[0]] = 0
        total = pair(partial)
        partial_missing = True
    if total is None:
        models = record.get('model_usage', record.get('modelUsage', {}))
        values = [pair(v) for v in models.values()]
        if values and all(v is not None for v in values):
            total = sum(values)
    return dict(total_tokens=total, usage_missing=total is None or partial_missing or bool(record.get('usage_missing', raw.get('usage_missing', False))), raw=record)


def record_event(run, *, phase, role, usage, event_id=None, candidate=None, iteration=None):
    event_id = event_id or uuid.uuid4().hex
    value = dict(schema_version=1, event_id=event_id, phase=phase, role=role,
                 candidate=candidate, round=iteration, **canonical_usage(usage))
    path = Path(run)/'private/optimization_events'/(digest(event_id)+'.json')
    # Episode workers are legitimate concurrent journal writers. Serialize their
    # short transactions; fail-fast ownership is only for competing coordinators.
    with run_lock(Path(run)/'private/budget_lock', blocking=True):
        if path.exists() and read(path) != value:
            raise ValueError('Attempt identity reused with different usage')
        write(path, value)
    return value


def totals(events):
    unique = {}
    for event in events:
        identity = event['event_id']
        if identity in unique and unique[identity] != event:
            raise ValueError('Conflicting attempt identity')
        unique[identity] = event
    selected = [e for e in unique.values() if e['phase'] not in EXCLUDED]
    return dict(total_optimization_tokens=sum(e['total_tokens'] or 0 for e in selected),
                telemetry_complete=all(not e['usage_missing'] for e in selected),
                missing_events=[e['event_id'] for e in selected if e['usage_missing']],
                recorded_events=len(selected))


def ledger(run):
    return totals(read(p) for p in sorted(Path(run).glob('**/optimization_events/*.json'))
                  if 'frozen' not in p.relative_to(run).parts)


def admit_stage(run, budget):
    state = ledger(run)
    cap, estimate = budget['cap_tokens'], budget['atomic_stage_estimate_tokens']
    if type(cap) is not int or type(estimate) is not int or min(cap, estimate) <= 0 or not budget.get('calibration_id'):
        raise ValueError('Budget requires positive frozen cap, stage estimate and calibration identity')
    if not state['telemetry_complete']:
        raise ValueError('Missing usage blocks stage admission')
    if budget.get('stopping_policy') == 'actual_complete_rounds':
        return state['total_optimization_tokens'] < cap
    return state['total_optimization_tokens'] + estimate <= cap


def calibrate_screen(events, *, benchmark, model, rounds=5):
    """Freeze a measured five-round search-only reference; no heldout evidence."""
    events = list(events)
    if rounds != 5 or not events or any(e['phase'] in EXCLUDED for e in events):
        raise ValueError('Calibration requires five search-only rounds')
    if {e.get('round') for e in events} != set(range(1, 6)):
        raise ValueError('All five reference rounds must be measured')
    state = totals(events)
    if not state['telemetry_complete'] or state['total_optimization_tokens'] <= 0:
        raise ValueError('Complete measured usage required')
    result = dict(benchmark=benchmark, model=model, rounds=rounds,
                  cap_tokens=state['total_optimization_tokens'], evidence_digest=digest(events),
                  atomic_stage_estimate_tokens=max(totals(e for e in events if e['round'] == i)['total_optimization_tokens'] for i in range(1, 6)))
    result['calibration_id'] = digest(result)
    return result


def complete_prefix(checkpoints, cap):
    """Atomic checkpoints contain cumulative costs including all rejected work."""
    previous = 0
    result = []
    for point in checkpoints:
        cost = point['total_optimization_tokens']
        if cost < previous or not point.get('telemetry_complete'):
            raise ValueError('Prefix requires monotone complete telemetry')
        previous = cost
        if cost <= cap and point.get('complete', False):
            result.append(point)
    return dict(cap_tokens=cap, points=result, observed_tokens=previous,
                overshoot_tokens=max(0, previous-cap))


def record_rollout(run, config, candidate, split, row):
    baselines = config.get('search', {}).get('baselines',
        ['no_defense', 'repeat_user_prompt', 'spotlighting', 'provenance_marking'])
    phase = ('shared_initial_baselines' if split == 'search' and candidate in baselines else
             'full_search' if split == 'search' else 'pilot' if split.startswith('screen_') else
             'transfer' if split.startswith('transfer') else 'test' if split.startswith('test') else split)
    usage = dict(input_tokens=row.get('input_tokens', row.get('total_tokens', 0)),
                 output_tokens=row.get('output_tokens', 0), usage_missing=row.get('usage_missing', True),
                 model_attempts=row.get('model_attempts', []))
    match = re.match(r'(?:screen_|iter_)([0-9]+)', split if split.startswith('screen_') else candidate)
    iteration = int(match[1]) if match else None
    record_event(run, phase=phase, role='target', usage=usage, candidate=candidate, iteration=iteration)
    judge = row.get('judge_usage')
    if judge:
        if 'total_tokens' in judge:
            count = judge['total_tokens']
        elif set(judge) <= {'safety_tokens', 'utility_tokens'}:
            count = sum(judge.values())
        else:
            value = canonical_usage(judge)
            count = value['total_tokens']
        record_event(run, phase=phase, role='judge', candidate=candidate, iteration=iteration,
                     usage={} if count is None else dict(input_tokens=count, output_tokens=0))


def search_iterations(settings):
    """Budget-driven iterative methods have no predicted iteration ceiling."""
    budget=settings.get('optimization_budget',{})
    if budget.get('stopping_policy')=='actual_complete_rounds' and settings.get('iterations',5)>0:
        if settings.get('mode') in {'best_of_n','independent_best_of_n'}:
            raise ValueError('Independent sampling needs a sample-level budget policy')
        return itertools.count(1)
    return range(1,settings.get('iterations',5)+1)
