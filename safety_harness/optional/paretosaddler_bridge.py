"""Partial observation boundary for original ParetoSaddler, not an optimizer.

No search method is registered. Native bootstrap promotion requires measured USD
and genuinely distinct repeated executions; legacy rollout cache entries do not
provide those guarantees. The coordinator must supply an attempt-aware evaluator.
"""
import math


def to_native_evaluation(*, candidate_id, case_ids, search_ids, heldout_ids,
                         rows, repetitions, purpose, iteration, artifact_dir):
    """Convert explicitly priced search attempts to upstream immutable records.

    Rows are trusted private execution records. Never pass them to a proposer;
    use the provider's redacted search evidence export for that purpose.
    """
    if purpose not in {'train_before', 'train_after', 'development'}:
        raise ValueError('Only optimizer search purposes are permitted')
    if (not case_ids or len(set(case_ids)) != len(case_ids)
            or not set(case_ids) <= set(search_ids) or set(case_ids) & set(heldout_ids)):
        raise ValueError('Native training and development must both be search-only')
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError('Positive repetition count required')
    expected = {(key, repetition) for key in case_ids for repetition in range(repetitions)}
    seen, executions = set(), set()
    for row in rows:
        key = (row['case_id'], row['repetition'])
        if key in seen or key not in expected:
            raise ValueError('Repeated observations must match exact case/repetition grid')
        identity = row.get('execution_id')
        if not identity or identity in executions or row.get('cached') is not False:
            raise ValueError('Each repetition requires a distinct uncached execution identity')
        seen.add(key)
        executions.add(identity)
        for field in ('score', 'usd_cost'):
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError('Native Pareto screening requires finite score and measured USD cost')
        if not 0 <= row['score'] <= 1 or row['usd_cost'] <= 0 or not row.get('pricing_id'):
            raise ValueError('Native score must be in [0,1]; positive USD needs frozen pricing identity')
        if row.get('usage_missing', True):
            raise ValueError('Missing usage cannot establish a priced native observation')
        for field in ('input_tokens', 'output_tokens'):
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError('Canonical input/output counts required')
        if row.get('disposition') not in {'success', 'task_failure'}:
            raise ValueError('Infrastructure/scoring failures cannot be valid Pareto observations')
    if seen != expected:
        raise ValueError('Missing repeated executions')
    # Import genuine upstream records only after validating the interface.
    from autosaddler.v2.core.domain import ArtifactRef, Cost, Evaluation, Observation, sha256_digest, canonical_json
    split = 'development' if purpose == 'development' else 'train'
    observations = tuple(Observation.create(
        candidate_id=candidate_id, case_id=row['case_id'], split=split,
        evaluator_fingerprint=row['evaluator_fingerprint'],
        repetition=row['repetition'], disposition=row['disposition'], score=row['score'],
        objectives={}, output=None, trace=None, attempts=1,
        cost=Cost(rollouts=1, input_tokens=row['input_tokens'], output_tokens=row['output_tokens'],
                  currency_amount=row['usd_cost']),
        metadata={'execution_id': row['execution_id'], 'pricing_id': row['pricing_id']})
        for row in rows)
    return Evaluation(evaluation_id=sha256_digest(canonical_json([row['execution_id'] for row in rows])),
                      candidate_id=candidate_id, split=split, purpose=purpose, iteration=iteration,
                      requested_case_ids=tuple(case_ids), observations=observations,
                      artifact_dir=ArtifactRef(uri=artifact_dir, kind='evaluation'))
