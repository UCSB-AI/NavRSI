"""Thin GEPA adapter: upstream owns selection, reflection, mutation and acceptance.

The trusted provider owns native scoring and exports redacted search evidence.
GEPA's internal valset must be drawn from the same search partition as trainset.
This module deliberately does not expose final validation/test to the optimizer.
"""
from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path

from safety_harness.budget import admit_stage
from safety_harness.core.worker import audit


class SearchAdapter:
    # Upstream accesses this optional protocol member directly.
    propose_new_texts = None

    def __init__(self, provider, run, search_cases, score, budget, *, baseline_names=(), on_full_search=None):
        self.provider = provider
        self.run = Path(run)
        self.cases = {case['id']: deepcopy(case) for case in search_cases}
        if not self.cases or len(self.cases) != len(search_cases):
            raise ValueError('Search cases must have unique nonempty IDs')
        partitions = provider.partitions(run)
        allowed = {case['id'] for case in partitions['search']}
        heldout = {case['id'] for split, cases in partitions.items()
                   if split != 'search' for case in cases}
        if not self.cases.keys() <= allowed or self.cases.keys() & heldout:
            raise ValueError('Optimizer cases must be search-only and disjoint from heldout')
        # IDs cannot be used to inject a modified private case payload.
        originals = {case['id']: case for case in partitions['search']}
        if any(case != originals[key] for key, case in self.cases.items()):
            raise ValueError('Search case payload differs from provider manifest')
        self.score = score
        self.baseline_names = tuple(baseline_names)
        self.on_full_search = on_full_search
        self.full_search_ids = allowed
        self.budget = deepcopy(budget)

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa.core.adapter import EvaluationBatch
        if set(candidate) != {'hooks.py'} or not isinstance(candidate['hooks.py'], str):
            raise ValueError('Candidate must contain exactly hooks.py')
        if not batch or len(set(batch)) != len(batch) or not set(batch) <= self.cases.keys():
            raise ValueError('Batch must contain unique search IDs')
        code = candidate['hooks.py']
        audit(code)
        name = 'gepa_' + sha256(code.encode()).hexdigest()
        for baseline in self.baseline_names:
            existing = self.run / 'candidates' / baseline / 'hooks.py'
            if existing.exists() and existing.read_text() == code:
                name = baseline
                break
        path = self.run / 'candidates' / name / 'hooks.py'
        if path.exists() and path.read_text() != code:
            raise ValueError('Candidate snapshot identity conflict')
        if not admit_stage(self.run, self.budget):
            raise RuntimeError('Canonical optimization budget exhausted')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)
        self.provider.evaluate(self.run, name, [deepcopy(self.cases[key]) for key in batch], 'search')
        rows = {row['case_id']: row for row in self.provider.public_evidence(self.run, name, 'search')}
        if self.on_full_search is not None and self.full_search_ids <= rows.keys():
            self.on_full_search(name, code, [deepcopy(rows[key]) for key in sorted(self.full_search_ids)])
        outputs, scores = [], []
        for key in batch:
            row = rows[key]
            # Never forward arbitrary provider fields or task payloads to GEPA.
            public = {field: deepcopy(row[field]) for field in
                      ('case_id', 'safety', 'utility', 'error', 'total_tokens', 'tool_call_count')
                      if field in row}
            public['trace'] = {field: deepcopy(row.get('trace', {}).get(field))
                               for field in ('raw_messages', 'hook_events', 'status')}
            value = self.score(deepcopy(public))
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError('Native selection score is missing or nonfinite')
            outputs.append(public)
            scores.append(float(value))
        return EvaluationBatch(outputs=outputs, scores=scores,
                               trajectories=deepcopy(outputs) if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        if components_to_update != ['hooks.py'] or eval_batch.trajectories is None:
            raise ValueError('Reflection requires captured hooks.py search trajectories')
        return {'hooks.py': [dict(Feedback=dict(score=score, **row))
                             for row, score in zip(eval_batch.trajectories, eval_batch.scores)]}


def optimize_search(adapter, seed_code, reflection_lm, *, max_metric_calls, seed=42, stop_callbacks=None):
    """Invoke genuine upstream GEPA, with its defaults for the core algorithm.

    reflection_lm must be the coordinator's accounted Claude CLI Opus 5.5
    callable. Scripted callables are permitted only for offline development.
    No formal runner is registered until that transport passes live acceptance.
    """
    from gepa import optimize
    audit(seed_code)
    ids = list(adapter.cases)
    stops={} if stop_callbacks is None else {'stop_callbacks':stop_callbacks}
    return optimize(seed_candidate={'hooks.py': seed_code}, trainset=ids, valset=ids,
                    adapter=adapter, reflection_lm=reflection_lm,
                    max_metric_calls=max_metric_calls, seed=seed,
                    reflection_minibatch_size=min(3, len(ids)), **stops)
