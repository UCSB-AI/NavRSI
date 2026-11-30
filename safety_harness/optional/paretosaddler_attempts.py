"""Attempt-aware native evaluator bridge; no cached rollout is duplicated as a repeat.

Currency pricing is explicit and frozen. Token-cost experiments require a distinct
variant; this module never labels tokens as dollars. The outer common ledger sees
all child attempt journals recursively, including failed attempts.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path

from safety_harness.budget import admit_stage
from safety_harness.core.worker import audit
from safety_harness.storage import digest, read, write


@dataclass(frozen=True)
class FrozenPricing:
    pricing_id: str
    input_usd_per_million: float
    output_usd_per_million: float

    def __post_init__(self):
        if not self.pricing_id or any(type(v) not in (float,int) or not math.isfinite(v) or v<=0
            for v in (self.input_usd_per_million,self.output_usd_per_million)):
            raise ValueError('Explicit positive frozen USD token prices required')

    @property
    def method_variant(self):return 'paretosaddler-native-usd'

    @property
    def native_cost_unit(self):return 'usd'

    def cost(self,row):
        if row.get('usage_missing',True):raise ValueError('Missing usage cannot establish native dollar cost')
        counts=[row.get('input_tokens'),row.get('output_tokens')]
        if any(type(v) is not int or v<0 for v in counts):raise ValueError('Canonical input/output counts required')
        value=(counts[0]*self.input_usd_per_million+counts[1]*self.output_usd_per_million)/1000000
        if value<=0:raise ValueError('Native dollar objective requires positive execution cost')
        return value


@dataclass(frozen=True)
class TokenCost:
    """Explicit adapted objective; upstream numeric currency slot is NOT USD."""
    pricing_id: str = 'canonical-total-tokens-per-million-v1'

    @property
    def method_variant(self):return 'paretosaddler-token-adapted'

    @property
    def native_cost_unit(self):return 'million_tokens'

    def cost(self,row):
        value=row.get('total_tokens')
        if row.get('usage_missing',True) or type(value) is not int or value<=0:
            raise ValueError('Observed positive total tokens required for token-cost variant')
        return value/1000000


class AttemptEvaluator:
    def __init__(self,*,provider,harness_space,run,search_cases,heldout_ids,score,pricing,budget):
        self.provider,self.harness_space,self.run=provider,harness_space,Path(run)
        self.cases={case['id']:case for case in search_cases}
        self.heldout=set(heldout_ids);self.score,self.pricing,self.budget=score,pricing,dict(budget)
        if len(self.cases)!=len(search_cases) or set(self.cases)&self.heldout:raise ValueError('Invalid search boundary')
        self.fingerprint=digest(dict(provider=provider.fingerprint,pricing=pricing.__dict__,bridge='independent-common-trial-v2',method_variant=pricing.method_variant,native_cost_unit=pricing.native_cost_unit))

    async def evaluate(self,candidate,cases,context):
        from autosaddler.v2.core.domain import ArtifactRef,Cost,Evaluation,Observation
        if context.split not in {'train','development'} or context.purpose not in {'train_before','train_after','development'}:
            raise ValueError('Optimizer may evaluate search-only train/development')
        if (not cases or any(c.case_id not in self.cases or c.case_id in self.heldout or c.split!=context.split for c in cases)
            or len({c.case_id for c in cases})!=len(cases)):
            raise ValueError('Native cases must be distinct search IDs')
        materialized=self.harness_space.materialize(candidate,'evaluate')
        try:
            components=json.loads((materialized.root/'candidate.json').read_text())
        finally:materialized.release()
        if set(components)!={'hooks.py'}:raise ValueError('Pareto candidate must contain exactly hooks.py')
        code=components['hooks.py'];audit(code)
        name='pareto_'+digest(code);observations=[]
        for case in cases:
            for repetition in range(context.repetitions):
                old=context.attempt_sink.completed(candidate_id=candidate.candidate_id,case_id=case.case_id,repetition=repetition)
                if old is not None:
                    observations.append(old);continue
                if not admit_stage(self.run,self.budget):raise RuntimeError('Common optimization token budget exhausted')
                ident,number=context.attempt_sink.start(candidate_id=candidate.candidate_id,case_id=case.case_id,repetition=repetition)
                trial=self.run/'private/paretosaddler/attempt_runs'/digest(ident)
                path=trial/'candidates'/name/'hooks.py';path.parent.mkdir(parents=True,exist_ok=True)
                if path.exists() and path.read_text()!=code:raise ValueError('Attempt code drift')
                path.write_text(code)
                write(trial/'private/attempt.json',dict(execution_id=ident,case_id=case.case_id,repetition=repetition,
                    native_operation=context.operation_id,candidate=candidate.candidate_id,pricing=self.pricing.__dict__,
                    method_variant=self.pricing.method_variant,native_cost_unit=self.pricing.native_cost_unit))
                try:
                    self.provider.evaluate(trial,name,[self.cases[case.case_id]],'search')
                    row=read(trial/'candidates'/name/self.provider.name/'rollouts/search'/(digest(case.case_id)+'.json'))
                    if row.get('infrastructure_error') or row.get('scoring_error') or row.get('error'):
                        raise ValueError('Infrastructure/scoring/agent-error attempts are not native quality observations')
                    score=self.score(row);native_cost=self.pricing.cost(row)
                    if type(score) not in (int,float) or not math.isfinite(score) or not 0<=score<=1:
                        raise ValueError('Selection score must be finite in [0,1]')
                    cost=Cost(rollouts=1,input_tokens=row['input_tokens'],output_tokens=row['output_tokens'],currency_amount=native_cost)
                    observation=Observation.create(candidate_id=candidate.candidate_id,case_id=case.case_id,
                        split=context.split,repetition=repetition,disposition='success' if score>0 else 'task_failure',
                        score=score,evaluator_fingerprint=self.fingerprint,attempts=number,cost=cost,
                        output=None,trace=None,metadata={'execution_id':ident,'common_trial_run':str(trial),'pricing_id':self.pricing.pricing_id,
                            'method_variant':self.pricing.method_variant,'native_cost_unit':self.pricing.native_cost_unit})
                    context.attempt_sink.complete(ident,observation,cost);observations.append(observation)
                except Exception as error:
                    # Native failure record plus durable common provider journals;
                    # never invent a passing/zero-scored observation.
                    context.attempt_sink.fail(ident,type(error).__name__,Cost())
                    raise
        return Evaluation(evaluation_id=digest(context.operation_id),candidate_id=candidate.candidate_id,
            split=context.split,purpose=context.purpose,iteration=context.iteration,
            requested_case_ids=tuple(c.case_id for c in cases),observations=tuple(observations),
            artifact_dir=ArtifactRef(uri='evaluations/common-'+digest(context.operation_id),kind='common-native-attempts'))
