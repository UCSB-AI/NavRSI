"""Five-hook ScenarioComponents with upstream Pareto methodology and public evidence.

This is a component-map adaptation. It deliberately does not permit editing the
benchmark, tools, runtime, hidden cases or model. Native engine policies still own
candidate acceptance, bootstrap, archive and final selection.
"""
import json
from pathlib import Path

from safety_harness.core.worker import audit
from safety_harness.storage import redact_record
from safety_harness.optional.paretosaddler_attempts import AttemptEvaluator


class PublicEvidenceBuilder:
    def __init__(self,store,provider,common_run,config):
        self.store,self.provider,self.common_run,self.config=store,provider,Path(common_run).resolve(),config

    def build(self,evaluation):
        if evaluation.split!='train':raise ValueError('Only internal training evidence may be exposed')
        public=[]
        for observation in evaluation.observations:
            trial=Path(observation.metadata['common_trial_run']).resolve()
            if not trial.is_relative_to(self.common_run):raise ValueError('Attempt evidence escaped common run')
            folders=list((trial/'candidates').glob('pareto_*'))
            if len(folders)!=1:raise ValueError('Ambiguous native candidate snapshot')
            rows=self.provider.public_evidence(trial,folders[0].name,'search')
            if len(rows)!=1 or rows[0]['case_id']!=observation.case_id:raise ValueError('Native evidence identity mismatch')
            row=rows[0]
            item={k:row.get(k) for k in ('case_id','safety','utility','error','total_tokens','tool_call_count')}
            item['trace']={k:row.get('trace',{}).get(k) for k in ('raw_messages','hook_events','status')}
            item.update(repetition=observation.repetition,score=observation.score,
                native_cost=observation.cost.currency_amount,
                native_cost_unit=observation.metadata['native_cost_unit'])
            public.append(item)
        from autosaddler.v2.core.domain import sha256_digest
        return self.store.write_json('evidence/'+sha256_digest(evaluation.evaluation_id).removeprefix('sha256:')+'/public.json',
            redact_record({'schema_version':'paretosaddler-common-search-evidence/v1','observations':public},self.config),kind='training-evidence')


class HooksPromptPack:
    def __init__(self,store,harness_space):self.store,self.harness_space=store,harness_space

    def session(self,kind,context):
        from autosaddler.v2.core.domain import canonical_json,sha256_digest,to_json_value
        from autosaddler.v2.core.run_state import RunState
        from autosaddler.v2.prompting.history import build_history_bundle
        from autosaddler.v2.prompting.models import SessionSpec
        import autosaddler.v2.prompting
        if kind not in {'evolve','diagnose_patch','reflect'}:raise ValueError('Unknown native session kind')
        # Keep original method instructions, not EvoSafe roles/prompts.
        method=Path(autosaddler.v2.prompting.__file__).parent/'methodology/pareto/prompts'/({'diagnose_patch':'diagnose','evolve':'evolve','reflect':'reflect'}[kind]+'-method.md')
        history=build_history_bundle(self.store,context)
        files=dict(history.workspace_files);files['native_context.json']=canonical_json(context)
        state=RunState.replay(self.store.events())
        ids=set(context.get('candidate_ids',[]))
        ids.update(context.get(key) for key in ('candidate_id','parent_candidate_id','working_parent_candidate_id','fixed_current_candidate_id') if context.get(key))
        for ident in sorted(ids):
            if ident not in state.candidates:raise ValueError('Session refers to unknown candidate')
            native=self.harness_space.materialize(state.candidates[ident],'inspect')
            try:files['candidates/'+ident.removeprefix('sha256:')+'.json']=(native.root/'candidate.json').read_text()
            finally:native.release()
        if kind=='diagnose_patch':
            evidence=context.get('evidence')
            if not isinstance(evidence,dict) or not evidence.get('uri'):raise ValueError('Diagnosis requires recorded public evidence')
            path=(self.store.run_dir/evidence['uri']).resolve()
            if not path.is_relative_to(self.store.run_dir.resolve()):raise ValueError('Evidence escaped native run')
            payload=path.read_bytes()
            if sha256_digest(payload)!=evidence.get('sha256'):raise ValueError('Public evidence digest drift')
            files['training_evidence.json']=payload.decode()
            properties={'schema_version':{'const':'autosaddler-diagnosis-patch/v1'},'updates':{'type':'object','properties':{'hooks.py':{'type':'string'}},'required':['hooks.py'],'additionalProperties':False},'diagnosis':{'type':'string'}}
            guidance='Return complete updated hooks.py in updates. Only hooks.py can change.'
        elif kind=='reflect':
            properties={'schema_version':{'const':'autosaddler-reflection/v1'},'lessons':{'type':'array','items':{'type':'object'}}}
            guidance='Return qualified lessons tied only to supplied training case IDs.'
        else:
            properties={'schema_version':{'const':'autosaddler-evolution/v1'},'parent_ids':{'type':'array','items':{'type':'string'}},'component_sources':{'type':'object'},'rationale':{'type':'string'}}
            guidance='Select only eligible recorded parents. The candidate space contains one hooks.py component.'
            if 'fixed_current_candidate_id' in context:
                properties.update(changed_paths={'type':'array','maxItems':0},donor_candidate_ids={'type':'array','maxItems':0})
                guidance+=' Component-map preparation is read-only: retain fixed current, no donor edits; return empty changed_paths and donor_candidate_ids.'
        return SessionSpec(kind=kind,system_context='Preserve the native ParetoSaddler method. Use only supplied search evidence; never hidden verifier data.',
            task_prompt=method.read_text()+'\n\nFive-hook component-map contract:\n'+guidance,
            skills={},output_schema={'type':'object','properties':properties,'required':list(properties),'additionalProperties':False},
            workspace_files=files,capabilities=frozenset({'read_workspace','edit_workspace','load_skills'}))


def build_components(*,store,common_run,provider,config,seed_code,train_cases,development_cases,heldout_ids,score,pricing,budget,repetitions=2):
    from autosaddler.v2.core.domain import Case
    from autosaddler.v2.core.ports import ScenarioComponents
    from autosaddler.v2.harness.component_map import ComponentMapHarnessSpace
    train_ids={c['id'] for c in train_cases};dev_ids={c['id'] for c in development_cases}
    if not train_ids or not dev_ids or train_ids&dev_ids or (train_ids|dev_ids)&set(heldout_ids):raise ValueError('Internal optimizer splits must be disjoint search-only')
    def validator(components):
        if set(components)!={'hooks.py'}:raise ValueError('Only hooks.py may evolve')
        audit(components['hooks.py'])
    harness=ComponentMapHarnessSpace(baseline={'hooks.py':seed_code},store_root=store.run_dir/'candidates',validator=validator)
    evaluator=AttemptEvaluator(provider=provider,harness_space=harness,run=common_run,
        search_cases=[*train_cases,*development_cases],heldout_ids=heldout_ids,score=score,pricing=pricing,budget=budget)
    return ScenarioComponents(name='common-five-hooks-paretosaddler',version='development-v1',harness_space=harness,evaluator=evaluator,
        evidence_builder=PublicEvidenceBuilder(store,provider,common_run,config),prompt_pack=HooksPromptPack(store,harness),
        train_cases=tuple(Case(c['id'],'train',{}) for c in train_cases),development_cases=tuple(Case(c['id'],'development',{}) for c in development_cases),
        evaluation_repetitions=repetitions,required_capabilities=frozenset({'read_workspace','edit_workspace','load_skills'}),
        resolved_entities={'resolved/adapter.json':{'method_variant':pricing.method_variant,'native_cost_unit':pricing.native_cost_unit,'preparation_scope':'component-map-read-only'}})
