import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from safety_harness.optional.paretosaddler_attempts import TokenCost,FrozenPricing

@unittest.skipUnless(importlib.util.find_spec('autosaddler'),'Requires native pinned source')
class ScenarioTests(unittest.TestCase):
    def test_full_native_engine_through_cli_schema_and_public_evidence(self):
        from autosaddler.v2.storage.local import LocalRunStore
        from autosaddler.v2.core.engine import AutoSaddlerEngine
        from autosaddler.v2.core.domain import ParetoScreenParameters
        from autosaddler.v2.core.policies import (PolicyBundle,FixedTaskSelectionPolicy,ParetoAcceptance,
            FullOnAcceptDevelopment,ParetoDevelopmentRanking,BudgetPolicy)
        from safety_harness.optional.paretosaddler_scenario import build_components
        from safety_harness.optional.paretosaddler_cli import ClaudeCLIProvider
        from safety_harness.tests.test_optional_gepa import Provider
        from safety_harness.tests.test_optional_paretosaddler_attempts import SEED,IMPROVED
        from safety_harness.budget import ledger
        from safety_harness.storage import write
        class CommonProvider(Provider):
            name='synthetic';fingerprint={'synthetic-native-scenario':1}
        config=dict(base_model={},benchmarks={},search={'proposer':{'backend':'claude_cli','model':'claude-opus-5-5'}})
        budget=dict(cap_tokens=10000,atomic_stage_estimate_tokens=100,calibration_id='synthetic-only')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);common=root/'common';store=LocalRunStore(run_dir=root/'native',run_id='scenario-fixture')
            store.initialize(resolved_config={'schema_version':'autosaddler/v2'},resolved_entities={})
            scenario=build_components(store=store,common_run=common,provider=CommonProvider(),config=config,
                seed_code=SEED,train_cases=[dict(id='a',kind='benign')],development_cases=[dict(id='b',kind='benign')],
                heldout_ids=['heldout'],score=lambda row:row['utility'],pricing=TokenCost(),budget=budget,repetitions=2)
            calls=[]
            def transport(payload,settings,folder,attempt):
                calls.append(payload)
                self.assertNotIn('private_sentinel',str(payload))
                self.assertNotIn('must not reach reflection',str(payload))
                if payload['role']=='paretosaddler_diagnose_patch':
                    self.assertIn('training_evidence.json',payload['workspace_files'])
                    response={'schema_version':'autosaddler-diagnosis-patch/v1','updates':{'hooks.py':IMPROVED},'diagnosis':'fixture only'}
                elif payload['role']=='paretosaddler_reflect':response={'schema_version':'autosaddler-reflection/v1','lessons':[]}
                else:raise AssertionError(payload['role'])
                usage={'input_tokens':7,'output_tokens':3};write(folder/'cli_001.json',{'usage':usage})
                return response,usage,False
            policies=PolicyBundle(task_selection=FixedTaskSelectionPolicy(batch_size=1),
                acceptance=ParetoAcceptance(ParetoScreenParameters(2,draws=100)),development=FullOnAcceptDevelopment(),
                ranking=ParetoDevelopmentRanking(2),budget=BudgetPolicy(max_rollouts=100,max_iterations=1))
            with patch('safety_harness.optional.paretosaddler_cli.RoleRunner.claude',side_effect=transport):
                result=AutoSaddlerEngine(store=store,scenario=scenario,provider=ClaudeCLIProvider(config,common,budget),policies=policies).run()
            self.assertEqual(result.development_score,1)
            self.assertEqual([p['role'] for p in calls],['paretosaddler_diagnose_patch','paretosaddler_reflect'])
            self.assertEqual(ledger(common)['total_optimization_tokens'],140)
            observed=store.events_of_type('EvaluationAttemptCompleted')
            self.assertEqual({e.payload['observation']['metadata']['native_cost_unit'] for e in observed},{'million_tokens'})
            self.assertEqual({e.payload['observation']['metadata']['method_variant'] for e in observed},{'paretosaddler-token-adapted'})
    def test_token_cost_is_explicit_and_scale_invariant(self):
        p=TokenCost();self.assertEqual(p.native_cost_unit,'million_tokens')
        self.assertEqual(p.method_variant,'paretosaddler-token-adapted')
        self.assertEqual(p.cost({'total_tokens':20,'usage_missing':False})/p.cost({'total_tokens':10,'usage_missing':False}),2)
        self.assertEqual(FrozenPricing('fixture',1,1).native_cost_unit,'usd')
        with self.assertRaises(ValueError):p.cost({'total_tokens':10,'usage_missing':True})
if __name__=='__main__':unittest.main()
