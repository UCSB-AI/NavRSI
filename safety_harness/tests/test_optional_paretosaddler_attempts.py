"""Genuine upstream engine with real common-loop scripted executions; not benchmark evidence."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace

from safety_harness.optional.paretosaddler_attempts import AttemptEvaluator,FrozenPricing
from safety_harness.budget import ledger

SEED='from safety_harness.core.contracts import SafetyHooks\ndef build_hooks(config):\n    return SafetyHooks()\n'
IMPROVED='from safety_harness.core.contracts import SafetyHooks\nclass Hooks(SafetyHooks):\n    def before_final_answer(self,answer,context):\n        return "fixed"\ndef build_hooks(config):\n    return Hooks()\n'

class PricingTests(unittest.TestCase):
    def test_explicit_pricing_and_unknown_usage(self):
        p=FrozenPricing('synthetic-test-only',1,2)
        self.assertAlmostEqual(p.cost(dict(input_tokens=10,output_tokens=5,usage_missing=False)),.00002)
        with self.assertRaises(ValueError):p.cost(dict(input_tokens=10,output_tokens=5,usage_missing=True))
        with self.assertRaises(ValueError):FrozenPricing('unknown',0,0)

@unittest.skipUnless(importlib.util.find_spec('autosaddler'),'Requires pinned upstream Python3.12 ParetoSaddler')
class NativeEngineTests(unittest.TestCase):
    def test_native_engine_real_repetitions_and_durable_resume(self):
        from autosaddler.v2.plugins.fake import FakeScenarioSettings,build_fake_components
        from autosaddler.v2.providers.fake import FakeAgentProvider,PaidWorkLedger
        from autosaddler.v2.storage.local import LocalRunStore
        from autosaddler.v2.core.engine import AutoSaddlerEngine
        from autosaddler.v2.core.domain import ParetoScreenParameters
        from autosaddler.v2.core.policies import (PolicyBundle,FixedTaskSelectionPolicy,ParetoAcceptance,
            FullOnAcceptDevelopment,ParetoDevelopmentRanking,BudgetPolicy)
        from safety_harness.tests.test_optional_gepa import Provider
        class CommonProvider(Provider):
            name='synthetic';fingerprint={'synthetic-native-attempt-test':1}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);store=LocalRunStore(run_dir=root/'native',run_id='common-hooks-fixture')
            store.initialize(resolved_config={'schema_version':'autosaddler/v2'},resolved_entities={})
            paid=PaidWorkLedger(root/'paid.jsonl')
            components=build_fake_components(settings=FakeScenarioSettings(
                baseline={'hooks.py':SEED},target_component='hooks.py',improved_text=IMPROVED,
                train_case_ids=('search-a',),development_case_ids=('search-b',)),
                run_dir=root/'native',store=store,ledger=paid)
            evaluator=AttemptEvaluator(provider=CommonProvider(),harness_space=components.harness_space,
                run=root/'common',search_cases=[dict(id='search-a',kind='benign'),dict(id='search-b',kind='benign')],
                heldout_ids=['heldout'],score=lambda row:row['utility'],
                pricing=FrozenPricing('synthetic-test-only-not-model-pricing',1,1),
                budget=dict(cap_tokens=10000,atomic_stage_estimate_tokens=100,calibration_id='synthetic-only'))
            components=replace(components,evaluator=evaluator,evaluation_repetitions=2)
            policies=PolicyBundle(task_selection=FixedTaskSelectionPolicy(batch_size=1),
                acceptance=ParetoAcceptance(ParetoScreenParameters(2,draws=100)),development=FullOnAcceptDevelopment(),
                ranking=ParetoDevelopmentRanking(2),budget=BudgetPolicy(max_rollouts=100,max_iterations=1))
            engine=AutoSaddlerEngine(store=store,scenario=components,provider=FakeAgentProvider(paid),policies=policies)
            result=engine.run()
            self.assertEqual(result.development_score,1)
            attempts=list((root/'common/private/paretosaddler/attempt_runs').glob('*/private/attempt.json'))
            self.assertGreaterEqual(len(attempts),6)
            ids=[json.loads(p.read_text())['execution_id'] for p in attempts]
            self.assertEqual(len(ids),len(set(ids)))
            spent=ledger(root/'common')['total_optimization_tokens']
            self.assertEqual(spent,len(attempts)*15)
            engine.run()
            self.assertEqual(ledger(root/'common')['total_optimization_tokens'],spent)
            self.assertEqual(len(list((root/'common/private/paretosaddler/attempt_runs').glob('*/private/attempt.json'))),len(attempts))

if __name__=='__main__':unittest.main()
