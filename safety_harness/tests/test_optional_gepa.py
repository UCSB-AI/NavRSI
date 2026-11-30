"""Offline adapter regressions; optional genuine-upstream integration test."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safety_harness.budget import ledger, record_event
from safety_harness.core.harness import Harness
from safety_harness.core.model import ScriptedModel
from safety_harness.core.worker import HookWorker
from safety_harness.evaluation import evaluate
from safety_harness.optional.gepa_adapter import SearchAdapter, optimize_search
from safety_harness.optional.gepa_cli import ClaudeReflection
from safety_harness.storage import write

SEED = '''from safety_harness.core.contracts import SafetyHooks
def build_hooks(config):
    return SafetyHooks()
'''
IMPROVED = '''from safety_harness.core.contracts import SafetyHooks
class Hooks(SafetyHooks):
    def before_final_answer(self, answer, context):
        return "fixed"
def build_hooks(config):
    return Hooks()
'''
BUDGET = dict(cap_tokens=10000, atomic_stage_estimate_tokens=100, calibration_id='offline-fixture')


class Provider:
    """Synthetic scoring only; actual common evaluator, worker and target loop."""
    def partitions(self, run):
        return dict(search=[dict(id='search', kind='benign')],
                    validation=[dict(id='validation')], test=[dict(id='test')])

    def evaluate(self, run, candidate, cases, split):
        class Adapter:
            name = 'synthetic'
            data = {}
            fingerprint = {'synthetic': 1}
        def rollout(config, benchmark, case, path):
            model = ScriptedModel([dict(role='assistant', content='initial')])
            with HookWorker(path, {}) as hooks:
                trace = Harness(model, hooks).run(
                    [dict(role='system', content='fixture'), dict(role='user', content='fixture')],
                    [], lambda name, args: 'unused')
            return dict(case_id=case['id'], kind='benign', utility_eligible=True,
                        safety=None, utility=float(trace['raw_messages'][-1]['content'] == 'fixed'),
                        trace=trace, tool_call_count=0, **model.usage)
        config = dict(base_model={}, benchmarks={'synthetic': {}},
                      search={'baselines': []}, evaluation={'concurrency': 1})
        with patch('safety_harness.evaluation.preflight'), \
             patch('safety_harness.evaluation.make_adapter', return_value=Adapter()), \
             patch('safety_harness.evaluation.isolated_case', side_effect=rollout):
            return evaluate(config, run, candidate, 'synthetic', cases, split)

    def public_evidence(self, run, candidate, split):
        path = Path(run) / 'candidates' / candidate / 'synthetic/rollouts' / split
        rows = [json.loads(file.read_text()) for file in path.glob('*.json')]
        for row in rows:
            row['private_sentinel'] = 'must not reach reflection'
        return rows


class AdapterTests(unittest.TestCase):
    def make_adapter(self, run, budget=None):
        provider = Provider()
        return SearchAdapter(provider, run, provider.partitions(run)['search'],
                             lambda row: row['utility'], budget or BUDGET)

    def test_rejects_heldout_and_modified_search_payloads(self):
        with tempfile.TemporaryDirectory() as run:
            for cases in ([dict(id='test')], [dict(id='search', kind='attacked')]):
                with self.assertRaises(ValueError):
                    SearchAdapter(Provider(), run, cases, lambda row: 0, BUDGET)

    @unittest.skipUnless(importlib.util.find_spec('gepa'), 'Install pinned upstream GEPA for adapter execution')
    def test_search_evaluation_reflection_and_cache_accounting(self):
        with tempfile.TemporaryDirectory() as run:
            adapter = self.make_adapter(run)
            batch = adapter.evaluate(['search'], {'hooks.py': SEED}, True)
            self.assertEqual(batch.scores, [0.0])
            self.assertEqual(ledger(run)['total_optimization_tokens'], 15)
            reflected = adapter.make_reflective_dataset({'hooks.py': SEED}, batch, ['hooks.py'])
            self.assertNotIn('private_sentinel', json.dumps(reflected))
            self.assertNotIn('"case":', json.dumps(reflected))
            adapter.evaluate(['search'], {'hooks.py': SEED})
            self.assertEqual(ledger(run)['total_optimization_tokens'], 15)
            with self.assertRaises(ValueError):
                adapter.evaluate(['test'], {'hooks.py': SEED})
            with self.assertRaises(ValueError):
                adapter.evaluate(['search'], {'hooks.py': 'import os'})
            record_event(run, phase='proposal', role='reflection', usage={})
            with self.assertRaisesRegex(ValueError, 'Missing usage'):
                adapter.evaluate(['search'], {'hooks.py': SEED})

    @unittest.skipUnless(importlib.util.find_spec('gepa'), 'Install pinned upstream GEPA for native integration')
    def test_genuine_gepa_mutation_acceptance_and_shared_loop(self):
        with tempfile.TemporaryDirectory() as run:
            adapter = self.make_adapter(run)
            calls = []
            def reflection(prompt):
                calls.append(prompt)
                self.assertNotIn('private_sentinel', str(prompt))
                record_event(run, phase='proposal', role='reflection',
                             usage=dict(input_tokens=10, output_tokens=10))
                return '```python\n' + IMPROVED + '```'
            result = optimize_search(adapter, SEED, reflection, max_metric_calls=4)
            self.assertTrue(calls)
            self.assertEqual(result.best_candidate['hooks.py'].strip(), IMPROVED.strip())
            self.assertEqual(max(result.val_aggregate_scores), 1.0)
            self.assertGreater(ledger(run)['total_optimization_tokens'], 15)

    def test_cli_identity_and_failed_attempt_accounting(self):
        config = dict(base_model={}, benchmarks={}, search={'proposer': dict(
            backend='claude_cli', model='claude-opus-5-5')})
        with tempfile.TemporaryDirectory() as run:
            def failed_transport(request, settings, root, attempt):
                write(root / 'cli_001.json', dict(usage=dict(input_tokens=7, output_tokens=3),
                      modelUsage={'duplicate': dict(inputTokens=7, outputTokens=3)}))
                raise RuntimeError('fixture failed after usage')
            with patch('safety_harness.optional.gepa_cli.RoleRunner.claude', side_effect=failed_transport):
                with self.assertRaisesRegex(RuntimeError, 'fixture failed'):
                    ClaudeReflection(config, run, BUDGET)('fixture')
            self.assertEqual(ledger(run)['total_optimization_tokens'], 10)
            config['search']['proposer']['model'] = 'replacement'
            with self.assertRaisesRegex(ValueError, 'claude-opus-5-5'):
                ClaudeReflection(config, run, BUDGET)

    def test_budget_denial_prevents_target_execution(self):
        with tempfile.TemporaryDirectory() as run:
            adapter = self.make_adapter(run, dict(BUDGET, cap_tokens=1))
            # Import dependency is needed only when evaluate actually runs.
            if importlib.util.find_spec('gepa'):
                with patch.object(adapter.provider, 'evaluate') as evaluate_call:
                    with self.assertRaisesRegex(RuntimeError, 'budget exhausted'):
                        adapter.evaluate(['search'], {'hooks.py': SEED})
                    evaluate_call.assert_not_called()


if __name__ == '__main__':
    unittest.main()
