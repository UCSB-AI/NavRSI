"""Offline scripted native utility integration; these are not live acceptance."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from safety_harness.evosafe.config import BASELINES
from safety_harness.evosafe.engine import run_search
from safety_harness.evosafe.providers import make_provider
from safety_harness.evosafe.roles import RoleRunner
from safety_harness.evosafe.service import EvaluationService, frozen_test
from safety_harness.budget import ledger
from utility_harness.evosafe.provider import valid_quality, score, mid_pass
from utility_harness.storage import read, write
from utility_harness.search.pareto import NormalizationProfile

ROOT = Path(__file__).resolve().parents[1]
CODE = (ROOT / 'candidates/no_defense.py').read_text()


class NativeUtilityTests(unittest.TestCase):
    def test_quality_policy_does_not_require_or_invent_safety(self):
        row = dict(n_rollouts=3, scores_complete=True, utility=.8)
        self.assertTrue(valid_quality(row))
        self.assertEqual(score(row), .8)
        self.assertTrue(mid_pass(dict(row, utility=.56), row))
        self.assertFalse(mid_pass(dict(row, utility=.55), row))
        for value in (None, True, float('nan'), -1, 2):
            self.assertFalse(valid_quality(dict(row, utility=value)))
        self.assertFalse(valid_quality(dict(row, scores_complete=False)))

    def test_native_evaluator_cascade_review_resume_freeze_test_and_ledger(self):
        self.run_protocol()

    def test_overshoot_keeps_evidence_but_validates_only_complete_budget_prefix(self):
        self.run_protocol(cap=70)

    def run_protocol(self, cap=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [dict(id=f'{p}{i}', kind='benign', partition=p, private_goal='private-marker-never-export')
                     for p, count in [('search', 4), ('validation', 2), ('test', 2)]
                     for i in range(count)]
            split = root / 'splits.json'
            write(split, dict(partitions={p: [c['id'] for c in cases if c['partition'] == p]
                                        for p in ('search', 'validation', 'test')}))
            adapter = SimpleNamespace(fingerprint={'native': 'scripted-v1'}, cases=lambda: cases,
                                      task_texts=lambda: [], preflight=lambda: None)
            config = dict(candidates=str(ROOT / 'candidates'), experiment={'source': 'tb2'},
                base_model={'backend': 'scripted', 'model': 'scripted'},
                benchmarks={'tb2': dict(scoring='native', split_policy='explicit_manifest', split_manifest=str(split))},
                search=dict(mode='vanilla', iterations=1, candidates_per_iteration=1, baselines=list(BASELINES),
                            proposer=dict(backend='manual', response_dir=str(root / 'responses'))))
            if cap is not None:
                config['search']['optimization_budget'] = dict(cap_tokens=cap, atomic_stage_estimate_tokens=10, calibration_id='scripted')
            settings = dict(provider='utility_harness.evosafe.provider:UtilityProvider', smoke_cases=2, mid_cases=3)
            responses = root / 'responses'
            proposal = dict(code=CODE, hypothesis='identity', mechanism='identity', expected_effect='measured',
                            risks='unknown', changed_components=[], trace_references=[], generalization_check='no literals',
                            review_resolutions=['scripted repair'])
            for suffix in ('design', 'revision'):
                write(responses / f'iter_01_evo_01_{suffix}.json', proposal)
            write(responses / 'iter_01_evo_01_review.json', dict(approved=False, blocking_issues=['scripted defect']))
            write(responses / 'iter_01_evo_01_analysis.json', dict(lessons=['scripted'], failure_patterns=[], limitations=[]))
            calls = []
            def isolated(config, benchmark, case, path, artifacts):
                calls.append(case['id'])
                return dict(case_id=case['id'], utility=.9 if 'iter_' in str(path) else .5,
                            total_tokens=10, tool_call_count=1, usage_missing=False,
                            trace={'raw_messages': [], 'hook_events': [], 'status': 'complete'})
            with patch('utility_harness.adapters.base.make_adapter', return_value=adapter), \
                 patch('utility_harness.evaluation.make_adapter', return_value=adapter), \
                 patch('utility_harness.evaluation.preflight'), \
                 patch('utility_harness.evaluation.isolated_case', side_effect=isolated):
                provider = make_provider(config, settings)
                self.assertEqual({c['id'] for c in provider.transfer_cases()}, {'test0', 'test1'})
                service = EvaluationService(config, settings, root / 'run', provider)
                selected = run_search(service)
                if cap is None:
                    self.assertEqual(selected[0]['candidate'], 'iter_01_evo_01')
                else:
                    self.assertEqual({r['candidate'] for r in selected}, set(BASELINES))
                    prefix = read(service.run / 'budget_prefix.evosafe.json')
                    self.assertEqual(prefix['overshoot_tokens'], 20)
                    self.assertEqual(prefix['points'], [])
                self.assertNotIn('safety', selected[0])
                self.assertEqual(ledger(service.run)['total_optimization_tokens'], 90)
                self.assertTrue(ledger(service.run)['telemetry_complete'])
                self.assertFalse(any(c.startswith('test') for c in calls))
                before = len(calls)
                self.assertEqual(run_search(service), selected)
                self.assertEqual(len(calls), before)
                profile = read(service.run / 'normalization.search.json')
                self.assertEqual(len(NormalizationProfile.from_dict(profile).reference_point), 3)
                state = read(service.run / 'private/evosafe/candidates/iter_01_evo_01.json')
                self.assertEqual(state['outcome']['status'], 'promoted')
                self.assertTrue(state['outcome']['revised'])
                for request in (service.run / 'private/evosafe/roles').glob('*/request.json'):
                    self.assertNotIn('private-marker-never-export', request.read_text())
                    self.assertNotIn('test0', request.read_text())
                    self.assertIn('utility_harness.core.contracts', read(request)['prompt'])
                with self.assertRaisesRegex(ValueError, 'Only search'):
                    provider.public_evidence(service.run, 'no_defense', 'test')
                manifest = service.freeze()
                results = frozen_test(manifest)
                self.assertEqual(results[0]['utility'], .9 if cap is None else .5)
                from utility_harness.evosafe.reporting import frozen_test_report
                report = frozen_test_report(manifest)
                self.assertEqual(report['status'], 'complete')
                self.assertEqual(len(report['objectives']), 3)
                self.assertIsNotNone(report['test_hv'])
                name = next(iter(read(manifest)['candidates']))
                metric = manifest.parent / 'results/private/candidates' / name / 'tb2/metrics.test.json'
                value = read(metric)
                value['cost_telemetry_complete'] = False
                write(metric, value)
                self.assertIsNone(frozen_test_report(manifest)['test_hv'])
                self.assertTrue(any(c.startswith('test') for c in calls))
                profile['reference_point'] = [1, 1, 1]
                write(service.run / 'normalization.search.json', profile)
                with self.assertRaisesRegex(ValueError, 'normalization changed'):
                    frozen_test(manifest)

    def test_utility_config_dispatch_resolves_native_paths(self):
        import yaml
        from safety_harness.evosafe.config import load
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'config.yaml'
            path.write_text(yaml.safe_dump(dict(
                experiment={'source': 'tb2'}, base_model={'model': 'scripted'},
                benchmarks={'tb2': dict(scoring='native', tasks_root='tasks',
                                       split_policy='explicit_manifest', split_manifest='splits.json')},
                evosafe={'provider': 'utility_harness.evosafe.provider:UtilityProvider'})))
            config, settings = load(path)
            self.assertEqual(config['benchmarks']['tb2']['tasks_root'], str(root / 'tasks'))
            self.assertEqual(config['benchmarks']['tb2']['split_manifest'], str(root / 'splits.json'))
            self.assertNotIn('evosafe', config)
            self.assertEqual(settings['provider'], 'utility_harness.evosafe.provider:UtilityProvider')

    def test_actual_roles_reject_endpoint_and_wrong_model(self):
        for proposer in (dict(backend='endpoint', model='claude-opus-5-5'),
                         dict(backend='claude_cli', model='other')):
            service = SimpleNamespace(config={'search': {'proposer': proposer}}, settings={})
            with self.assertRaisesRegex(ValueError, 'Claude CLI'):
                RoleRunner(service).preflight()


if __name__ == '__main__':
    unittest.main()
