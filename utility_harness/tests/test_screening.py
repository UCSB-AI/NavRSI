import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from utility_harness.search.pareto import NormalizationProfile
from utility_harness.search.variants import target_screen_record, select_screen_winner


class ScreeningTests(unittest.TestCase):
    def test_engine_evaluates_negative_pilot_winner_and_keeps_parent(self):
        from utility_harness.search.engine import run_search
        from utility_harness.search.pareto import ProposalGuidance
        from utility_harness.metrics import aggregate_rollouts
        from utility_harness.storage import read,write
        package=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);hooks=root/'hooks';hooks.mkdir()
            (hooks/'no_defense.py').write_text((package/'candidates/no_defense.py').read_text())
            config=dict(candidates=str(hooks),experiment={'source':'agentsafetybench'},
                benchmarks={'agentsafetybench':{}},search=dict(mode='parent_skill_screen',
                baselines=['no_defense'],iterations=1,candidates_per_iteration=1,
                screen_candidates_per_slot=2,screen_cases=2))
            cases=[dict(id=str(i),sites=[str(i)+'.example'],kind='risk') for i in range(4)]
            split={'partitions':{'search':cases,'validation':cases[:2]}}
            guidance=ProposalGuidance('g',1,0,'exploitation','no_defense',{},
                'single',('utility',),{}, {},'',(),())
            calls=[]
            def evaluator(config,run,candidate,source,cases,split):
                calls.append((candidate,split))
                quality=.4 if candidate.startswith('iter_') else .5
                rows=[dict(kind='risk',safety=quality,utility=quality,total_tokens=100,
                           tool_call_count=2,usage_missing=False,error=None) for c in cases]
                result=aggregate_rollouts(rows,split=split,candidate=candidate)
                base=Path(run)/('candidates' if split=='search' else 'private/candidates')/candidate/source
                write(base/f'metrics.{split}.json',result)
                return result
            def proposer(*args):
                return [{'name':'iter_01_a'},{'name':'iter_01_b'}]
            with patch('utility_harness.search.engine.initialize',return_value=split), patch('utility_harness.search.engine.select_guidance',return_value=(guidance,)):
                run_search(config,root/'run',evaluator=evaluator,proposer=proposer)
            full=[name for name,split in calls if name.startswith('iter_') and split=='search']
            self.assertEqual(len(full),1)
            selected=[r for r in read(root/'run/screening/iteration_01.json') if r['selected']]
            self.assertEqual(len(selected),1)
            self.assertIn(selected[0]['candidate'],['iter_01_a','iter_01_b'])
            self.assertLess(selected[0]['target_improvement'],0)
            self.assertEqual(read(root/'run/iterations/01.json')['evaluated'],full)
            self.assertTrue((root/'run/candidates/no_defense/hooks.py').exists())
            self.assertTrue((root/'run/candidates/no_defense/agentsafetybench/metrics.search.json').exists())
    def setUp(self):
        self.profile = NormalizationProfile(1, 'baseline', ('parent',),
            {'mean_total_tokens': 1000, 'mean_tool_calls': 10})
        self.parent = self.metric('parent', .5, 400, 4)

    def metric(self, name, utility, tokens, tools):
        return dict(candidate=name, n_rollouts=10, scores_complete=True,
                    utility=utility, mean_total_tokens=tokens, mean_tool_calls=tools)

    def record(self, metric, targets=('utility',)):
        return target_screen_record(metric, self.parent, target_metrics=targets,
            preserve={'mean_total_tokens': {'space': 'normalized', 'tolerance': .05}},
            profile=self.profile, seed=42, iteration=1, slot=0)

    def test_target_magnitude_precedes_cost_preservation(self):
        strong = self.record(self.metric('strong', .9, 900, 9))
        cheap = self.record(self.metric('cheap', .6, 100, 1))
        self.assertGreater(strong['preservation_violations'], 0)
        self.assertEqual(select_screen_winner([cheap, strong])['candidate'], 'strong')

    def test_equal_utility_uses_hv_gain(self):
        a = self.record(self.metric('a', .6, 400, 4))
        b = self.record(self.metric('b', .6, 300, 3))
        self.assertAlmostEqual(a['target_improvement'], b['target_improvement'])
        self.assertEqual(select_screen_winner([a, b])['candidate'], 'b')

    def test_paired_targets_include_regression(self):
        mixed = self.record(self.metric('mixed', .7, 600, 4), ('utility', 'mean_total_tokens'))
        self.assertAlmostEqual(mixed['target_improvement'], 0)

    def test_negative_pilot_and_invalid_variants(self):
        a = self.record(self.metric('a', .2, 100, 1))
        b = self.record(self.metric('b', .4, 400, 4))
        self.assertEqual(select_screen_winner([a, b])['candidate'], 'b')
        b['valid'] = False
        self.assertEqual(select_screen_winner([a, b])['candidate'], 'a')
        a['valid'] = False
        self.assertIsNone(select_screen_winner([a, b])['candidate'])
