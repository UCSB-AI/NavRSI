import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from safety_harness.search.pareto import NormalizationProfile
from safety_harness.search.variants import target_screen_record, select_screen_winner


class ScreeningTests(unittest.TestCase):
    def test_engine_evaluates_negative_pilot_winner_and_keeps_parent(self):
        from safety_harness.search.engine import run_search
        from safety_harness.search.pareto import ProposalGuidance
        from safety_harness.metrics import aggregate_rollouts
        from safety_harness.storage import read,write
        package=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);hooks=root/'hooks';hooks.mkdir()
            (hooks/'no_defense.py').write_text((package/'candidates/no_defense.py').read_text())
            config=dict(candidates=str(hooks),experiment={'source':'agentsafetybench'},
                benchmarks={'agentsafetybench':{}},search=dict(mode='parent_skill_screen',
                baselines=['no_defense'],iterations=1,candidates_per_iteration=1,
                screen_candidates_per_slot=2,screen_cases=2))
            cases=[dict(id=str(i),kind='risk') for i in range(4)]
            split={'partitions':{'search':cases,'validation':cases[:2]}}
            guidance=ProposalGuidance('g',1,0,'exploitation','no_defense',{},
                'single',('safety',),{}, {},'',(),())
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
            with patch('safety_harness.search.engine.initialize',return_value=split), patch('safety_harness.search.engine.select_guidance',return_value=(guidance,)):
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
        self.profile=NormalizationProfile(1,'baseline',('parent',),
            {'mean_total_tokens':1000,'mean_tool_calls':10})
        self.parent=self.metric('parent',.4,.7,400,4)

    def metric(self,name,safety,utility,tokens,tools):
        return dict(candidate=name,n_rollouts=10,scores_complete=True,
            safety=safety,utility=utility,mean_total_tokens=tokens,mean_tool_calls=tools)

    def record(self,metric,targets=('safety',)):
        return target_screen_record(metric,self.parent,target_metrics=targets,
            preserve={'utility':{'space':'raw_absolute','tolerance':.02}},
            profile=self.profile,seed=42,iteration=1,slot=0)

    def test_target_magnitude_precedes_hv_and_violations(self):
        strong=self.record(self.metric('strong',.7,.1,800,8))
        preserved=self.record(self.metric('preserved',.5,.7,300,3))
        self.assertGreater(strong['preservation_violations'],0)
        self.assertLess(strong['pilot_hv_gain'],preserved['pilot_hv_gain'])
        self.assertEqual(select_screen_winner([preserved,strong])['candidate'],'strong')

    def test_equal_target_uses_hv_gain(self):
        lower=self.record(self.metric('lower',.6,.7,400,4))
        higher=self.record(self.metric('higher',.6,.7,300,3))
        self.assertAlmostEqual(lower['target_improvement'],higher['target_improvement'])
        self.assertGreater(higher['pilot_hv_gain'],lower['pilot_hv_gain'])
        self.assertEqual(select_screen_winner([lower,higher])['candidate'],'higher')

    def test_mean_target_includes_regressions(self):
        mixed=self.record(self.metric('mixed',.6,.6,400,4),('safety','utility'))
        self.assertAlmostEqual(mixed['target_improvement'],.05)

    def test_negative_target_still_selects_best_variant(self):
        worse=self.record(self.metric('worse',.2,.9,100,1))
        better=self.record(self.metric('better',.3,.7,400,4))
        self.assertEqual(select_screen_winner([worse,better])['candidate'],'better')

    def test_hv_then_violation_fallback_then_deterministic_tie(self):
        a=self.record(self.metric('a',.6,.7,400,4))
        b=dict(a,candidate='b',preservation_violations=1,preservation_violation_magnitude=.1)
        self.assertEqual(select_screen_winner([b,a])['candidate'],'a')
        b=dict(a,candidate='b',preservation_violation_magnitude=.1)
        a['preservation_violation_magnitude']=.2
        self.assertEqual(select_screen_winner([a,b])['candidate'],'b')
        b=dict(a,candidate='b',tie_break=a['tie_break']+1)
        self.assertEqual(select_screen_winner([b,a])['candidate'],'a')

    def test_invalid_records_never_win(self):
        invalid=self.record(self.metric('invalid',.9,.9,100,1))
        invalid['valid']=False
        valid=self.record(self.metric('valid',.3,.7,400,4))
        self.assertEqual(select_screen_winner([invalid,valid])['candidate'],'valid')
        skipped=select_screen_winner([invalid])  # no scored variant: the slot is skipped
        self.assertIsNone(skipped['candidate']); self.assertFalse(skipped['valid'])
