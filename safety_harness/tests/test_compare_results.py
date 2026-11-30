import importlib.util
import tempfile
import unittest
from pathlib import Path
from safety_harness.storage import write
from safety_harness.search.pareto import NormalizationProfile


@unittest.skipUnless(importlib.util.find_spec('matplotlib') and importlib.util.find_spec('numpy'), 'plot extras not installed')
class CompareResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from safety_harness.analysis import compare_results
        cls.plot=compare_results

    def fixture(self,root):
        write(root/'private/run.json',{'config':{'experiment':{'source':'agentdyn'}}})
        return NormalizationProfile(1,'baseline',('no_defense',),{'mean_total_tokens':100,'mean_tool_calls':10})

    def row(self,name,split='search',tokens=20,judge=0):
        return dict(candidate=name,split=split,n_rollouts=2,n_errors=0,
            scores_complete=True,cost_telemetry_complete=False,safety=.5,utility=.5,
            mean_total_tokens=tokens/2,mean_tool_calls=2,total_tokens=tokens,judge_total_tokens=judge)

    def test_screen_both_stage_usage_counts_in_same_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root/'private/proposer_usage/iteration_01_skill.json', {'usage': {'input_tokens': 7}})
            write(root/'private/proposer_usage/iteration_01.json', {'usage': {'output_tokens': 11}})
            write(root/'private/proposer_usage/iteration_02_skill.json', {'usage': {'input_tokens': 99}})
            self.assertEqual(self.plot.proposer_tokens(root, 1), 18)

    def test_budget_counts_pilot_and_judge_and_cache_tokens_without_double_counting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);profile=self.fixture(root)
            write(root/'candidates/no_defense/agentdyn/metrics.search.json',self.row('no_defense',tokens=1000))
            write(root/'candidates/iter_01_a/agentdyn/metrics.search.json',self.row('iter_01_a',tokens=20,judge=4))
            write(root/'private/candidates/no_defense/agentdyn/metrics.screen_01.json',self.row('no_defense','screen_01',10,2))
            write(root/'private/candidates/iter_01_rejected/agentdyn/metrics.screen_01.json',self.row('iter_01_rejected','screen_01',30,3))
            write(root/'private/candidates/no_defense/agentdyn/metrics.validation.json',self.row('no_defense','validation',9999))
            write(root/'private/proposer_usage/iteration_01.json',dict(usage=dict(input_tokens=10,output_tokens=20,cache_creation_input_tokens=30,cache_read_input_tokens=40),model_usage={'model':{'inputTokens':9999}}))
            curve=self.plot.method_curve(root,profile)
            self.assertEqual(curve[0]['evaluation_rollouts'],0)
            self.assertEqual(curve[0]['total_tokens'],0)
            self.assertEqual(curve[1]['evaluation_rollouts'],6)
            self.assertEqual(curve[1]['evaluation_tokens'],69)
            self.assertEqual(curve[1]['proposal_tokens'],100)
            self.assertEqual(curve[1]['total_tokens'],169)
            self.assertTrue(self.plot.valid(self.row('a')))
            self.assertEqual(len(self.plot.OBJECTIVES),4)

    def test_frozen_test_loading_and_single_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            write(root/'private/frozen/results/private/candidates/iter_01_a/agentdyn/metrics.test_all.json',self.row('iter_01_a','test_all'))
            self.assertEqual(len(self.plot.load_rows(root,'test_all')),1)
            self.assertEqual(self.plot.load_rows(root,'validation'),[])
            self.assertEqual(list(self.plot.parse_methods([f'vanilla={root}'])),['vanilla'])

    def test_shapley_shared_frontier_and_missing_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile=self.fixture(Path(tmp))
            row=self.row('a')
            attributed=self.plot.shapley_hv_coverage({'a':[row],'b':[dict(row,candidate='b')]},profile)
            self.assertAlmostEqual(attributed['a']['hypervolume_coverage'],.5)
            self.assertAlmostEqual(attributed['b']['hypervolume_coverage'],.5)
            row['utility']=None
            self.assertFalse(self.plot.valid(row))

    def test_independent_prefix_replay_budget_and_hv(self):
        import csv
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);profile=self.fixture(root)
            write(root/'private/run.json',{'config':{'experiment':{'source':'agentdyn'},'search':{'mode':'independent_best_of_n'}}})
            write(root/'candidates/no_defense/agentdyn/metrics.search.json',self.row('no_defense'))
            for i in (1,2):
                name=f'iter_01_sample_{i:04d}_candidate'
                row=self.row(name);row['safety']=.5+i*.1
                write(root/f'candidates/{name}/agentdyn/metrics.search.json',row)
                sample=root/f'private/independent_sampling/iteration_01/sample_{i:04d}'
                write(sample/'accepted.json',{'proposal':{'name':name,'independent_sample':i}})
                write(sample/'usage_attempts/one.json',{'usage':{'input_tokens':3,'output_tokens':2}})
            output=root/'plots'
            self.plot.independent_sampling_curves({'independent':root},profile,output,{'independent':'blue'})
            with (output/'tables/independent-sampling-curves.csv').open() as handle:
                rows=list(csv.DictReader(handle))
            self.assertEqual([int(r['samples']) for r in rows],[0,1,2])
            self.assertEqual(float(rows[-1]['total_tokens']),50)
            self.assertGreater(float(rows[-1]['hypervolume']),float(rows[0]['hypervolume']))
            self.assertTrue((output/'independent-hv-vs-samples.png').exists())
