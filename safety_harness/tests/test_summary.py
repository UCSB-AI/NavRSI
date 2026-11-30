import tempfile
import unittest
from pathlib import Path

from safety_harness.metrics import aggregate_rollouts
from safety_harness.search.pareto import create_normalization_profile, frontier_quality
from safety_harness.storage import read, write
from safety_harness.summary import summarize, summarize_split


class SummaryTests(unittest.TestCase):
    def row(self, name, n=2, quality=.5):
        return aggregate_rollouts([dict(safety=quality,utility=quality,total_tokens=10,
            tool_call_count=1,usage_missing=False,kind='risk') for _ in range(n)],
            split='search',candidate=name)

    def test_joint_volume_best_values_and_partial_unscored(self):
        a=self.row('a');b=self.row('b',quality=.8)
        profile=create_normalization_profile([a])
        complete=summarize_split([a,b],{'a','b'},profile,2)
        self.assertEqual(complete['hypervolume'],frontier_quality([b],profile))
        self.assertEqual(complete['frontier_candidates'],['b'])
        self.assertEqual(complete['best']['utility'],{'value':.8,'candidates':['b']})
        partial=summarize_split([a],{'a','b'},profile,2)
        self.assertIsNone(partial['hypervolume'])
        self.assertEqual(partial['missing_candidates'],['b'])
        b['scores_complete']=False;b['safety']=None
        unscored=summarize_split([a,b],{'a','b'},profile,2)
        self.assertEqual(unscored['status'],'unscored')
        self.assertIsNone(unscored['hypervolume'])
        self.assertEqual(unscored['valid_only_hypervolume'],frontier_quality([a],profile))
        self.assertIsNone(summarize_split([a],{'a'},profile,3)['hypervolume'])

    def test_offline_summary_filters_historical_validation_and_preserves_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);a=self.row('a');b=self.row('b',quality=.8)
            write(run/'normalization.search.json',create_normalization_profile([a]).to_dict())
            write(run/'private/run.json',{'config':{'experiment':{'source':'agentdyn'},
                'search':{'mode':'vanilla','baselines':['a'],'iterations':1}}})
            write(run/'private/splits.json',{'partitions':{'search':[1,2],'validation':[1,2],
                                                         'test_id':[1,2],'test_ood':[3]}})
            write(run/'candidates/a/agentdyn/metrics.search.json',a)
            write(run/'candidates/b/agentdyn/metrics.search.json',b)
            write(run/'proposals/iteration_01.json',[{'name':'b'}])
            write(run/'frontier.search.json',[b])
            write(run/'private/candidates/b/agentdyn/metrics.validation.json',b)
            write(run/'private/candidates/historical/agentdyn/metrics.validation.json',self.row('historical',quality=1))
            write(run/'private/frozen/manifest.json',{'candidates':{'b':{}},'benchmarks':{'agentdyn':{}}})
            base=run/'private/frozen/results/private/candidates/b/agentdyn'
            write(base/'metrics.test_id.json',b)
            write(base/'metrics.test_ood.json',self.row('b',n=1))
            before=(base/'metrics.test_id.json').read_bytes()
            path=summarize(run);sections=read(path)['results']['agentdyn']
            self.assertEqual(sections['validation']['evaluated_candidates'],1)
            self.assertEqual(sections['test_id']['status'],'complete')
            self.assertEqual(sections['test_all']['status'],'partial')
            write(base/'metrics.test_all.json',self.row('b',n=3))
            summarize(run)
            self.assertEqual(read(path)['results']['agentdyn']['test_all']['status'],'complete')
            self.assertEqual((base/'metrics.test_id.json').read_bytes(),before)
