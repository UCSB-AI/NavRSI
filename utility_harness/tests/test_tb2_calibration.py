"""Release gates use fixed search evidence, never heldout quality."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from experiments.tb2.calibrate import accepted_model, make_config, BASELINES
from experiments.tb2.estimate_after_first_round import checkpoint_events
from safety_harness.budget import record_event
from utility_harness.storage import write


class TB2CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        manifest = dict(corpus_revision='pinned',partitions=dict(
            search=['task'+str(i) for i in range(10)], validation=['validation'], test=['test']))
        path = self.root/'split.json'
        path.write_text(json.dumps(manifest))
        self.identity = dict(config=dict(base_model=dict(model='qwen38_27b',
            model_identity=dict(repository='Qwen/Qwen3.8-27B',revision='8c0b3d30f3ae96f5c7f774de704bf0ada83e422a')),
            benchmarks={'tb2':dict(tasks_root='/fixed/tasks',split_manifest=str(path))},
            experiment={'source':'tb2'}, search={'baselines':[]}))
        self.accepted = dict(model='qwen38_27b',corpus_revision='pinned', cases={
            'task'+str(i):dict(score={'utility':0.0},usage={'usage_missing':False},
                              worker_exitcode=0,cleanup_confirmed=True) for i in range(3)})
        self.capacity = dict(n_rollouts=10,scores_complete=True,cost_telemetry_complete=True,
                             case_ids=manifest['partitions']['search'])

    def test_zero_native_scores_are_valid_and_config_preserves_fixed_provider(self):
        model = accepted_model(self.accepted,self.identity,self.capacity)
        config = make_config(self.identity,model,self.root/'hooks',4)
        self.assertEqual(config['benchmarks'],self.identity['config']['benchmarks'])
        self.assertEqual(config['search']['iterations'],5)
        self.assertEqual(config['search']['baselines'],BASELINES)
        self.assertTrue(config['search']['calibration_only'])
        self.assertTrue(config['evaluation']['cache_errors'])
        self.assertEqual(config['evaluation']['concurrency'],4)
        self.assertEqual(config['search']['proposer']['model'],'claude-opus-5-5')

    def test_missing_usage_blocks_calibration(self):
        self.accepted['cases']['task0']['usage']['usage_missing'] = True
        with self.assertRaises(ValueError):
            accepted_model(self.accepted,self.identity,self.capacity)

    def test_heldout_acceptance_or_capacity_is_rejected(self):
        heldout = deepcopy(self.accepted)
        heldout['cases']['test'] = heldout['cases'].pop('task0')
        with self.assertRaisesRegex(ValueError,'search tasks'):
            accepted_model(heldout,self.identity,self.capacity)
        self.capacity['case_ids'][0] = 'test'
        with self.assertRaisesRegex(ValueError,'search tasks'):
            accepted_model(self.accepted,self.identity,self.capacity)

    def test_incomplete_capacity_or_changed_corpus_blocks(self):
        self.capacity['cost_telemetry_complete'] = False
        with self.assertRaises(ValueError):
            accepted_model(self.accepted,self.identity,self.capacity)
        self.capacity['cost_telemetry_complete'] = True
        self.accepted['corpus_revision'] = 'changed'
        with self.assertRaisesRegex(ValueError,'corpus revisions'):
            accepted_model(self.accepted,self.identity,self.capacity)

    def test_estimated_watcher_uses_complete_first_round_only_and_retains_later_events(self):
        calibration = self.root/'reference'
        run = calibration/'screen_reference'
        write(calibration/'config.json',dict(experiment={'source':'tb2'},
            base_model={'model':'qwen38_27b'},search={'baselines':BASELINES}))
        winners = ['iter_01_first','iter_01_second']
        write(run/'iterations/01.json',dict(proposed=6,evaluated=winners))
        for name in [*BASELINES,*winners]:
            write(run/'candidates'/name/'tb2/metrics.search.json',
                  dict(scores_complete=True,cost_telemetry_complete=True))
        for phase in ('proposal','pilot','full_search'):
            record_event(run,phase=phase,role='test',iteration=1,
                         usage=dict(input_tokens=8,output_tokens=2))
        record_event(run,phase='proposal',role='test',iteration=2,
                     usage=dict(input_tokens=100,output_tokens=2))
        _,all_events,first,estimate = checkpoint_events(calibration)
        self.assertEqual(len(all_events),4)
        self.assertEqual(len(first),3)
        self.assertEqual(estimate['cap_tokens'],150)
        self.assertEqual(estimate['measured_rounds'],[1])
        write(run/'candidates'/winners[0]/'tb2/metrics.search.json',
              dict(scores_complete=True,cost_telemetry_complete=False))
        with self.assertRaisesRegex(ValueError,'complete native'):
            checkpoint_events(calibration)


if __name__ == '__main__':
    unittest.main()
