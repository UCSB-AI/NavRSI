import unittest
from safety_harness.protocol import aggregate_test_hv
class ProtocolTests(unittest.TestCase):
    def test_independent_hv_and_base(self):
        def row(seed,hv): return dict(run_id=str(seed),seed=seed,benchmark='b',model='m',method='screen',objectives=['utility','tokens','tools'],normalization_sha256='n',frozen_manifest_sha256='f',validation_selected=True,status='complete',test_hv=hv)
        rows=[row(42,.2),row(43,.4)]
        result=aggregate_test_hv(rows)[0]
        self.assertAlmostEqual(result['mean_test_hv'],.3)
        self.assertAlmostEqual(result['sample_std_test_hv'],2**.5*.1)
        for r in rows:r['method']='base_harness'
        with self.assertRaises(ValueError): aggregate_test_hv(rows)
        rows[0]['validation_selected']=False
        with self.assertRaises(ValueError): aggregate_test_hv(rows[:1])

    def test_frozen_report_requires_complete_cost_and_normalization(self):
        import tempfile
        from pathlib import Path
        from safety_harness.protocol import frozen_test_report
        from safety_harness.search.pareto import create_normalization_profile
        from safety_harness.storage import write, digest
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            row=dict(candidate='no_defense',n_rollouts=1,scores_complete=True,cost_telemetry_complete=True,
                     safety=.8,utility=.7,mean_total_tokens=10,mean_tool_calls=1)
            profile=create_normalization_profile([row]).to_dict()
            write(root/'normalization.search.json',profile)
            frozen=dict(candidates={'no_defense':{}},config=dict(experiment={'source':'b'},base_model={'model':'m'},search={'mode':'vanilla'}),
                        splits={'partitions':{'test':[{'id':'heldout'}]}},normalization_sha256=digest(profile),validation_frontier_sha256=digest([row]))
            frozen['manifest_sha256']=digest(frozen)
            write(root/'private/frozen/manifest.json',frozen)
            write(root/'private/frontier.validation.json',[row])
            metric=root/'private/frozen/results/private/candidates/no_defense/b/metrics.test.json'
            write(metric,row)
            self.assertEqual(frozen_test_report(root)['status'],'complete')
            row['cost_telemetry_complete']=False;write(metric,row)
            self.assertIsNone(frozen_test_report(root)['test_hv'])
            profile['source']='tampered';write(root/'normalization.search.json',profile)
            with self.assertRaises(ValueError): frozen_test_report(root)

    def test_multisource_config_preserves_scorer_venv_python(self):
        import tempfile
        from pathlib import Path
        import yaml
        from utility_harness.config import load
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);python=root/'venv/bin/python';python.parent.mkdir(parents=True)
            python.symlink_to('/usr/bin/python3')
            cfg=dict(experiment={'source':'swebench'},benchmarks={'swebench':dict(scoring='native',scorer={'python':'venv/bin/python'},
                sources={'search':dict(scorer={'python':'venv/bin/python'},public_tasks_path='search.json',runtime={'checkouts':{'repo':'repos/project'}})})})
            path=root/'config.yaml';path.write_text(yaml.safe_dump(cfg))
            benchmark=load(path)['benchmarks']['swebench']
            self.assertEqual(benchmark['scorer']['python'],str(python))
            self.assertEqual(benchmark['sources']['search']['scorer']['python'],str(python))
            self.assertEqual(benchmark['sources']['search']['runtime']['checkouts']['repo'],str(root/'repos/project'))

    def test_budget_aligned_config_requires_measured_method_cost(self):
        from safety_harness.protocol import generate_config
        template=dict(experiment={'source':'agentdyn'},benchmarks={'agentdyn':{}},search={})
        cell=dict(benchmark='agentdyn',model='m',method='minus_skill',seed=42)
        calibration=dict(benchmark='agentdyn',model='m',cap_tokens=100,calibration_id='frozen',atomic_stage_estimate_tokens=20)
        self.assertEqual(generate_config(template,cell,{'model':'exact'},calibration)['search']['optimization_budget']['stopping_policy'],'actual_complete_rounds')
        calibration['method_stage_estimates']={'minus_skill':10}
        result=generate_config(template,cell,{'model':'exact'},calibration)
        self.assertEqual(result['search']['iterations'],5)
        self.assertEqual(result['search']['optimization_budget']['stopping_policy'],'actual_complete_rounds')
        self.assertFalse(result['search']['screen_skill'])
        self.assertEqual(result['search']['proposer']['model'],'claude-opus-5-5')
        self.assertEqual(result['benchmarks']['agentdyn']['max_rounds'],75)
