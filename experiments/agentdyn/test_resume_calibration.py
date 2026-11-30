import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.agentdyn import resume_calibration as recovery
from safety_harness.storage import read, write


class ResumeCalibrationTests(unittest.TestCase):
    def test_clean_restart_does_not_import_adaptive_or_unknown_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            origin, target = Path(tmp)/'old', Path(tmp)/'new'
            write(origin/'config.json', dict(search=dict(proposer=dict(timeout_seconds=2400))))
            write(origin/'identity.json', dict(source_snapshot='immutable'))
            write(origin/'throughput/summary.json', dict(scored=10, usage_complete=True))
            (origin/'hook_sources').mkdir()
            (origin/'hook_sources/base.py').write_text('initial')
            write(origin/'screen_reference/iterations/04.json', dict(evaluated=['adaptive']))
            state = dict(telemetry_complete=False, missing_events=['timeout'])
            with patch.dict(os.environ, SLURM_JOB_ID='test'), patch.object(recovery, 'ledger', return_value=state):
                recovery.prepare_clean_restart(origin, target, 7200)
            self.assertFalse((target/'screen_reference').exists())
            self.assertTrue((origin/'screen_reference/iterations/04.json').exists())
            self.assertEqual(read(target/'config.json')['search']['proposer']['timeout_seconds'], 7200)
            self.assertEqual(read(target/'clean_restart_provenance.json')['previous_ledger'], state)

    def test_resume_keeps_failed_usage_and_blocks_budget_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            run = output/'screen_reference'
            names = ['base1', 'base2', 'base3', 'base4']
            config = dict(search=dict(calibration_only=True, baselines=names),
                          base_model=dict(model='model'))
            write(output/'config.json', config)
            write(output/'identity.json', {})
            write(output/'throughput/summary.json', dict(scored=10, usage_complete=True))
            write(run/'private/run.json', dict(config=config))
            for i in range(1, 6):
                write(run/'iterations'/f'{i:02d}.json', {})
                write(run/'private/optimization_events'/f'{i}.json', dict(
                    phase='proposal', round=i, event_id=str(i), total_tokens=5,
                    usage_missing=i==5))
            state = dict(telemetry_complete=False, missing_events=['5'])
            rows = [dict(candidate=name, scores_complete=True, cost_telemetry_complete=True) for name in names]
            with patch.dict(os.environ, SLURM_JOB_ID='test'), \
                    patch.object(recovery, 'run_search') as search, \
                    patch.object(recovery, 'metrics_rows', return_value=rows), \
                    patch.object(recovery, 'ledger', return_value=state):
                with self.assertRaisesRegex(ValueError, 'Complete measured usage'):
                    recovery.resume(output)
                self.assertEqual(search.call_args.args, (config, run))
            self.assertFalse((output/'calibration.json').exists())
            self.assertFalse(read(output/'resume_blocked.json')['formal_release_allowed'])
            self.assertTrue(read(run/'private/optimization_events/5.json')['usage_missing'])


if __name__ == '__main__':
    unittest.main()
