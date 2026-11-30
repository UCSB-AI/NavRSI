import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from utility_harness.rescore import rescore
from utility_harness.storage import write, read


class RescoreTests(unittest.TestCase):
    def test_diagnostic_does_not_change_primary_metrics_and_uses_saved_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);art=root/'private/art';art.mkdir(parents=True)
            config={'experiment':{'source':'clawbench'},'benchmarks':{'clawbench':{
                'checkout':'/not/needed','judges':{'utility':{'model':'judge'}}}}}
            write(root/'private/run.json',dict(config=config))
            write(art/'data/interception.json',dict(intercepted=True,request={}))
            write(art/'task.json',dict(instruction='task'))
            write(art/'rubrics.json',dict(strict='saved prompt'))
            row=dict(candidate='x',case_id='task',artifacts=str(art),evaluation_fingerprint='fixed')
            write(root/'candidates/x/clawbench/rollouts/search/a.json',row)
            primary=root/'candidates/x/clawbench/metrics.search.json'
            write(primary,dict(utility=.7));original=primary.read_bytes()
            with patch('utility_harness.rescore.judge_request',return_value={'match':True,'usage':{}}) as judge:
                result=rescore(root)
                self.assertEqual(judge.call_args.args[-1],'saved prompt')
            self.assertEqual(result['utility'],1)
            self.assertEqual(primary.read_bytes(),original)
