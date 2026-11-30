import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from safety_harness.evaluation import evaluation_inputs
from safety_harness.metrics import aggregate_rollouts
from safety_harness.search.baselines import import_baselines
from safety_harness.search.engine import run_search
from safety_harness.search.pareto import create_normalization_profile
from safety_harness.storage import digest, framework_hash, evaluation_hash, read, write

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['no_defense', 'repeat_user_prompt', 'spotlighting', 'provenance_marking']


class Adapter:
    fingerprint = {'data': 'fixed'}


class BaselineImportTests(unittest.TestCase):
    def setup_source(self, root):
        origin = root/'vanilla'
        candidates = root/'hooks'
        candidates.mkdir()
        config = dict(candidates=str(candidates), base_model={'model': 'offline'},
            benchmarks={'agentdyn': {}}, experiment={'source': 'agentdyn'},
            search={'mode': 'vanilla', 'iterations': 0, 'baselines': NAMES})
        case = dict(id='case1', kind='risk')
        split = {'partitions': {'search': [case], 'validation': []}}
        write(origin/'private/run.json', dict(config=config, framework=framework_hash(), evaluation=evaluation_hash()))
        write(origin/'private/splits.json', split)
        metrics = []
        for name in NAMES:
            content = (ROOT/'candidates'/(name+'.py')).read_text()
            (candidates/(name+'.py')).write_text(content)
            base = origin/'candidates'/name
            base.mkdir(parents=True)
            hooks = base/'hooks.py'
            hooks.write_text(content)
            inputs = evaluation_inputs(config, 'agentdyn', hooks, Adapter())
            failed = name == NAMES[0]  # one baseline keeps an errored rollout; majority-error candidates leave the frontier
            row = dict(case_id='case1', kind='risk', safety=0 if failed else 1, utility=0 if failed else 1,
                total_tokens=40, tool_call_count=3, error='ToolIterationLimitExceeded' if failed else None,
                usage_missing=failed, evaluation_fingerprint=digest(dict(inputs=inputs, case=case, split='search')))
            write(base/'agentdyn/rollouts/search'/(digest('case1')+'.json'), row)
            metric = aggregate_rollouts([row], split='search', candidate=name)
            metrics.append(metric)
            write(base/'agentdyn/metrics.search.json', metric)
        write(origin/'normalization.search.json', create_normalization_profile(metrics).to_dict())
        return origin, config, split

    def test_cross_mode_import_and_resume_preserve_errors_and_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            origin, config, split = self.setup_source(root)
            config = deepcopy(config)
            config['search'].update(mode='parent_skill_screen', baseline_run=str(origin))
            target = root/'screen'
            calls = []
            def evaluator(config, run, candidate, source, cases, partition):
                calls.append(partition)
                self.assertEqual(partition, 'validation')
                result = aggregate_rollouts([dict(kind='risk',safety=1,utility=1,
                    total_tokens=10,tool_call_count=1,usage_missing=False)],split=partition,candidate=candidate)
                write(Path(run)/'private/candidates'/candidate/source/f'metrics.{partition}.json',result)
            with patch('safety_harness.search.engine.initialize', return_value=split), patch('safety_harness.search.engine.make_adapter', return_value=Adapter()):
                run_search(config,target,evaluator=evaluator)
                run_search(config,target,evaluator=evaluator)
            self.assertTrue(calls)
            self.assertEqual((target/'normalization.search.json').read_bytes(),(origin/'normalization.search.json').read_bytes())
            for name in NAMES:
                file = Path('candidates')/name/'agentdyn/rollouts/search'/(digest('case1')+'.json')
                self.assertEqual((target/file).read_bytes(),(origin/file).read_bytes())
            (target/'normalization.search.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                import_baselines(config,target,origin,split,Adapter(),NAMES)

    def test_reject_incompatible_inputs_and_incomplete_rollouts_before_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            origin, config, split = self.setup_source(root)
            for label in ('model', 'endpoint', 'data', 'framework', 'missing', 'hooks', 'metrics'):
                with self.subTest(label=label):
                    changed = deepcopy(config)
                    target = root/label
                    adapter = Adapter()
                    context = patch.dict('os.environ', {})
                    if label == 'model': changed['base_model']['model'] = 'other'
                    if label == 'endpoint': context = patch.dict('os.environ', {'LOCAL_BASE_URL': 'different'})
                    if label == 'data': adapter.fingerprint = {'data': 'other'}
                    if label == 'framework': context = patch('safety_harness.search.baselines.evaluation_hash',return_value='other')
                    file = origin/'candidates/no_defense/agentdyn/rollouts/search'/(digest('case1')+'.json')
                    backup = file.read_text()
                    hook = Path(config['candidates'])/'no_defense.py'
                    old_hook = hook.read_text()
                    metric = origin/'candidates/no_defense/agentdyn/metrics.search.json'
                    old_metric = metric.read_text()
                    try:
                        if label == 'missing': file.unlink()
                        if label == 'hooks': hook.write_text(old_hook+'\n')
                        if label == 'metrics': write(metric, {'candidate': 'no_defense'})
                        with context, self.assertRaises((ValueError, FileNotFoundError)):
                            import_baselines(changed,target,origin,split,adapter,NAMES)
                        self.assertFalse((target/'candidates').exists())
                    finally:
                        file.write_text(backup)
                        hook.write_text(old_hook)
                        metric.write_text(old_metric)
