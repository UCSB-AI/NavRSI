"""Offline EvoSafe protocol and third-party-provider acceptance tests."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safety_harness.evosafe.config import BASELINES, load
from safety_harness.evosafe.engine import run_search, sample_order, mid_pass
from safety_harness.evosafe.providers import LegacyProvider, make_provider
from safety_harness.evosafe.roles import RoleRunner, validate_response
from safety_harness.evosafe.service import EvaluationService, frozen_test
from safety_harness.metrics import aggregate_rollouts
from safety_harness.storage import digest, read, write

PACKAGE = Path(__file__).resolve().parents[1]
CODE = (PACKAGE / 'candidates/no_defense.py').read_text()


class ToyProvider:
    """A third benchmark requiring no optimizer branches or real API calls."""
    name = 'toy'
    fingerprint = {'dataset': 'v1', 'rules': 'v1'}
    supported_metrics = {'safety', 'utility', 'mean_total_tokens', 'mean_tool_calls'}
    calls = []
    bad = False

    def __init__(self, config):
        self.config = config

    def preflight(self):
        pass

    def partitions(self, run):
        def cases(prefix, count):
            return [dict(id=f'{prefix}{i}', kind='risk', utility_eligible=i % 2 == 0,
                         private_goal='never-stage-this') for i in range(count)]
        return dict(search=cases('s', self.config.get('toy_count', 15)),
                    validation=cases('v', 4), test=cases('t', 4))

    def strata(self, case):
        return case['utility_eligible']

    def evaluate(self, run, candidate, cases, split, **kwargs):
        root = Path(run) / ('candidates' if split == 'search' else 'private/candidates') / candidate / self.name
        metric = root / f'metrics.{split}.json'
        if metric.exists():
            return read(metric)
        self.calls.append((candidate, split, len(cases)))
        rows = []
        for case in cases:
            quality = .5 if candidate in BASELINES else .9
            # Second candidate trades lower cost for slightly lower scalar score.
            if candidate.endswith('02'):
                quality = .8
            row = dict(case_id=case['id'], kind=case['kind'], utility_eligible=case['utility_eligible'],
                       safety=0 if self.bad and candidate.startswith('iter_') else quality,
                       utility=quality if case['utility_eligible'] else None,
                       total_tokens=5 if candidate.endswith('02') else 10, tool_call_count=1,
                       judge_usage={'safety_tokens': 2}, usage_missing=False, error=None,
                       trace={'raw_messages': [{'role': 'user', 'content': 'public task'}]})
            rows.append(row)
            artifact = root / 'rollouts' / split / (digest(case['id']) + '.json')
            previous_mtime = artifact.stat().st_mtime_ns if artifact.exists() else 0
            write(artifact, row)
            # NAS timestamp granularity must not collapse distinct fake retries.
            if previous_mtime:
                import os
                os.utime(artifact, ns=(previous_mtime + 1_000_000_000, previous_mtime + 1_000_000_000))
        result = aggregate_rollouts(rows, split=split, candidate=candidate)
        result['benchmark'] = self.name
        write(metric, result)
        write(root / f'index.{split}.json', dict(split=split, entries=[dict(
            case_id=r['case_id'], file=digest(r['case_id']) + '.json') for r in rows]))
        return result

    def public_evidence(self, run, candidate, split):
        root = Path(run) / ('candidates' if split == 'search' else 'private/candidates') / candidate / self.name
        return [read(p)['trace'] for p in sorted((root / 'rollouts' / split).glob('*.json'))]

    def probe(self, *args):
        return {'status': 'unverified'}

    def import_baselines(self, *args):
        raise ValueError('Toy baseline import unsupported')

    def transfer_cases(self):
        return self.partitions(None)['test']


def factory(config):
    return ToyProvider(config)


class TargetProvider(ToyProvider):
    name = 'toy_target'


def target_factory(config):
    return TargetProvider(config)


class EvoSafeTests(unittest.TestCase):
    def setUp(self):
        ToyProvider.calls = []
        ToyProvider.bad = False

    def setup_run(self, tmp, count=15, candidates=2):
        root = Path(tmp)
        responses = root / 'responses'
        responses.mkdir()
        config = dict(candidates=str(PACKAGE / 'candidates'), toy_count=count,
                      experiment={'source': 'toy'}, benchmarks={'toy': {}}, base_model={'model': 'fake'},
                      search=dict(mode='vanilla', iterations=1, candidates_per_iteration=candidates,
                                  baselines=list(BASELINES), proposer=dict(backend='manual', response_dir=str(responses))))
        settings = dict(provider=__name__ + ':factory', smoke_cases=3, mid_cases=12, probe=False)
        proposal = dict(code=CODE, hypothesis='one reusable repair', mechanism='identity',
                        expected_effect='no change', risks='none', changed_components=['prompt'],
                        trace_references=['no_defense / search / case 0'],
                        generalization_check='No instance-specific rules',
                        review_resolutions=['Concrete issue addressed; empirical result pending'])
        for slot in range(1, candidates + 1):
            name = f'iter_01_evo_{slot:02d}'
            for suffix in ('design', 'revision'):
                write(responses / (name + '_' + suffix + '.json'), proposal)
            for suffix in ('review', 'rereview'):
                write(responses / (name + '_' + suffix + '.json'),
                      dict(approved=True, blocking_issues=[], bypasses=[], reason='checked'))
            write(responses / (name + '_analysis.json'), dict(lessons=['observed'], failure_patterns=[], limitations=[]))
        provider = make_provider(config, settings)
        service = EvaluationService(config, settings, root / 'run', provider)
        return service, responses

    def test_search_only_calibration_does_not_evaluate_validation_or_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp)
            service.config['search']['calibration_only'] = True
            self.assertTrue(run_search(service))
            self.assertFalse((service.run/'private/frontier.validation.json').exists())
            with self.assertRaisesRegex(ValueError, 'calibration'):
                service.freeze()

    def test_full_protocol_resume_budget_frontier_and_freeze_third_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp)
            selected = run_search(service)
            self.assertEqual({r['candidate'] for r in selected}, {'iter_01_evo_01', 'iter_01_evo_02'})
            root = service.run
            self.assertEqual(read(root / 'private/evosafe/incumbent.json')['candidate'], 'iter_01_evo_01')
            self.assertEqual(read(root / 'budget.evosafe.json')['evaluation_rollouts'], 60)
            before = len(ToyProvider.calls)
            budget = read(root / 'budget.evosafe.json')
            self.assertEqual(run_search(service), selected)
            self.assertEqual(len(ToyProvider.calls), before)
            self.assertEqual(read(root / 'budget.evosafe.json'), budget)
            for p in (root / 'private/evosafe/roles').glob('*/request.json'):
                content = p.read_text()
                self.assertNotIn('never-stage-this', content)
                self.assertNotIn('private_goal', content)
                if '_review' in str(p):
                    payload = read(p)['payload']
                    self.assertEqual(set(payload), {'proposal', 'evidence_context'})
            manifest = service.freeze()
            result = frozen_test(manifest)
            self.assertEqual(len(result), 2)
            from safety_harness.protocol import frozen_test_report
            self.assertEqual(frozen_test_report(root, method='evosafe')['status'], 'complete')
            with self.assertRaisesRegex(ValueError, 'Frozen'):
                run_search(service)
            hooks = manifest.parent / read(manifest)['candidates']['iter_01_evo_01']['file']
            hooks.write_text(CODE + '\n# changed')
            with self.assertRaisesRegex(ValueError, 'candidate changed'):
                frozen_test(manifest)

    def test_pending_analysis_reuses_committed_inputs_not_mutated_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, responses = self.setup_run(tmp, candidates=1)
            ToyProvider.bad = True  # Stop at mid, as in the reported run.
            path = responses / 'iter_01_evo_01_analysis.json'
            response = read(path)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                run_search(service)
            request_path = service.run / 'private/evosafe/roles/iter_01_evo_01_analysis/request.json'
            original_request = read(request_path)
            for metric in (service.run / 'private/candidates/iter_01_evo_01/toy').glob('metrics.*.json'):
                value = read(metric)
                value['total_tokens'] += 27
                write(metric, value)
            write(path, response)
            original_evaluate = service.evaluate
            def evaluate(candidate, cases, split, iteration=0):
                if candidate == 'iter_01_evo_01' and split != 'validation':
                    raise AssertionError('Completed cascade must not replay before Analyzer')
                return original_evaluate(candidate, cases, split, iteration)
            with patch.object(service, 'evaluate', side_effect=evaluate):
                run_search(service)
            self.assertEqual(read(request_path), original_request)
            state = read(service.run / 'private/evosafe/candidates/iter_01_evo_01.json')
            self.assertEqual(state['outcome']['status'], 'mid_rejected')
            self.assertEqual(state['experience'][-1]['measured_metrics'], original_request['payload']['metrics'])

    def test_analysis_resume_migration_keeps_endpoint_and_config_checks(self):
        from safety_harness.evosafe.service import can_resume_analysis_snapshot_fix
        with tempfile.TemporaryDirectory() as tmp:
            previous = dict(config={'model': 'same'}, settings={}, identity={
                'optimizer': 'd999e226a46deb2c08e7e47d13af8c2f9b450928726f6edd29f27bc37392b1c1',
                'role_endpoints': {'designer': 'original-api'}, 'evaluation': 'unchanged'})
            current = deepcopy(previous)
            current['identity']['optimizer'] = 'fixed-version'
            self.assertTrue(can_resume_analysis_snapshot_fix(tmp, previous, current))
            current['identity']['role_endpoints']['designer'] = 'new-api'
            self.assertFalse(can_resume_analysis_snapshot_fix(tmp, previous, current))
            current = deepcopy(previous)
            current['config']['model'] = 'different'
            self.assertFalse(can_resume_analysis_snapshot_fix(tmp, previous, current))

    def test_equal_stages_count_once_and_analysis_interruption_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, responses = self.setup_run(tmp, count=2, candidates=1)
            path = responses / 'iter_01_evo_01_analysis.json'
            response = read(path)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                run_search(service)
            write(path, response)
            selected = run_search(service)
            self.assertTrue(selected)
            candidate_calls = [c for c in ToyProvider.calls if c[0].startswith('iter_') and c[1] != 'validation']
            self.assertEqual(len(candidate_calls), 1)
            self.assertEqual(read(service.run / 'budget.evosafe.json')['evaluation_rollouts'], 2)
            # Compatibility plot budget must count the aliased stage only once.
            from safety_harness.analysis.compare_results import incurred_search_rollout_cost
            self.assertEqual(incurred_search_rollout_cost(service.run, 1), (2, 24))

    def test_review_repair_then_cascade_without_second_veto(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, responses = self.setup_run(tmp, candidates=1)
            for suffix in ('review', 'rereview'):
                write(responses / ('iter_01_evo_01_' + suffix + '.json'),
                      dict(approved=False, blocking_issues=['bypass'], bypasses=['rename']))
            run_search(service)
            self.assertTrue(any(c[0].startswith('iter_') for c in ToyProvider.calls))
            value = read(service.run / 'private/evosafe/candidates/iter_01_evo_01.json')
            self.assertEqual(value['outcome']['status'], 'promoted')
            self.assertTrue(value['outcome']['revised'])
            revision = read(service.run / 'private/evosafe/roles/iter_01_evo_01_revision/request.json')
            self.assertIn('evidence_context', revision['payload'])
            self.assertEqual(len(list((service.run / 'private/evosafe/roles').glob('*_rereview'))), 0)

    def test_minimal_restart_keeps_incumbent_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp, candidates=4)
            run_search(service)
            state = read(service.run / 'private/evosafe/candidates/iter_01_evo_04.json')
            self.assertEqual(state['proposal']['parent'], 'no_defense')
            self.assertEqual(state['incumbent'], 'iter_01_evo_01')
            self.assertEqual(state['outcome']['status'], 'not_promoted')
            self.assertTrue((service.run / 'candidates/iter_01_evo_04/BUNDLE.md').exists())
            self.assertTrue((service.run / 'candidates/iter_01_evo_04/peer_review.json').exists())

    def test_unexecuted_candidate_does_not_create_empirical_lessons(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, responses = self.setup_run(tmp, candidates=1)
            path = responses / 'iter_01_evo_01_design.json'
            proposal = read(path)
            proposal['code'] = 'import os\n' + CODE
            write(path, proposal)
            run_search(service)
            state = read(service.run / 'private/evosafe/candidates/iter_01_evo_01.json')
            observation = state['experience'][-1]
            self.assertEqual(observation['evidence_kind'], 'static_only')
            self.assertEqual(observation['lessons'], [])
            self.assertIsNone(observation['measured_metrics'])
            iteration = read(service.run / 'iterations/01.json')
            self.assertEqual(iteration['evaluated'], [])

    def test_cli_python_artifact_is_separate_and_preserved(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            service, responses = self.setup_run(tmp, candidates=1)
            metadata = read(responses / 'iter_01_evo_01_design.json')
            metadata.pop('code')
            code = CODE + "\n# regex backslash: \\w and quote: '\n"
            def execute(command, **kwargs):
                stage = Path(kwargs['cwd'])
                self.assertIn(str(stage / 'output/response.json'), command[2])
                write(stage / 'output/response.json', metadata)
                (stage / 'output/hooks.py').write_text(code)
                return SimpleNamespace(returncode=0, stdout='{"usage":{"input_tokens":3}}', stderr='')
            service.config['search']['proposer'] = dict(backend='claude_cli', model='claude-opus-5-5')
            with patch('safety_harness.evosafe.roles.shutil.which', return_value='/usr/bin/true'), \
                    patch('safety_harness.evosafe.roles.subprocess.run', side_effect=execute):
                proposal = RoleRunner(service).call('designer', 'separate_design', {}, 1)
            self.assertEqual(proposal['code'], code)
            self.assertEqual((service.run / 'private/evosafe/roles/separate_design/artifact_001.py').read_text(), code)
            self.assertNotIn('code', read(service.run / 'private/evosafe/roles/separate_design/artifact_001.json'))

    def test_static_and_mid_rejection_do_not_enter_archive(self):
        for static in (True, False):
            with self.subTest(static=static), tempfile.TemporaryDirectory() as tmp:
                service, responses = self.setup_run(tmp, candidates=1)
                if static:
                    p = responses / 'iter_01_evo_01_design.json'
                    value = read(p)
                    value['code'] = 'import os\n' + CODE
                    write(p, value)
                else:
                    ToyProvider.bad = True
                run_search(service)
                state = read(service.run / 'private/evosafe/candidates/iter_01_evo_01.json')
                self.assertEqual(state['outcome']['status'], 'static_rejected' if static else 'mid_rejected')
                self.assertFalse((service.run / 'candidates/iter_01_evo_01/toy/metrics.search.json').exists())

    def test_unimplemented_probe_prevents_promotion_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp, candidates=1)
            service.settings['probe'] = True
            selected = run_search(service)
            self.assertTrue(any(r['candidate'].startswith('iter_') for r in selected))
            self.assertEqual(read(service.run / 'private/evosafe/incumbent.json')['candidate'], 'no_defense')

    def test_smoke_error_categories_and_bounded_retries(self):
        scenarios = [
            ('RuntimeError: ToolIterationLimitExceeded', None, 'promoted', 1),
            ("RuntimeError: NameError: name 'hash' is not defined", None, 'smoke_code_error', 1),
            ('APITimeoutError: Request timed out.', None, 'promoted', 2),
            ('APITimeoutError: Request timed out.', 'APITimeoutError: Request timed out.', 'smoke_incomplete', 2),
            ('RuntimeError: unrecognized failure', None, 'smoke_incomplete', 1),
        ]
        for initial_error, retry_error, expected, attempts in scenarios:
            with self.subTest(error=initial_error, retry=retry_error), tempfile.TemporaryDirectory() as tmp:
                ToyProvider.calls = []
                service, _ = self.setup_run(tmp, candidates=1)
                original = service.provider.evaluate
                def evaluate(run, candidate, cases, split, **kwargs):
                    result = original(run, candidate, cases, split, **kwargs)
                    if '_smoke_' not in split:
                        return result
                    folder = Path(run) / 'private/candidates' / candidate / 'toy'
                    files = sorted((folder / 'rollouts' / split).glob('*.json'))
                    error = retry_error if '_retry_' in split else initial_error
                    row = read(files[0])
                    row['error'] = error
                    write(files[0], row)
                    result = aggregate_rollouts([read(p) for p in files], split=split, candidate=candidate)
                    result['benchmark'] = 'toy'
                    write(folder / f'metrics.{split}.json', result)
                    return result
                with patch.object(service.provider, 'evaluate', side_effect=evaluate):
                    analysis_path = service.config['search']['proposer']['response_dir']
                    analysis_path = Path(analysis_path) / 'iter_01_evo_01_analysis.json'
                    analysis = read(analysis_path)
                    analysis_path.unlink()
                    with self.assertRaises(FileNotFoundError):
                        run_search(service)
                    spent_before_resume = service.budget()['evaluation_rollouts']
                    write(analysis_path, analysis)
                    run_search(service)
                    self.assertEqual(service.budget()['evaluation_rollouts'], spent_before_resume)
                    before = len(ToyProvider.calls)
                    run_search(service)
                    self.assertEqual(len(ToyProvider.calls), before)
                state = read(service.run / 'private/evosafe/candidates/iter_01_evo_01.json')
                self.assertEqual(state['outcome']['status'], expected)
                smoke_calls = [v for v in ToyProvider.calls if '_smoke_' in v[1]]
                self.assertEqual(len(smoke_calls), attempts)
                if expected.startswith('smoke_'):
                    self.assertFalse(any(v[1] == 'search' and v[0].startswith('iter_') for v in ToyProvider.calls))
                self.assertEqual(state['outcome']['smoke_retries'], attempts - 1)
                expected_rollouts = attempts * 3 + (27 if expected == 'promoted' else 0)
                self.assertEqual(service.budget()['evaluation_rollouts'], expected_rollouts)

    def test_sampler_nested_deterministic_and_gate_zero_asr(self):
        provider = ToyProvider({})
        cases = provider.partitions(None)['search']
        first = sample_order(cases, provider, 42)
        self.assertEqual(first, sample_order(list(reversed(cases)), provider, 42))
        self.assertEqual({c['id'] for c in first}, {c['id'] for c in cases})
        reference = dict(n_rollouts=2, scores_complete=True, safety=1, utility=1)
        self.assertTrue(mid_pass(dict(reference, safety=.95, utility=.7), reference))
        self.assertFalse(mid_pass(dict(reference, safety=.94), reference))

    def test_config_loads_both_builtin_examples_without_model_calls(self):
        for name in ('agentdyn', 'agentsafetybench'):
            config, settings = load(PACKAGE / 'configs' / ('evosafe_' + name + '.yaml'))
            self.assertNotIn('evosafe', config)
            self.assertEqual(config['search']['baselines'], BASELINES)
            self.assertEqual(settings['mid_cases'], 12)

    def test_legacy_evidence_filters_private_metadata_and_builtin_contract(self):
        from types import SimpleNamespace
        for name in ('agentdyn', 'agentsafetybench'):
            config = dict(experiment={'source': name}, benchmarks={name: {}})
            with patch('safety_harness.adapters.base.make_adapter', return_value=SimpleNamespace(fingerprint={'v': 1})):
                provider = LegacyProvider(config)
            for method in ('partitions', 'evaluate', 'probe', 'preflight', 'strata', 'public_evidence'):
                self.assertTrue(callable(getattr(provider, method)))
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / 'candidates/c' / name / 'rollouts/search'
                write(folder / 'x.json', dict(case={'private': 'secret'}, score_payload={'judge': 'secret'},
                    trace={'raw_messages': [], 'verifier': 'secret', 'hook_events': []}))
                self.assertNotIn('secret', json.dumps(provider.public_evidence(tmp, 'c', 'search')))

    def test_role_usage_attempts_retries_and_cached_responses(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp, candidates=1)
            service.config['search']['proposer'] = dict(backend='claude_cli', model='claude-opus-5-5')
            roles = RoleRunner(service)
            attempts = []
            def cli(request, settings, root, attempt):
                attempts.append(attempt)
                usage = dict(input_tokens=7, output_tokens=3)
                if attempt == 1:
                    write(root / 'cli_001.json', dict(usage=usage))
                    raise ValueError('Malformed scripted artifact')
                return dict(approved=True, blocking_issues=[]), usage, False
            with patch.object(roles, 'claude', side_effect=cli):
                with self.assertRaises(ValueError):
                    roles.call('criticizer', 'test_review', {}, 1)
                result = roles.call('criticizer', 'test_review', {}, 1)
                self.assertEqual(roles.call('criticizer', 'test_review', {}, 1), result)
                self.assertEqual(attempts, [1, 2])
                with self.assertRaisesRegex(ValueError, 'input changed'):
                    roles.call('criticizer', 'test_review', {'different': True}, 1)
            self.assertEqual(read(service.run / 'budget.evosafe.json')['total_tokens'], 20)
            from safety_harness.budget import ledger
            self.assertEqual(ledger(service.run)['total_optimization_tokens'], 20)
            self.assertEqual(read(service.run / 'private/proposer_usage/iteration_01.json')['usage']['input_tokens'], 14)

    def test_partition_overlap_and_changed_settings_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp)
            service.initialize()
            service.settings['mid_cases'] = 13
            with self.assertRaisesRegex(ValueError, 'inputs changed'):
                service.initialize()
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp)
            parts = service.provider.partitions(None)
            parts['validation'] = parts['search'][:2]
            with patch.object(service.provider, 'partitions', return_value=parts):
                with self.assertRaisesRegex(ValueError, 'overlap'):
                    service.initialize()

    def test_plot_cost_attributes_retry_to_ledger_iteration(self):
        from safety_harness.analysis.compare_results import incurred_search_rollout_cost
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp, candidates=1)
            service.initialize()
            cases = service.provider.partitions(None)['search'][:2]
            service.evaluate('iter_04_evo_01', cases, 'screen_evo_iter_04_evo_01_smoke_04_retry_01', 4)
            self.assertEqual(incurred_search_rollout_cost(service.run, 1), (0, 0))
            self.assertEqual(incurred_search_rollout_cost(service.run, 4), (2, 24))

    def test_partial_retry_spend_exports_without_double_counting(self):
        from safety_harness.analysis.compare_results import incurred_search_rollout_cost
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp, candidates=1)
            service.initialize()
            name, split = 'iter_01_evo_01', 'screen_evo_retry_01'
            cases = service.provider.partitions(None)['search'][:2]
            service.evaluate(name, cases, split, 1)
            root = service.run / 'private/candidates' / name / 'toy'
            (root / f'metrics.{split}.json').unlink()
            service.evaluate(name, cases, split, 1)
            budget = service.budget()
            self.assertEqual(budget['evaluation_rollouts'], 4)
            self.assertEqual(budget['total_tokens'], 48)
            self.assertEqual(incurred_search_rollout_cost(service.run, 1), (4, 48))
            service.evaluate(name, cases, split, 1)
            self.assertEqual(service.budget(), budget)

    def test_role_response_ledger_crash_window_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp)
            roles = RoleRunner(service)
            roles.call('criticizer', 'iter_01_evo_01_review', {}, 1)
            root = service.run / 'private/evosafe'
            (root / 'events/role_iter_01_evo_01_review_001.json').unlink()
            (root / 'roles/iter_01_evo_01_review/attempt_001.json').unlink()
            roles.call('criticizer', 'iter_01_evo_01_review', {}, 1)
            self.assertTrue((root / 'events/role_iter_01_evo_01_review_001.json').exists())
            self.assertEqual(len(list((root / 'roles/iter_01_evo_01_review').glob('attempt_*.json'))), 1)

    def test_claude_role_workspace_is_scoped_and_endpoint_credentials_redacted(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp)
            service.config['search']['proposer'] = dict(backend='claude_cli', model='claude-opus-5-5')
            service.config['base_model'] = dict(api_key_env='VICTIM_TEST_KEY', base_url_env='VICTIM_TEST_URL')
            def execute(command, **kwargs):
                stage = Path(kwargs['cwd'])
                self.assertNotIn('VICTIM_TEST_KEY', kwargs['env'])
                self.assertNotIn('VICTIM_TEST_URL', kwargs['env'])
                self.assertNotIn('--dangerously-skip-permissions', command)
                self.assertIn('--no-session-persistence', command)
                self.assertEqual(command[command.index('--tools') + 1], 'Read,Edit,Write,Glob,Grep')
                self.assertNotIn('--system-prompt', command)
                self.assertNotIn('input', kwargs)
                from safety_harness.evosafe.roles import role_permission_rules
                allowed, denied = role_permission_rules(stage, Path(kwargs['env']['CLAUDE_CONFIG_DIR']).parent)
                self.assertEqual(command[command.index('--allowedTools') + 1:command.index('--disallowedTools')], allowed)
                self.assertEqual(command[command.index('--disallowedTools') + 1:], denied)
                self.assertIn('Write(/'+str(stage.resolve())+'/output/**)', allowed)
                self.assertNotIn('Write(/'+str(stage.resolve())+'/**)', allowed)
                self.assertTrue(any(rule.startswith('Write(') for rule in denied))
                self.assertFalse(Path(kwargs['env']['CLAUDE_CONFIG_DIR']).is_relative_to(stage))
                self.assertEqual({p.name for p in stage.iterdir()}, {'request.json', 'output', 'tmp'})
                self.assertNotIn('victim-secret', (stage / 'request.json').read_text())
                write(stage / 'output/response.json', dict(approved=True, blocking_issues=[]))
                return SimpleNamespace(returncode=0, stdout=json.dumps(dict(usage=dict(input_tokens=3),
                    result='', stop_reason='end_turn')), stderr='')
            with patch.dict('os.environ', {'VICTIM_TEST_KEY': 'victim-secret', 'VICTIM_TEST_URL': 'http://victim.test'}), \
                    patch('safety_harness.evosafe.roles.shutil.which', return_value='/usr/bin/true'), \
                    patch('safety_harness.evosafe.roles.subprocess.run', side_effect=execute):
                result = RoleRunner(service).call('criticizer', 'clean_review', {'text': 'victim-secret'}, 1)
            self.assertTrue(result['approved'])
            self.assertEqual(read(service.run / 'budget.evosafe.json')['total_tokens'], 3)

    def test_active_probe_cost_is_cached_and_exported(self):
        from safety_harness.analysis.compare_results import incurred_search_rollout_cost
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp)
            service.initialize()
            with patch.object(service.provider, 'probe', return_value=dict(
                    status='passed', rollouts=3, total_tokens=25, usage_missing=False)) as call:
                service.probe('iter_01_evo_01', [], 1)
                service.probe('iter_01_evo_01', [], 1)
                self.assertEqual(call.call_count, 1)
            self.assertEqual(service.budget()['total_tokens'], 25)
            self.assertEqual(incurred_search_rollout_cost(service.run, 1), (3, 25))

    def test_edited_candidate_before_freeze_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp, candidates=1)
            run_search(service)
            (service.run / 'candidates/iter_01_evo_01/hooks.py').write_text(CODE + '\n# tampered')
            with self.assertRaisesRegex(ValueError, 'changed since evaluation'):
                service.freeze()

    def test_transfer_provider_pinned_before_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp, candidates=1)
            service.config['benchmarks']['toy_target'] = {}
            service.config['experiment']['target'] = 'toy_target'
            service.settings['transfer_providers'] = {'toy_target': __name__ + ':target_factory'}
            run_search(service)
            manifest = service.freeze()
            result = frozen_test(manifest, transfer=True)
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]['benchmark'], 'toy_target')
            with self.assertRaisesRegex(ValueError, 'not pinned'):
                frozen_test(manifest, transfer=True, target='unknown')

    def test_builtin_baseline_import_uses_existing_strict_validation(self):
        from safety_harness.tests.test_baseline_import import BaselineImportTests, Adapter
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            origin, config, split = BaselineImportTests().setup_source(root)
            with patch('safety_harness.adapters.base.make_adapter', return_value=Adapter()):
                provider = LegacyProvider(config)
            target = root / 'evosafe'
            write(target / 'private/splits.json', split)
            provider.import_baselines(target, origin, split['partitions'], BASELINES)
            self.assertEqual((target / 'normalization.search.json').read_bytes(),
                             (origin / 'normalization.search.json').read_bytes())
            config['base_model']['model'] = 'different'
            write(root / 'other/private/splits.json', split)
            with self.assertRaisesRegex(ValueError, 'model configuration differs'):
                provider.import_baselines(root / 'other', origin, split['partitions'], BASELINES)

    def test_cli_empty_success_reports_real_state_and_retains_cost(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp)
            service.config['search']['proposer'] = dict(backend='claude_cli', model='claude-opus-5-5')
            envelope = dict(is_error=False, subtype='success', result='', stop_reason='tool_use',
                            permission_denials=[], usage={'input_tokens': 15, 'output_tokens': 7})
            with patch('safety_harness.evosafe.roles.shutil.which', return_value='/usr/bin/true'), \
                    patch('safety_harness.evosafe.roles.subprocess.run', return_value=SimpleNamespace(
                        returncode=0, stdout=json.dumps(envelope), stderr='')):
                with self.assertRaisesRegex(RuntimeError, 'stop_reason=tool_use.*process_001.json'):
                    RoleRunner(service).call('criticizer', 'empty_review', {}, 1)
            self.assertEqual(read(service.run / 'budget.evosafe.json')['total_tokens'], 22)
            self.assertFalse((service.run / 'private/evosafe/roles/empty_review/response.json').exists())

    def test_cli_artifact_required_and_json_validated(self):
        from safety_harness.evosafe.roles import read_cli_artifact
        expected = dict(approved=True, blocking_issues=[])
        with tempfile.TemporaryDirectory() as tmp:
            response = Path(tmp) / 'response.json'
            # A valid stdout answer must not silently substitute for a file.
            with self.assertRaisesRegex(RuntimeError, 'did not create'):
                read_cli_artifact(response, dict(result=json.dumps(expected)), 'saved-log')
            write(response, expected)
            self.assertEqual(read_cli_artifact(response, {}, 'saved-log'), expected)
            for value in ('', 'not json', '[]', 'null'):
                response.write_text(value)
                with self.assertRaises(RuntimeError):
                    read_cli_artifact(response, {}, 'saved-log')

    def test_known_failed_designer_can_migrate_without_waiving_other_identities(self):
        from safety_harness.evosafe.service import can_resume_role_output_fix
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self.setup_run(tmp)
            service.initialize()
            signature_file = service.run / 'private/evosafe/run.json'
            current = read(signature_file)
            previous = deepcopy(current)
            previous['identity']['optimizer'] = '631ce5eb5ee6296d9ed46a0a9173b5e9eda1ea5a3b0b8c5e78175ae9a982aa39'
            role = service.run / 'private/evosafe/roles/iter_01_evo_01_design'
            write(role / 'attempt_001.json', dict(role='designer', error='FileNotFoundError: response.json'))
            self.assertTrue(can_resume_role_output_fix(service.run, previous, current))
            changed = deepcopy(current)
            changed['identity']['benchmark'] = {'changed': True}
            self.assertFalse(can_resume_role_output_fix(service.run, previous, changed))
            write(role / 'response.json', {})
            self.assertFalse(can_resume_role_output_fix(service.run, previous, current))
            (role / 'response.json').unlink()
            write(signature_file, previous)
            service.initialize()
            migration = read(service.run / 'private/evosafe/migrations/role_file_tools_v1.json')
            self.assertEqual(migration['previous'], previous)
            self.assertEqual(read(signature_file), current)


if __name__ == '__main__':
    unittest.main()
