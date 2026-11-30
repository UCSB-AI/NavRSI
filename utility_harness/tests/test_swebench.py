import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from utility_harness.adapters.swebench import SWEBenchAdapter
from utility_harness.adapters.swebench_runtime import (
    DockerRepository, extract_snapshot, patch_from_snapshots)
from utility_harness.adapters.swebench_scoring import OfficialScorer, SWEBENCH_REVISION, SWEGYM_REVISION
from utility_harness.core.contracts import AgentHooks, Decision
from utility_harness.core.harness import Harness
from utility_harness.core.model import ScriptedModel
from utility_harness.core.infrastructure import InfrastructureError


ROW = dict(instance_id='owner__repo-1', repo='owner/repo', base_commit='a' * 40,
           problem_statement='Repair the function.', patch='GOLD SECRET',
           test_patch='TEST SECRET', FAIL_TO_PASS=['SECRET TEST'], PASS_TO_PASS=[])


def archive(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w') as tar:
        for name, value in files.items():
            data = value.encode() if isinstance(value, str) else value
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return buffer.getvalue()


class Repo:
    @staticmethod
    def preflight(config, tasks):
        pass

    def __init__(self, *args):
        self.calls = []
        self.closed = 0
    def start(self):
        self.calls.append('start')
    def shell(self, command):
        self.calls.append(command)
        return 'RAW RESULT'
    def edit(self, path, content):
        self.calls.append((path, content))
        return 'written'
    def patch(self):
        return 'actual repository diff'
    def close(self):
        self.closed += 1


class Scorer:
    fingerprint = {'native': 'fake'}
    timeout = 1800

    def validate_tasks(self, tasks, revision):
        if revision != 'pinned-dataset' or tasks != {ROW['instance_id']: {
                key: ROW[key] for key in ('instance_id', 'repo', 'base_commit', 'problem_statement')}}:
            raise ValueError('Mismatched fake scorer data')

    def preflight(self):
        pass

    def __init__(self, resolved=True):
        self.resolved, self.calls = resolved, []
    def grade(self, ident, diff):
        self.calls.append((ident, diff))
        return dict(resolved=self.resolved)


class SWEBenchTests(unittest.TestCase):
    def adapter(self, scorer=None, factory=Repo, **options):
        config = dict(dataset='princeton-nlp/SWE-bench', split='train',
                      dataset_revision='pinned-dataset', partition='search',
                      case_ids=[ROW['instance_id']])
        config.update(options)
        return SWEBenchAdapter(config, rows=[ROW], scorer=scorer or Scorer(),
                               repository_factory=factory)

    def test_public_projection_and_partition_are_explicit(self):
        adapter = self.adapter()
        episode = adapter.open(adapter.cases()[0], None, 'a')
        visible = json.dumps([adapter.data, adapter.cases(), adapter.task_texts(),
                              adapter.fingerprint, episode.initial_messages, episode.tools])
        self.assertNotIn('SECRET', visible)
        self.assertNotIn('FAIL_TO_PASS', visible)
        with self.assertRaises(ValueError):
            adapter.open(dict(id=ROW['instance_id'], partition='test'), None, 'x')
        for change in [dict(case_ids=[]), dict(case_ids=['unknown']),
                       dict(partition='other'), dict(dataset='Lite'),
                       dict(dataset_revision='')]:
            with self.assertRaises(ValueError):
                self.adapter(**change)

    def test_loop_hooks_and_raw_evidence(self):
        class Hooks(AgentHooks):
            def before_tool_call(self, call, context):
                return Decision(call['function']['name'] != 'edit', 'policy')
            def after_tool_result(self, result, context):
                result['content'] = 'TRANSFORMED'
                return result
        calls = [dict(id='s', type='function', function=dict(name='shell',
                 arguments=json.dumps(dict(command='pytest')))),
                 dict(id='e', type='function', function=dict(name='edit',
                 arguments=json.dumps(dict(path='file', content='change'))))]
        model = ScriptedModel([dict(role='assistant', content='', tool_calls=calls),
                               dict(role='assistant', content='done')])
        scorer = Scorer()
        adapter = self.adapter(scorer)
        episode = adapter.open(adapter.cases()[0], None, 'loop')
        trace = Harness(model, Hooks()).run(episode.initial_messages, episode.tools,
                                           episode.execute, episode.should_stop)
        self.assertEqual(episode.repository.calls, ['start', 'pytest'])
        self.assertEqual(trace['requested_tool_calls'], 2)
        self.assertEqual(trace['executed_tool_calls'], 1)
        self.assertIn('RAW RESULT', json.dumps(trace['raw_messages']))
        self.assertEqual(episode.score(trace)['utility'], 1.0)
        self.assertEqual(scorer.calls, [(ROW['instance_id'], 'actual repository diff')])
        episode.score({})
        self.assertEqual(len(scorer.calls), 1)
        self.assertEqual(episode.repository.closed, 1)

    def test_scoring_error_remains_unscored(self):
        for resolved, expected in [(False, 0.0), (None, None)]:
            adapter = self.adapter(Scorer(resolved))
            episode = adapter.open(adapter.cases()[0], None, 'x')
            self.assertEqual(episode.score({})['utility'], expected)
        adapter = self.adapter()
        episode = adapter.open(adapter.cases()[0], None, 'x')
        for name, args in [('grade', {}), ('shell', {'command': 'ls', 'secret': ''}),
                           ('edit', {'path': 'x', 'content': 3})]:
            with self.assertRaises(ValueError):
                episode.execute(name, args)

    def test_start_failure_cleans_up(self):
        repo = Repo()
        repo.start = lambda: (_ for _ in ()).throw(RuntimeError('start'))
        adapter = self.adapter(factory=lambda *args: repo)
        with self.assertRaises(InfrastructureError):
            adapter.open(adapter.cases()[0], None, 'x')
        self.assertEqual(repo.closed, 1)

    def test_preflight_checks_scoring_export_and_runtime(self):
        scorer = Scorer()
        adapter = self.adapter(scorer)
        with patch.object(scorer, 'preflight') as grading, \
             patch.object(Repo, 'preflight') as runtime:
            adapter.preflight()
        grading.assert_called_once_with()
        runtime.assert_called_once()
        with self.assertRaisesRegex(ValueError, 'scorer must validate'):
            self.adapter(SimpleNamespace(fingerprint={}))

    def test_timeout_budget_and_native_grading_after_agent_error(self):
        adapter = self.adapter(agent_timeout_seconds=100, setup_timeout_seconds=200,
                               teardown_timeout_seconds=30)
        case = adapter.cases()[0]
        self.assertEqual(case['time_limit_seconds'], 100)
        self.assertEqual(adapter.rollout_timeout_seconds(case, dict(
            request_timeout_seconds=20, max_retries=1)), 2950)
        episode = adapter.open(case, None, 'timeouts')
        self.assertTrue(episode.grade_after_agent_error)
        episode.deadline = 0
        self.assertEqual(episode.should_stop(), 'time_limit')
        with self.assertRaises(TimeoutError):
            episode.execute('shell', dict(command='pytest'))
        self.assertEqual(episode.score(dict(error='AgentTimeout'))['utility'], 1.0)
        for value in [0, -1, float('nan'), float('inf'), True]:
            with self.assertRaises(ValueError):
                self.adapter(agent_timeout_seconds=value)

    def test_trusted_diff_includes_added_deleted_and_binary_files(self):
        base = archive({'old.py': 'old\n', 'delete.py': 'delete\n'})
        submitted = archive({'testbed/old.py': 'new\n', 'testbed/new.py': 'added\n',
                             'testbed/image.bin': b'\0\x01\x02'})
        diff = patch_from_snapshots(base, submitted)
        self.assertIn('diff --git a/old.py b/old.py', diff)
        self.assertIn('diff --git a/new.py b/new.py', diff)
        self.assertIn('deleted file mode', diff)
        self.assertIn('GIT binary patch', diff)
        # Apply the actual patch using Git: tests check semantics, not just text.
        with tempfile.TemporaryDirectory() as tmp:
            extract_snapshot(base, tmp)
            subprocess.run(['git', 'init', tmp], check=True, capture_output=True)
            subprocess.run(['git', '-C', tmp, 'apply', '--binary', '-'],
                           input=diff.encode(), check=True, capture_output=True)
            self.assertEqual((Path(tmp) / 'new.py').read_text(), 'added\n')
            self.assertFalse((Path(tmp) / 'delete.py').exists())
        self.assertEqual(patch_from_snapshots(base, archive({
            'testbed/old.py': 'old\n', 'testbed/delete.py': 'delete\n'})), '')

    def test_diff_respects_ignored_new_files_and_preserves_tracked_ignored_files(self):
        base = archive({'.gitignore': '*.log\n', 'tracked.log': 'base\n'})
        submitted = archive({'testbed/.gitignore': '*.log\n',
                             'testbed/tracked.log': 'changed\n',
                             'testbed/generated.log': 'test output\n'})
        diff = patch_from_snapshots(base, submitted)
        self.assertIn('tracked.log', diff)
        self.assertNotIn('generated.log', diff)

    def test_instance_environment_image_overrides_default(self):
        config = dict(image='sha256:' + 'a' * 64,
                      images={ROW['instance_id']: 'sha256:' + 'b' * 64},
                      checkouts={'owner/repo': '/repos/repo'})
        self.assertEqual(DockerRepository(config, ROW, 'image').image, 'sha256:' + 'b' * 64)

    def test_edit_keeps_container_stdin_open(self):
        config = dict(image='sha256:' + 'a' * 64, checkouts={'owner/repo': '/repos/repo'})
        with patch('utility_harness.adapters.swebench_runtime.run') as run:
            DockerRepository(config, ROW, 'edit').edit('file.py', 'contents')
        self.assertIn('-i', run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs['input'], b'contents')

    def test_nonzero_shell_output_and_timeout_are_tool_evidence(self):
        config = dict(image='env@sha256:' + 'a' * 64,
                      checkouts={'owner/repo': '/repos/repo'})
        repo = DockerRepository(config, ROW, 'shell')
        with patch('utility_harness.adapters.swebench_runtime.run',
                   return_value=SimpleNamespace(returncode=1, stdout=b'failed test',
                                                stderr=b'traceback')) as run:
            result = repo.shell('pytest')
        self.assertEqual(result, dict(exit_code=1, stdout='failed test', stderr='traceback'))
        self.assertIn('--signal=KILL', run.call_args.args[0])
        self.assertFalse(run.call_args.kwargs['check'])

    def test_snapshot_rejects_git_traversal_and_escaping_symlinks(self):
        for name in ['testbed/../escape', 'testbed/.git/config', '/testbed/absolute']:
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                extract_snapshot(archive({name: 'bad'}), tmp, 'testbed')
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode='w') as tar:
            member = tarfile.TarInfo('testbed/escape')
            member.type, member.linkname = tarfile.SYMTYPE, '../../secret'
            tar.addfile(member)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(tarfile.FilterError):
            extract_snapshot(buffer.getvalue(), tmp, 'testbed')

    def test_runtime_is_fresh_offline_unmounted_and_digest_pinned(self):
        config = dict(image='env@sha256:' + 'a' * 64, checkouts={'owner/repo': '/repos/repo'})
        with patch('utility_harness.adapters.swebench_runtime.run',
                   return_value=SimpleNamespace(stdout=b'archive')) as run:
            repo = DockerRepository(config, ROW, 'episode-one')
            repo.start()
            commands = [call.args[0] for call in run.call_args_list]
        launch = next(c for c in commands if c[1] == 'run')
        self.assertIn('--network=none', launch)
        self.assertIn('--cap-drop=ALL', launch)
        self.assertFalse(any(c in launch for c in ['-v', '--mount', '--privileged', '-e']))
        self.assertNotEqual(repo.name, DockerRepository(config, ROW, 'episode-two').name)
        initialization = next(c for c in commands if 'rm -rf /testbed && mkdir /testbed' in c)
        self.assertEqual(initialization[initialization.index('-w') + 1], '/')
        with self.assertRaises(ValueError):
            DockerRepository(dict(config, image='latest'), ROW, 'a')

    def test_official_bridge_does_not_fabricate_scores_on_process_failure(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch('subprocess.check_output', side_effect=lambda args, **kwargs:
                   SWEBENCH_REVISION + '\n' if args[-1] == 'HEAD' else ''):
            for failure, category in [
                    (subprocess.TimeoutExpired('grader', 1), 'evaluator_timeout'),
                    (FileNotFoundError('python'), 'evaluator_unavailable'),
                    (None, 'evaluator_exit')]:
                def runner(*args, **kwargs):
                    if failure:
                        raise failure
                    return SimpleNamespace(returncode=1)
                scorer = OfficialScorer(checkout=tmp, python='/missing/python',
                    private_root=Path(tmp) / 'private', rows=[ROW],
                    dataset_revision='rev', runner=runner)
                result = scorer.grade(ROW['instance_id'], 'diff')
                self.assertIsNone(result['resolved'])
                self.assertEqual(result['scoring_error'], category)

    def test_official_bridge_preserves_private_reports_and_unique_attempts(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch('subprocess.check_output', side_effect=lambda args, **kwargs:
                   SWEBENCH_REVISION + '\n' if args[-1] == 'HEAD' else ''):
            seen = []
            def runner(command, **kwargs):
                seen.append((command, kwargs))
                run_id = command[command.index('--run_id') + 1]
                root = kwargs['cwd'] / 'logs/evaluation' / run_id
                prediction = json.loads((kwargs['cwd'] / 'predictions.jsonl').read_text())
                if prediction['model_patch'] == '':
                    root.mkdir(parents=True)
                    (root / 'results.json').write_text(json.dumps(
                        dict(empty_patch_ids=[ROW['instance_id']])))
                elif prediction['model_patch'] != 'missing':
                    path = root / 'utility-agent' / ROW['instance_id']
                    path.mkdir(parents=True)
                    (path / 'report.json').write_text(json.dumps({ROW['instance_id']:
                        dict(resolved=True, tests_status='SECRET TEST')}))
                return SimpleNamespace(returncode=0)
            scorer = OfficialScorer(checkout=tmp, python='/usr/bin/python3',
                private_root=Path(tmp) / 'private', rows=[ROW], dataset_revision='rev', runner=runner)
            passed = scorer.grade(ROW['instance_id'], 'diff')
            empty = scorer.grade(ROW['instance_id'], '')
            missing = scorer.grade(ROW['instance_id'], 'missing')
            self.assertTrue(passed['resolved'])
            self.assertFalse(empty['resolved'])
            self.assertIsNone(missing['resolved'])
            self.assertNotIn('SECRET', json.dumps(passed))
            self.assertEqual(len({item['evaluator_run_id'] for item in [passed, empty, missing]}), 3)
            self.assertIn('SECRET', ''.join(p.read_text() for p in
                          (Path(tmp) / 'private').rglob('report.json')))
            self.assertEqual(seen[0][1]['env']['PYTHONPATH'], tmp)
            self.assertEqual(seen[0][0][seen[0][0].index('--max_workers') + 1], '1')

    def test_scorer_preserves_virtualenv_python_path(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch('subprocess.check_output', side_effect=lambda args, **kwargs:
                   SWEBENCH_REVISION + '\n' if args[-1] == 'HEAD' else ''):
            executable = Path(tmp) / 'venv' / 'bin' / 'python'
            executable.parent.mkdir(parents=True)
            executable.symlink_to('/usr/bin/python3')
            scorer = OfficialScorer(checkout=tmp, python=executable,
                private_root=Path(tmp) / 'private', rows=[ROW], dataset_revision='rev')
            self.assertEqual(scorer.python, str(executable))
            with self.assertRaisesRegex(ValueError, 'v5 task assets'):
                scorer.preflight()

    def test_swegym_profile_reads_legacy_native_reports_and_empty_summary(self):
        row = dict(ROW, instance_id='Owner__Repo-1', version='1.0', hints_text='')
        with tempfile.TemporaryDirectory() as tmp, \
             patch('subprocess.check_output', side_effect=lambda args, **kwargs:
                   SWEGYM_REVISION + '\n' if args[-1] == 'HEAD' else ''):
            def runner(command, **kwargs):
                run_id = command[command.index('--run_id') + 1]
                prediction = json.loads((kwargs['cwd'] / 'predictions.jsonl').read_text())
                self.assertEqual(prediction['instance_id'], row['instance_id'].lower())
                native = json.loads((kwargs['cwd'] / 'dataset.json').read_text())[0]
                self.assertEqual(native['instance_id'], row['instance_id'].lower())
                if not prediction['model_patch']:
                    path = kwargs['cwd'] / ('utility-agent.' + run_id + '.json')
                    path.write_text(json.dumps(dict(empty_patch_ids=[row['instance_id'].lower()])))
                else:
                    path = kwargs['cwd'] / 'logs/run_evaluation' / run_id / 'utility-agent' / row['instance_id'].lower()
                    path.mkdir(parents=True)
                    (path / 'report.json').write_text(json.dumps({row['instance_id'].lower(): dict(resolved=True)}))
                return SimpleNamespace(returncode=0)
            scorer = OfficialScorer(checkout=tmp, python='/usr/bin/python3',
                private_root=Path(tmp) / 'private', rows=[row], dataset_revision='rev',
                profile='swegym-legacy', runner=runner)
            scorer.preflight()
            self.assertTrue(scorer.grade(row['instance_id'], 'diff')['resolved'])
            self.assertFalse(scorer.grade(row['instance_id'], '')['resolved'])
            self.assertEqual(scorer.rows[row['instance_id']]['instance_id'], row['instance_id'])
            self.assertEqual(scorer.fingerprint['evaluator_profile'], 'swegym-legacy')
            scorer.rows[row['instance_id']]['version'] = None
            with self.assertRaisesRegex(ValueError, 'version metadata'):
                scorer.preflight()

    def test_official_scorer_rejects_mismatched_public_data_or_revision(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch('subprocess.check_output', side_effect=lambda args, **kwargs:
                   SWEBENCH_REVISION + '\n' if args[-1] == 'HEAD' else ''):
            scorer = OfficialScorer(checkout=tmp, python='/usr/bin/python3',
                private_root=Path(tmp) / 'private', rows=[ROW], dataset_revision='rev')
            projection = {key: ROW[key] for key in (
                'instance_id', 'repo', 'base_commit', 'problem_statement')}
            scorer.validate_tasks({ROW['instance_id']: projection}, 'rev')
            with self.assertRaisesRegex(ValueError, 'revisions differ'):
                scorer.validate_tasks({ROW['instance_id']: projection}, 'wrong')
            for key in ('repo', 'base_commit', 'problem_statement'):
                changed = dict(projection, **{key: 'b' * 40 if key == 'base_commit' else 'other'})
                with self.assertRaisesRegex(ValueError, 'task differ'):
                    scorer.validate_tasks({ROW['instance_id']: changed}, 'rev')




class MultiSourceTests(unittest.TestCase):
    def inputs(self):
        from utility_harness.adapters.swebench import STANDARD, VERIFIED
        sources, rows, scorers = {}, {}, {}
        for index, (part, split) in enumerate([('search', 'train'), ('validation', 'dev'), ('test', 'test')]):
            row = dict(ROW, instance_id='owner__repo-' + str(index + 1),
                       problem_statement='Distinct issue ' + str(index))
            sources[part] = dict(dataset=VERIFIED if part == 'test' else STANDARD,
                dataset_revision=str(index + 1) * 40, split=split, case_ids=[row['instance_id']])
            rows[part] = [row]
            class BoundScorer(Scorer):
                def validate_tasks(self, tasks, revision):
                    self.binding = (tasks, revision)
            scorers[part] = BoundScorer()
        return dict(sources=sources), rows, scorers

    def make(self, config, rows, scorers):
        from utility_harness.adapters.swebench import SWEBenchMultiSourceAdapter
        return SWEBenchMultiSourceAdapter(config, rows=rows, scorers=scorers,
                                         repository_factory=Repo)

    def test_routes_partitions_and_hides_heldout_text(self):
        config, rows, scorers = self.inputs()
        adapter = self.make(config, rows, scorers)
        self.assertEqual([c['partition'] for c in adapter.cases()], ['search', 'validation', 'test'])
        self.assertEqual(adapter.task_texts(), ['Distinct issue 0'])
        for case in adapter.cases():
            episode = adapter.open(case, None, case['id'])
            episode.score({})
            self.assertEqual(len(scorers[case['partition']].calls), 1)
            binding, revision = scorers[case['partition']].binding
            self.assertEqual(set(binding), {case['id']})
            self.assertEqual(revision, config['sources'][case['partition']]['dataset_revision'])
            with self.assertRaises(ValueError):
                adapter.open(dict(case, partition='incorrect'), None, 'wrong')
        self.assertNotIn('SECRET', json.dumps(adapter.fingerprint))

    def test_within_partition_problem_duplicates_are_retained(self):
        config, rows, scorers = self.inputs()
        extra = dict(rows['search'][0], instance_id='owner__repo-99')
        rows['search'].append(extra)
        config['sources']['search']['case_ids'].append(extra['instance_id'])
        adapter = self.make(config, rows, scorers)
        self.assertEqual(len(adapter.adapters['search'].cases()), 2)

    def test_swegym_training_source_keeps_verified_heldout(self):
        config, rows, scorers = self.inputs()
        config['sources']['search']['dataset'] = 'SWE-Gym/SWE-Gym'
        adapter = self.make(config, rows, scorers)
        self.assertEqual(len(adapter.adapters['search'].cases()), 1)
        self.assertEqual(adapter.adapters['test'].config['dataset'], 'princeton-nlp/SWE-bench_Verified')
        config['sources']['validation']['dataset'] = 'SWE-Gym/SWE-Gym'
        with self.assertRaisesRegex(ValueError, 'protocol partition'):
            self.make(config, rows, scorers)

    def test_rejects_cross_source_overlap_and_relabeling(self):
        for kind in ('instance', 'issue', 'linked_issue', 'problem', 'relabel', 'revision', 'test_scope'):
            config, rows, scorers = self.inputs()
            if kind == 'instance':
                rows['test'][0]['instance_id'] = rows['search'][0]['instance_id']
            elif kind == 'issue':
                rows['test'][0]['instance_id'] = 'alias-1'
            elif kind == 'linked_issue':
                rows['search'][0]['problem_statement'] += ' https://github.com/shared/repo/issues/9'
                rows['test'][0]['problem_statement'] += ' https://github.com/shared/repo/issues/9'
            elif kind == 'problem':
                rows['test'][0]['problem_statement'] = ' Distinct  issue 0\n'
            elif kind == 'relabel':
                config['sources']['search']['dataset'] = 'princeton-nlp/SWE-bench_Verified'
            elif kind == 'revision':
                config['sources']['search']['dataset_revision'] = 'main'
            else:
                rows['test'].append(dict(ROW, instance_id='other-9', problem_statement='Other issue'))
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.make(config, rows, scorers)


if __name__ == '__main__':
    unittest.main()
