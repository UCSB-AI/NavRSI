"""SCREEN stage boundaries, skill validation and interrupted-generation recovery."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from utility_harness.search.proposer import propose, install_screen_skill

SKILL = '\n'.join(('## Current assessment', 'round 1', '## Cumulative mechanisms',
                   'M01: untested', '## Engineering lessons', '## Update log'))


class ScreenProposerTests(unittest.TestCase):
    def test_invalid_skill_preserves_previous_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'strategy.search.md').write_text('old')
            source = root/'strategy.md'
            for content in ('', 'incomplete'):
                source.write_text(content)
                with self.assertRaises(ValueError):
                    install_screen_skill(source, root)
                self.assertEqual((root/'strategy.search.md').read_text(), 'old')

    def test_separate_sessions_and_resume_after_candidate_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root/'run'
            run.mkdir()
            home = root/'home'
            home.mkdir()
            (run/'strategy.search.md').write_text('old skill')
            (run/'normalization.search.json').write_text('{}')
            (run/'progress.search.json').write_text('[]')
            private = run/'private/candidates/hidden/agentdyn/rollouts/validation'
            private.mkdir(parents=True)
            (private/'secret.json').write_text('held out')
            config = dict(base_model={}, experiment={'source': 'agentdyn'},
                          benchmarks={'agentdyn': {'checkout': str(root/'benchmark')}},
                          search={'mode': 'parent_skill_screen', 'proposer': {'backend': 'claude_cli'}})
            stages = []
            fail_candidate = True

            def execute(command, **kwargs):
                nonlocal fail_candidate
                stage = Path(kwargs['cwd'])
                stages.append(str(stage))
                self.assertTrue((stage/'normalization.search.json').exists())
                self.assertTrue((stage/'progress.search.json').exists())
                self.assertFalse(list(stage.rglob('secret.json')))
                prompt = command[2]
                if 'SCREEN stage 1/2' in prompt:
                    self.assertEqual((stage/'strategy.search.md').read_text(), 'old skill')
                    (stage/'output/strategy.md').write_text(SKILL)
                else:
                    self.assertEqual((stage/'strategy.search.md').read_text(), SKILL)
                    self.assertIn('Do not update or output strategy.md', prompt)
                    if fail_candidate:
                        fail_candidate = False
                        return SimpleNamespace(returncode=1, stdout='{}', stderr='test failure')
                    name = 'iter_01_example'
                    (stage/'output'/f'{name}.py').write_text(
                        'from utility_harness.core.contracts import SafetyHooks\n'
                        'def build_hooks(config):\n    return SafetyHooks()\n')
                    (stage/'output/proposals.json').write_text(json.dumps([dict(name=name)]))
                return SimpleNamespace(returncode=0, stdout='{"usage":{"input_tokens":7}}', stderr='')

            with patch('utility_harness.search.proposer.Path.home', return_value=home), \
                 patch('utility_harness.search.proposer.shutil.which', return_value='/usr/bin/true'), \
                 patch('utility_harness.search.proposer.subprocess.run', side_effect=execute):
                with self.assertRaisesRegex(RuntimeError, 'Proposer API/CLI failed'):
                    propose(config, run, 1, 1, [])
                self.assertEqual((run/'strategy.search.md').read_text(), SKILL)
                # Simulate losing the installed copy: resume must restore the stage-1 checkpoint.
                (run/'strategy.search.md').unlink()
                propose(config, run, 1, 1, [])
            self.assertEqual(len(stages), 3)  # one skill session, two candidate attempts
            self.assertEqual(len(set(stages)), 3)
            self.assertTrue((run/'private/proposer_inputs/iteration_01_skill.json').exists())
            self.assertTrue((run/'private/proposer_inputs/iteration_01.json').exists())
            self.assertEqual(len(list((run/'private/proposer_usage').glob('iteration_*.json'))), 2)
            (run/'strategy.search.md').unlink()
            with patch('utility_harness.search.proposer.subprocess.run', side_effect=AssertionError('No new session')):
                propose(config, run, 1, 1, [])
            self.assertEqual((run/'strategy.search.md').read_text(), SKILL)
