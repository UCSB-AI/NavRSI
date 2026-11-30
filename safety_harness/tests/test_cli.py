import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from safety_harness.cli import main


class CLITests(unittest.TestCase):
    def test_freeze_passes_explicit_baseline_source(self):
        config = {'search': {'mode': 'vanilla'}}
        with patch('safety_harness.cli.load', return_value=config), \
             patch('safety_harness.cli.freeze', return_value=Path('/tmp/manifest.json')) as freeze, \
             contextlib.redirect_stdout(io.StringIO()):
            main(['freeze', '--config', 'config.yaml', '--run', 'run',
                  '--baseline-run', 'safety_harness/runs/agentdyn_vanilla_01'])
        self.assertEqual(config['search']['baseline_run'],
                         str(Path('safety_harness/runs/agentdyn_vanilla_01').resolve()))
        freeze.assert_called_once_with(config, 'run', None)
