import subprocess
import tempfile
import unittest
from pathlib import Path
from safety_harness.release import build_release
from safety_harness.storage import read
class ReleaseTests(unittest.TestCase):
    def test_committed_content_and_evidence_are_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);repo=root/'repo';repo.mkdir()
            def git(*args):return subprocess.run(['git','-C',str(repo),*args],check=True,capture_output=True,text=True)
            git('init');git('config','user.email','test@example.invalid');git('config','user.name','test')
            (repo/'source.py').write_text('committed\n');git('add','.');git('commit','-m','fixture')
            (repo/'source.py').write_text('uncommitted\n')
            evidence={k:'verified-digest' for k in ('protocol_sha256','budget_sha256','acceptance_sha256','capacity_sha256')}
            manifest=build_release(repo,'HEAD',root/'release',identities=evidence)
            self.assertEqual((manifest.parent/'source.py').read_text(),'committed\n')
            self.assertEqual(read(manifest)['identities'],evidence)
            self.assertFalse((manifest.parent/'source.py').stat().st_mode & 0o222)
            with self.assertRaises(ValueError):build_release(repo,'HEAD',root/'release',identities=evidence)
            # Restore local fixture write permissions for deterministic cleanup.
            for p in manifest.parent.rglob('*'):p.chmod(0o755 if p.is_dir() else 0o644)
            manifest.parent.chmod(0o755)
