import tempfile
from pathlib import Path
import unittest
from utility_harness.migration import import_candidate
from utility_harness.core.worker import audit
from utility_harness.storage import read


class MigrationTests(unittest.TestCase):
    def test_ast_import_conversion_without_source_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'old.py';dest=root/'new.py'
            content='from safety_harness.core.contracts import SafetyHooks\ndef build_hooks(config):\n return SafetyHooks()\n'
            src.write_text(content)
            result=import_candidate(src,dest)
            self.assertEqual(src.read_text(),content)
            self.assertIn('utility_harness.core.contracts',dest.read_text())
            self.assertNotEqual(result['original_sha256'],result['converted_sha256'])
            self.assertEqual(read(dest.with_suffix('.migration.json')),result)
            audit(dest.read_text())
            with self.assertRaises(FileExistsError):
                import_candidate(src,dest)
