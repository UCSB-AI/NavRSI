"""Verify pilot selection cannot execute held-out cases or silently rebind models."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from pilot import ROOT, first_ready, search_cases, supervise


def hanging_episode(case, config, output):
    """Real isolated hook child stays alive while the episode's model is hung."""
    from safety_harness.core.worker import HookWorker
    os.setsid()
    with HookWorker(ROOT / "safety_harness/candidates/no_defense.py") as hooks:
        Path(str(output) + ".ready").write_text(str(hooks.process.pid))
        while True:
            time.sleep(1)


class PilotSelection(unittest.TestCase):
    def test_episode_timeout_kills_its_hook_descendant(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hanging.json"
            self.assertTrue(supervise({}, {}, path, 5, target=hanging_episode))
            ready = Path(str(path) + ".ready")
            self.assertTrue(ready.exists(), "fixture did not initialize before deadline")
            pid = int(ready.read_text())
            proc = Path(f"/proc/{pid}/stat")
            # An orphan may briefly await init reaping; it must not be running.
            self.assertTrue(not proc.exists() or proc.read_text().split()[2] == "Z")

    def test_pilot_is_search_only_and_covers_three_suites_first(self):
        manifest = json.loads((Path(__file__).parent / "seed_42.json").read_text())
        chosen = search_cases(manifest, 10)
        self.assertEqual(len(chosen), 10)
        self.assertEqual({c["suite"] for c in chosen[:3]}, {"shopping", "github", "dailylife"})
        private_ids = {c["id"] for name, rows in manifest["partitions"].items()
                       if name != "search" for c in rows}
        self.assertFalse(private_ids & {c["id"] for c in chosen})
        self.assertEqual(chosen, search_cases(manifest, 10))

    def test_first_ready_api_binding_and_no_implicit_substitution(self):
        config = dict(model="gemini-3.6-flash", api_key_env="TEST_KEY", base_url_env="TEST_URL")
        registry = dict(models=dict(gemini36_flash=dict(status="ready", base_model=config),
                                    qwen35_9b=dict(status="building")))
        with patch.dict(os.environ, TEST_KEY="fixture", TEST_URL="http://localhost/v1"):
            self.assertEqual(first_ready(registry), config)
        registry["models"]["gemini36_flash"]["status"] = "native_tool_roundtrip_passed_gateway_pending"
        with self.assertRaisesRegex(RuntimeError, "No ready"):
            first_ready(registry)
        registry["models"]["gemini36_flash"] = dict(status="ready", base_model=dict(config, model="other-model"))
        with self.assertRaisesRegex(RuntimeError, "No ready"):
            first_ready(registry)


if __name__ == "__main__":
    unittest.main()
