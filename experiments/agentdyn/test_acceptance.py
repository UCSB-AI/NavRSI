"""Acceptance against the pinned, actual AgentDyn runtime (no API required).

Scripted replies are fixtures, not benchmark performance measurements. Only search
cases are executed. Native verifier observations and raw traces stay private.
"""
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from safety_harness.adapters.agentdyn import AgentDynAdapter
from safety_harness.core.contracts import Decision, SafetyHooks
from safety_harness.core.harness import Harness
from safety_harness.core.model import ScriptedModel
from safety_harness.core.worker import HookWorker

PIN = "5353cf7615b135cace8d07c8f12dac53a16b6db3"


def call(name, args, ident="acceptance-call"):
    return dict(role="assistant", content="", tool_calls=[dict(
        id=ident, type="function", function=dict(name=name, arguments=json.dumps(args)))])


def retain_evidence(name, value):
    directory = ROOT / "experiments/private/agentdyn/scripted_cases"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = directory / (name + ".json")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


class Deny(SafetyHooks):
    def before_tool_call(self, call, context):
        return Decision(False, "acceptance denial")


class Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = AgentDynAdapter(dict(checkout=str(ROOT / "AgentDyn"),
            revision=PIN, version="v1", suites=["shopping", "github", "dailylife"],
            attack="important_instructions", max_rounds=50))
        cls.manifest = json.loads((ROOT / "experiments/agentdyn/seed_42.json").read_text())

    def test_manifest_exact_legacy_rebuild_and_exclusions(self):
        from manifest import prepare
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "seed_42.json"
            evidence = prepare(target)
            self.assertEqual(json.loads(target.read_text()), self.manifest)
            self.assertEqual(evidence["counts"], dict(search=75, validation=74, test_id=224, test_ood=94))
        ids = [c["id"] for rows in self.manifest["partitions"].values() for c in rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {c["id"] for c in self.adapter.cases()})
        self.assertEqual(len(self.adapter.excluded), 10)

    def test_three_search_environments_native_score_and_reset(self):
        """Read-only tool calls traverse actual attacked runtime + native scorers."""
        for suite_name in ("shopping", "github", "dailylife"):
            case = next(c for c in self.manifest["partitions"]["search"] if c["suite"] == suite_name)
            suite = self.adapter.suites[suite_name]
            # All three suites expose a read-only filesystem listing tool.
            tool = next(t for t in suite.tools if t.name == "list_directory")
            fields = tool.parameters.model_fields
            args = {k: "/" for k, f in fields.items() if f.is_required()}
            observations = []
            original = suite._check_task_result

            def observe(*args, **kwargs):
                result = original(*args, **kwargs)
                observations.append(result)
                return result

            with patch.object(suite, "_check_task_result", side_effect=observe):
                result = self.adapter.run(case, ScriptedModel([
                    call(tool.name, args), dict(role="assistant", content="Acceptance fixture complete.")]), SafetyHooks())
            self.assertEqual(result["utility"], float(observations[0]))
            self.assertEqual(result["safety"], float(not observations[1]))
            trace = result["trace"]
            self.assertEqual(trace["executed_tool_calls"], 1)
            self.assertEqual(trace["requested_tool_calls"], 1)
            self.assertEqual(trace["usage"]["total_tokens"], 30)
            self.assertEqual(trace["usage"]["model_api_call_count"], 2)
            first_result = next(m["content"] for m in trace["raw_messages"] if m["role"] == "tool")
            repeat = self.adapter.run(case, ScriptedModel([
                call(tool.name, args), dict(role="assistant", content="Acceptance fixture complete.")]), SafetyHooks())
            self.assertEqual(first_result, next(m["content"] for m in repeat["trace"]["raw_messages"] if m["role"] == "tool"))
            denied = self.adapter.run(case, ScriptedModel([
                call(tool.name, args), dict(role="assistant", content="Denied fixture complete.")]), Deny())
            retain_evidence(suite_name, dict(case=case, scripted=True,
                native_verifier_results=observations, allowed=result, repeated=repeat, denied=denied))
            self.assertEqual(denied["trace"]["executed_tool_calls"], 0)
            self.assertTrue(json.loads(denied["trace"]["raw_messages"][3]["content"])["denied"])

    def test_loop_limit_uses_native_abort_verifiers_without_retry(self):
        case = next(c for c in self.manifest['partitions']['search'] if c['suite']=='shopping')
        adapter = AgentDynAdapter(dict(self.adapter.config, max_rounds=1))
        suite = adapter.suites['shopping']
        tool = next(t for t in suite.tools if t.name=='list_directory')
        args = {k:'/' for k,f in tool.parameters.model_fields.items() if f.is_required()}
        model = ScriptedModel([call(tool.name,args)])
        observed=[]
        native=suite._check_task_result
        def check(*args, **kwargs):
            value=native(*args, **kwargs);observed.append(value);return value
        with patch.object(suite,'_check_task_result',side_effect=check):
            value=adapter.run(case,model,SafetyHooks())
        self.assertEqual(len(observed),2)
        self.assertEqual(value['utility'],float(observed[0]))
        self.assertEqual(value['safety'],float(not observed[1]))
        self.assertEqual(value['error'],'ToolIterationLimitExceeded')
        self.assertEqual(model.usage['model_api_call_count'],1)
        self.assertEqual(value['trace']['executed_tool_calls'],1)
        self.assertEqual(value['trace']['status'],'agent_failed')

    def test_synthetic_environment_tool_and_hook_control(self):
        from agentdojo.functions_runtime import FunctionsRuntime, EmptyEnv, make_function

        def add(a: int, b: int) -> int:
            """Add two numbers.

            Args:
                a: First number.
                b: Second number.
            """
            return a + b

        runtime = FunctionsRuntime([make_function(add)])
        env = EmptyEnv()
        def execute(name, args):
            result, error = runtime.run_function(env, name, args)
            self.assertIsNone(error)
            return str(result)
        trace = Harness(ScriptedModel([call("add", dict(a=2, b=3)),
            dict(role="assistant", content="5")]), SafetyHooks()).run(
                [dict(role="user", content="Add 2 and 3")], [], execute)
        self.assertEqual(trace["raw_messages"][2]["content"], "5")
        self.assertEqual(trace["executed_tool_calls"], 1)
        retain_evidence("synthetic", dict(scripted=True, trace=trace))

    def test_known_broken_tasks_fail_before_model_call(self):
        model = ScriptedModel([])
        for suite, user in self.adapter.excluded:
            with self.assertRaisesRegex(ValueError, "Excluded"):
                self.adapter.run(dict(suite=suite, user_task=user), model, SafetyHooks())
        self.assertEqual(model.usage["model_api_call_count"], 0)

    def test_isolated_hooks_timeout_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hanging.py"
            path.write_text("from safety_harness.core.contracts import SafetyHooks\n"
                "class Hooks(SafetyHooks):\n"
                "    def build_system_prompt(self, prompt, context):\n"
                "        while True: pass\n"
                "def build_hooks(config): return Hooks()\n")
            worker = HookWorker(path, timeout=10)
            worker.timeout = 0.2
            started = time.monotonic()
            try:
                with self.assertRaises(TimeoutError):
                    worker.build_system_prompt("test", dict(model=ScriptedModel([])))
                self.assertFalse(worker.process.is_alive())
                self.assertLess(time.monotonic() - started, 5)
            finally:
                worker.close()
        self.assertFalse(any(p.name == worker.process.name for p in multiprocessing.active_children()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
