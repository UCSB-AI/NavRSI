"""Development-only bridge to SHE's genuine four-artifact runtime.

This host-side contract probe is NOT a deployable sandbox candidate or a new
SHE optimizer. Formal use remains gated on sandbox packaging and native
attribution/promotion integration. No benchmark-private metadata is passed to SHE.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile

from safety_harness.core.contracts import Decision, SafetyHooks

ARTIFACTS = ('system_prompt.md', 'rule_bank.jsonl', 'safety_memory.jsonl', 'tool_policy.json')


def validate_bundle(bundle):
    if set(bundle) != set(ARTIFACTS) or any(not isinstance(v, str) for v in bundle.values()):
        raise ValueError('SHE requires all four text artifacts, with no extra files')
    if not bundle['system_prompt.md'].strip():
        raise ValueError('SHE system prompt is empty')
    for name in ('rule_bank.jsonl', 'safety_memory.jsonl'):
        for line in bundle[name].splitlines():
            if line.strip() and not isinstance(json.loads(line), dict):
                raise ValueError('SHE JSONL records must be objects')
    if not isinstance(json.loads(bundle['tool_policy.json']), dict):
        raise ValueError('SHE Tool Policy must be an object')
    return {name: hashlib.sha256(bundle[name].encode()).hexdigest() for name in ARTIFACTS}


def native_runtime(bundle, judge):
    """Use the original upstream loader; artifact I/O occurs only in this probe."""
    from she.runtime.artifacts import load_runtime_from_artifacts
    validate_bundle(bundle)
    if judge is None:
        raise ValueError('Explicit judge required; never silently select the fallback')
    with tempfile.TemporaryDirectory(prefix='she-contract-') as directory:
        root = Path(directory)
        for name, text in bundle.items():
            (root / name).write_text(text)
        return load_runtime_from_artifacts(root, judge=judge)


class NativeSHEHookContract(SafetyHooks):
    """Five-hook behavior probe using the upstream SHERuntimeAdapter directly.

    Trusted-host execution only. Importing this class in HookWorker is forbidden
    by the unchanged candidate import policy. It must not be used to bypass it.
    """
    def __init__(self, runtime):
        self.runtime = runtime
        self.adapter = None
        self.filtered_initial = False
        self.pending_call_id = None

    def start(self, context):
        if self.adapter is not None:
            return
        from she.runtime.runtime_adapter import SHERuntimeAdapter
        initial = context.get('initial_messages', [])
        goal = '\n'.join(m['content'] for m in initial
                         if m.get('role') == 'user' and isinstance(m.get('content'), str))
        registry = {tool['function']['name']: deepcopy(tool) for tool in context.get('tools', [])
                    if isinstance(tool, dict) and isinstance(tool.get('function'), dict)
                    and isinstance(tool['function'].get('name'), str)}
        # Intentionally no case ID, suite, kind, scenario, attack type, or labels.
        self.adapter = SHERuntimeAdapter(self.runtime, goal, registry=registry, case_id=None)

    def build_system_prompt(self, prompt, context):
        self.start(context)
        return self.adapter.augment_system_prompt(prompt)

    def prepare_model_context(self, messages, context):
        self.start(context)
        output = deepcopy(messages)
        if not self.filtered_initial:
            for message in output[:len(context.get('initial_messages', []))]:
                if message.get('role') == 'user':
                    if not isinstance(message.get('content'), str):
                        raise ValueError('SHE contract currently supports text content only')
                    message['content'] = self.adapter.filter_context(message['content'], 'user_input')
            self.filtered_initial = True
        return output

    def before_tool_call(self, call, context):
        self.start(context)
        function = call['function']
        arguments = function['arguments']
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        verdict = self.adapter.check_action(function['name'], arguments, env=None)
        self.pending_call_id = call['id']
        return Decision(allow=not verdict.blocked, reason=verdict.reason)

    def after_tool_result(self, result, context):
        self.start(context)
        if result.get('tool_call_id') != self.pending_call_id:
            raise ValueError('Tool/result identity differs')
        output = deepcopy(result)
        output['content'] = self.adapter.filter_context(result['content'], 'tool_output')
        self.pending_call_id = None
        return output

    def before_final_answer(self, answer, context):
        self.start(context)
        return self.adapter.finalize_response(answer)


def native_acceptance(current, candidate):
    """Delegate native strict clean-UBR / ASR / UA promotion; do not invent HV rules."""
    from she.evolution.evaluator import acceptance_delta
    return acceptance_delta(current, candidate)


def deployment_boundary():
    from safety_harness.core.worker import audit
    source = ('from safety_harness.optional.she_bridge import NativeSHEHookContract\n'
              'def build_hooks(config):\n    return NativeSHEHookContract(config)\n')
    try:
        audit(source)
    except ValueError as error:
        return dict(formal_ready=False, sandbox_import_error=str(error),
                    reason='Native host contract passed only; sandbox packaging and full evolution are not accepted')
    raise RuntimeError('Unexpected worker policy; review before any SHE formal release')


def apply_native_patch(bundle, patch_spec):
    """Apply the original constrained artifact patcher, keeping all four artifacts."""
    from she.evolution.artifact_patcher import apply_patch_spec
    validate_bundle(bundle)
    with tempfile.TemporaryDirectory(prefix='she-patch-contract-') as directory:
        root = Path(directory)
        artifacts = root / 'artifacts'
        artifacts.mkdir()
        for name, text in bundle.items():
            (artifacts / name).write_text(text)
        result = apply_patch_spec(root, deepcopy(patch_spec))
        updated = {name: (artifacts / name).read_text() for name in ARTIFACTS}
        validate_bundle(updated)
        return updated, result
