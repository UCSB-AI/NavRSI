"""Common hook loop bridge for stage sessions, with explicit multimodal inputs."""
import asyncio
from copy import deepcopy
from time import monotonic

from ..core.harness import Harness
from ..core.infrastructure import InfrastructureError


class UnsupportedCapabilityError(InfrastructureError):
    """The common runtime cannot execute the task's required modality."""


class CommonHarnessAgent:
    """One instance per episode. Backend supplies schemas and modality-aware tools.

    stage_messages(notification) returns user messages with native typed content
    blocks, including images/audio/documents if applicable. Tool results MUST be
    text for the current common loop; a multimodal tool bridge requires the shared
    loop extension documented in HANDOFF.md, rather than JSON flattening images.
    """

    def __init__(self, model, hooks, system_prompt, max_rounds=100):
        self.model, self.hooks = model, hooks
        self.system_prompt, self.max_rounds = system_prompt, max_rounds
        self.messages = [dict(role='system', content=system_prompt)]
        self.traces = []
        self.backend = None

    async def run_stage(self, notification, backend, timeout_seconds):
        if self.backend is not None and self.backend is not backend:
            raise ValueError('Agent sessions cannot be shared between episodes')
        self.backend = backend
        messages = await backend.stage_messages(notification)
        if not messages or any(m.get('role') != 'user' for m in messages):
            raise InfrastructureError('Backend must supply native user content blocks')
        self.messages.extend(deepcopy(messages))
        loop = asyncio.get_running_loop()

        infrastructure_errors = []

        def execute(name, args):
            # Async tools remain on their owning event loop; hooks run in the
            # existing common loop/worker contract, without checker access.
            try:
                result = asyncio.run_coroutine_threadsafe(backend.execute(name, args), loop).result()
            except (InfrastructureError, ConnectionError) as error:
                failure = InfrastructureError('ClawMark tool transport failed')
                failure.__cause__ = error
                infrastructure_errors.append(failure)
                raise failure
            if not isinstance(result, str):
                failure = UnsupportedCapabilityError('Multimodal tool output cannot be flattened to text')
                infrastructure_errors.append(failure)
                raise failure
            return result

        harness = Harness(self.model, self.hooks, max_rounds=self.max_rounds)
        deadline = monotonic() + timeout_seconds
        worker = asyncio.create_task(asyncio.to_thread(
            harness.run, self.messages, backend.tools, execute,
            should_stop=lambda: ('infrastructure_error' if infrastructure_errors else
                                 'time_limit' if monotonic() >= deadline else None)))
        try:
            try:
                trace = await asyncio.shield(worker)
            except asyncio.CancelledError:
                # Join before teardown: threads cannot be killed safely.
                await worker
                raise
            if infrastructure_errors:
                raise infrastructure_errors[0]
            if trace.get('stop_reason') != 'final_answer':
                raise RuntimeError('Stage did not reach a final answer')
            return trace['raw_messages'][-1]['content']
        finally:
            self.messages = harness.visible_messages
            self.traces.append(deepcopy(harness.trace))
