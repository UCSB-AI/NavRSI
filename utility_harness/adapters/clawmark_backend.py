"""Native sandbox/state lifecycle under an externally provisioned exclusive lease.

No global environment mutation, credentials, OpenClaw invocation or shared hub
allocation is performed here. The provisioner owns the external service lease.
"""
from pathlib import Path
from ..core.infrastructure import InfrastructureError


class NativeBackend:
    """Connect native TaskContext/managers to a trusted tool transport.

    ``lease`` must expose namespace, isolated=True, and async release(). Its
    namespace covers the sandbox, email/calendar, Notion evaluation hub, Sheets
    roots and any OAuth state. ``transport`` implements prepare(sandbox, task),
    stage_messages(notification), execute(name,args), close(), and tools.
    It must expose only agent permissions, never evaluator/admin credentials.
    All components are allocated afresh by the episode backend factory.
    """
    def __init__(self, task, namespace, artifacts, *, sandbox, state, lease, transport):
        if lease.namespace != namespace or lease.isolated is not True:
            raise ValueError('Backend lease does not cover this episode namespace')
        self.task, self.namespace = task, namespace
        self.artifacts = Path(artifacts)
        self.sandbox, self.state = sandbox, state
        self.lease, self.transport = lease, transport
        self.isolated = True
        self.context = None
        self.closed = False

    @property
    def tools(self):
        return self.transport.tools

    async def start(self):
        await self.sandbox.start()
        await self.state.setup(sandbox=self.sandbox)
        self.context = self.state.create_context(task_dir=self.task.task_dir,
                                                 sandbox=self.sandbox)
        await self.transport.prepare(self.sandbox, self.task)

    async def stage_messages(self, notification):
        return await self.transport.stage_messages(notification)

    async def execute(self, name, args):
        return await self.transport.execute(name, args)

    async def snapshot(self, stage):
        path = self.artifacts / 'snapshots' / stage
        # The sandbox implementation must raise on failed transfers. Upstream
        # DockerSandbox currently ignores docker-cp status: wrap it for live use.
        await self.sandbox.download_dir('/workspace', path)
        if not path.is_dir():
            raise InfrastructureError('Workspace snapshot was not downloaded')
        return path

    async def close(self):
        if self.closed:
            return
        # Always attempt every cleanup, retaining failure instead of claiming
        # success. Native CompositeStateManager swallows some cleanup errors;
        # provisioner.release must independently reconcile external resources.
        errors = []
        for operation in (self.transport.close, self.state.cleanup,
                          lambda: self.sandbox.stop(delete=True), self.lease.release):
            try:
                await operation()
            except BaseException as error:
                errors.append(error)
        if errors:
            raise BaseExceptionGroup('ClawMark backend cleanup failed', errors)
        self.closed = True
