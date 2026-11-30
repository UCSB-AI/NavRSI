"""Failures that must stop evaluation rather than become task-failure scores."""


class InfrastructureError(RuntimeError):
    pass
