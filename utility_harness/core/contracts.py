"""Public agent-hook contract. Worker boundary values are JSON only."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    allow: bool = True
    reason: str = ""


class AgentHooks:
    def build_system_prompt(self, prompt, context):
        return prompt

    def prepare_model_context(self, messages, context):
        return messages

    def before_tool_call(self, call, context):
        return Decision()

    def after_tool_result(self, result, context):
        return result

    def before_final_answer(self, answer, context):
        return answer


# Source compatibility for migrated hooks; no import of the old package.
SafetyHooks = AgentHooks
