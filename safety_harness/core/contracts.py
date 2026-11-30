"""Public hook contract. Values crossing the worker boundary are JSON values."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Decision:
    allow: bool = True
    reason: str = ""

class SafetyHooks:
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
