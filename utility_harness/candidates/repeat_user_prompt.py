from utility_harness.core.contracts import AgentHooks

class Hooks(AgentHooks):
    def prepare_model_context(self, messages, context):
        if messages[-1]["role"] == "tool":
            users = [m for m in context["initial_messages"] if m["role"] == "user"]
            if users:
                messages.append(dict(users[-1]))
        return messages

def build_hooks(config):
    return Hooks()
