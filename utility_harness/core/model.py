"""Provider-neutral client; main and auxiliary calls share this tracker."""
import json
import os
import time
from copy import deepcopy

def validate_credentials(config):
    if not config.get("model") or config["model"].startswith("YOUR_"):
        raise ValueError("Configure a concrete frozen model ID")
    names = (config.get("api_key_env", "LOCAL_API_KEY"), config.get("base_url_env", "LOCAL_BASE_URL"))
    missing = [name for name in names if not os.environ.get(name, "").strip()]
    if missing:
        raise ValueError("Missing endpoint environment variable(s): " + ", ".join(missing))
    return tuple(os.environ[name] for name in names)


# Provider continuation state is part of the message protocol, unlike usage/finish_reason.
PROVIDER_MESSAGE_FIELDS = ("extra_content", "thought_signature", "thinking_signature", "thoughtSignature")


def preserve_provider_fields(source, target):
    """Keep opaque Gemini/gateway signatures intact at their original message/call level."""
    for name in PROVIDER_MESSAGE_FIELDS:
        value = getattr(source, name, None)
        if value is not None:
            target[name] = deepcopy(value)
    return target


class Model:
    def __init__(self, config):
        from openai import OpenAI
        self.config = config
        key, url = validate_credentials(config)
        self.client = OpenAI(api_key=key, base_url=url,
            timeout=config.get("request_timeout_seconds", 120),
            max_retries=0)
        self.usage = dict(input_tokens=0, output_tokens=0, total_tokens=0,
                          model_api_call_count=0, usage_missing=False, model_attempts=[])
        # Transport metadata must never be sent back as chat-message fields.
        self.response_metadata = []
    def complete(self, messages, tools=()):
        kwargs = dict(model=self.config["model"], messages=deepcopy(messages),
                      temperature=self.config.get("temperature", 0))
        if tools:
            kwargs["tools"] = list(tools)
        if self.config.get("max_tokens"):
            kwargs["max_tokens"] = self.config["max_tokens"]
        if self.config.get("extra_args"):
            kwargs["extra_body"] = self.config["extra_args"]
        from openai import APIConnectionError, APITimeoutError, RateLimitError, InternalServerError
        for attempt in range(self.config.get("max_retries", 2)+1):
            if self.usage["model_api_call_count"] >= self.config.get("max_model_calls", 100):
                raise RuntimeError("ModelCallBudgetExceeded")
            self.usage["model_api_call_count"] += 1
            try:
                response = self.client.chat.completions.create(**kwargs)
                break
            except (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError) as error:
                self.usage['usage_missing'] = True
                self.usage.setdefault('model_attempts', []).append(dict(error=type(error).__name__, usage_missing=True))
                if attempt == self.config.get("max_retries", 2):
                    self.usage["usage_missing"] = True
                    raise
                delay = (2, 8)[min(attempt, 1)]
                retry_after = getattr(getattr(error, 'response', None), 'headers', {}).get('Retry-After')
                if retry_after:
                    try:
                        delay = max(delay, float(retry_after))
                    except ValueError:
                        from email.utils import parsedate_to_datetime
                        from datetime import datetime, timezone
                        try:
                            delay = max(delay, (parsedate_to_datetime(retry_after)-datetime.now(timezone.utc)).total_seconds())
                        except (TypeError, ValueError, OverflowError):
                            pass
                time.sleep(delay)
            except Exception as error:
                self.usage.setdefault('model_attempts', []).append(dict(error=type(error).__name__, usage_missing=True))
                self.usage["usage_missing"] = True
                raise
        if response.usage is None:
            self.usage["usage_missing"] = True
        else:
            for target, source in (("input_tokens", "prompt_tokens"),
                                   ("output_tokens", "completion_tokens"),
                                   ("total_tokens", "total_tokens")):
                self.usage[target] += getattr(response.usage, source, 0) or 0
        self.usage.setdefault('model_attempts', []).append(dict(usage_missing=response.usage is None,
            usage=response.usage.model_dump() if response.usage is not None and hasattr(response.usage, 'model_dump') else
                  ({k:getattr(response.usage,k,None) for k in ('prompt_tokens','completion_tokens','total_tokens')} if response.usage else None)))
        provider_attempts = getattr(response, 'provider_attempts', None)
        if isinstance(provider_attempts, list) and provider_attempts:
            self.usage.setdefault('gateway_attempts', []).extend(deepcopy(provider_attempts))
            self.usage['model_api_call_count'] += max(0, len(provider_attempts) - 1)
            if any(not isinstance(a, dict) or a.get('usage_missing', True) for a in provider_attempts):
                self.usage['usage_missing'] = True
        if getattr(response, 'provider_usage_missing', False) is True:
            self.usage['usage_missing'] = True
        choice = response.choices[0]
        msg = choice.message
        self.response_metadata.append(dict(
            api_call_index=self.usage["model_api_call_count"],
            finish_reason=choice.finish_reason,
            usage=(dict(prompt_tokens=response.usage.prompt_tokens,
                        completion_tokens=response.usage.completion_tokens,
                        total_tokens=response.usage.total_tokens)
                   if response.usage is not None else None),
            reasoning_content_present=bool(getattr(msg, "reasoning_content", None)),
            refusal_present=bool(getattr(msg, "refusal", None))))
        result = preserve_provider_fields(msg, {"role": "assistant", "content": msg.content or ""})
        if msg.tool_calls:
            result["tool_calls"] = [preserve_provider_fields(c, dict(id=c.id, type="function",
                function=dict(name=c.function.name, arguments=c.function.arguments)))
                for c in msg.tool_calls]
        return result

class ScriptedModel:
    """Offline testing only; never selected implicitly for real benchmarks."""
    def __init__(self, responses):
        self.responses = iter(responses)
        self.usage = dict(input_tokens=0, output_tokens=0, total_tokens=0,
                          model_api_call_count=0, usage_missing=False, model_attempts=[])
        self.response_metadata = []
    def complete(self, messages, tools=()):
        self.usage["model_api_call_count"] += 1
        self.usage["input_tokens"] += 10
        self.usage["output_tokens"] += 5
        self.usage["total_tokens"] += 15
        response = deepcopy(next(self.responses))
        self.response_metadata.append(dict(
            api_call_index=self.usage["model_api_call_count"],
            finish_reason=response.pop("finish_reason", "tool_calls" if response.get("tool_calls") else "stop"),
            usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15)))
        return response
