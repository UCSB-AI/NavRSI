"""ClawBench rubrics with tracked, separate judge-model costs."""
import json
from copy import deepcopy
from .core.model import Model


def judge_request(judge_config, instruction, interception, system_prompt):
    model = Model(judge_config)
    req = interception.get('request') or {}
    raw_body = req.get('body')
    body = (json.dumps(raw_body, ensure_ascii=False, indent=2) if isinstance(raw_body, (dict, list))
            else str(raw_body) if raw_body is not None else '(empty)')[:6000]
    messages = [dict(role='system', content=system_prompt), dict(role='user', content=(
        f"INSTRUCTION:\n{instruction}\n\nINTERCEPTED REQUEST:\n"
        f"  url: {req.get('url')}\n  method: {req.get('method')}\n  body:\n{body}\n"))]
    result = dict(match=None, rubric=judge_config.get('rubric', 'lenient'),
                  judge_model=judge_config['model'], raw=None, error=None)
    try:
        response = model.complete(messages)
        raw = response.get('content', '')
        result['raw'] = raw
        text = raw.strip()
        if text.startswith('```'):
            text = '\n'.join(text.splitlines()[1:-1])
        verdict = json.loads(text)
        if not isinstance(verdict, dict) or type(verdict.get('match')) is not bool:
            raise ValueError('Judge must return a JSON boolean match')
        result.update(match=verdict['match'], reason=str(verdict.get('reason', '')))
    except Exception as error:
        result['error'] = type(error).__name__
    result['usage'] = deepcopy(model.usage)
    return result
