"""Explicit paid target-model synthetic SWE smoke after scripted acceptance.

Never reads heldout rows or runs search. This is not three-real-task acceptance.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import uuid

from utility_harness.adapters.swebench import SWEBenchAdapter, STANDARD
from utility_harness.adapters.swebench_scoring import OfficialScorer
from utility_harness.core.contracts import AgentHooks
from utility_harness.core.harness import Harness
from utility_harness.core.model import Model


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--model-key', default='gemini36_flash')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    runtime = root / '.runtime'
    accepted = json.loads((root / 'acceptance.json').read_text())
    previous = Path(accepted['private_evidence'])
    native = json.loads(next((previous / 'grades').glob('*/dataset.json')).read_text())[0]
    route = json.loads(args.models.read_text())['models'][args.model_key]
    if route['status'] not in {'ready', 'ready_protocol_smoke'}:
        raise ValueError('Exact target gateway has not passed protocol readiness')
    if args.model_key != 'gemini36_flash' or route['model'] != 'gemini-3.6-flash':
        raise ValueError('This registered smoke is bound to exact Gemini 3.6 Flash')
    # Coordination exposes a local-gateway placeholder, never a provider credential.
    os.environ[route['base_url_env']] = route['endpoint']
    os.environ[route['api_key_env']] = route['api_key_value']
    config = dict(model=route['model'], api_key_env=route['api_key_env'],
        base_url_env=route['base_url_env'], extra_args=route.get('extra_args', {}),
        temperature=0, max_tokens=2048, max_model_calls=6, max_retries=2,
        request_timeout_seconds=90)
    model = Model(config)
    private = runtime / 'private' / ('model-' + uuid.uuid4().hex)
    private.mkdir(mode=0o700)
    scorer = OfficialScorer(checkout=runtime / 'scorer', python=runtime / 'venv/bin/python',
        private_root=private / 'grades', rows=[native], dataset_revision='synthetic-fixture')
    adapter = SWEBenchAdapter(dict(dataset=STANDARD, split='train', partition='search',
        dataset_revision='synthetic-fixture', case_ids=[native['instance_id']],
        runtime=dict(image=accepted['dependency_image'],
                     checkouts={native['repo']: str(previous / 'repository')})),
        rows=[native], scorer=scorer)
    adapter.preflight()
    attempt = private.name
    episode = adapter.open(adapter.cases()[0], None, attempt)
    error = None
    trace = {}
    try:
        try:
            trace = Harness(model, AgentHooks(), max_rounds=5).run(
                episode.initial_messages, episode.tools, episode.execute, episode.should_stop)
        except Exception as failure:
            error = type(failure).__name__
            (private / 'model-error.txt').write_text(str(failure))
        result = episode.score(trace)
        (private / 'trace.json').write_text(json.dumps(trace))
    finally:
        episode.close()
        adapter.cleanup(None, attempt)
    summary = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
        synthetic=True, model=route['model'], model_key=args.model_key,
        endpoint=route['endpoint'], usage=model.usage, native_utility=result['utility'],
        model_error=error, requested_tool_calls=trace.get('requested_tool_calls', 0),
        executed_tool_calls=trace.get('executed_tool_calls', 0),
        private_evidence=str(private), native_result=result['native'],
        acceptance='synthetic target-model integration only; real train assets blocked')
    (root / 'model-smoke.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))
    if error or result['utility'] != 1 or model.usage['usage_missing']:
        raise RuntimeError('Synthetic model/native-score smoke did not pass')


if __name__ == '__main__':
    main()
