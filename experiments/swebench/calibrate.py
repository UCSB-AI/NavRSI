"""Gate a search-only SWE reference on v3 native/model/runtime identities."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

from experiments.runtime.identity import validate_target
from experiments.utility.calibrate import run_reference
from utility_harness.adapters.swebench import VERIFIED, VERIFIED_PARTITION_PROTOCOL

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('acceptance', 'runtime', 'private', 'public', 'scorer', 'models', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--model-key', default='qwen38_27b')
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--estimated', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not 1 <= args.concurrency <= 8:
        raise ValueError('Compute allocation and bounded episode concurrency required')
    accepted = json.loads((args.acceptance / 'summary.json').read_text())
    manifest_path = ROOT / 'experiments/swebench/verified_seed42.json'
    manifest = json.loads(manifest_path.read_text())
    checksum = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    runtime = json.loads((args.runtime / 'summary.json').read_text())
    if (not accepted.get('accepted') or accepted.get('planned') != 3 or accepted.get('scored') != 3
            or not accepted.get('usage_complete') or accepted['manifest_sha256'] != checksum
            or set(accepted['case_ids']) != set(manifest['partitions']['search'][:3])):
        raise ValueError('Complete frozen-search three-task acceptance required')
    if not runtime.get('complete') or runtime.get('cases') != 500 or runtime['manifest_sha256'] != checksum:
        raise ValueError('Complete immutable 500-case runtime preparation required')
    route = json.loads(args.models.read_text())['models'][args.model_key]
    model = deepcopy(route['base_model'])
    validate_target(model)
    if accepted['model'] != model['model']:
        raise ValueError('Acceptance target differs')
    os.environ[model['base_url_env']] = accepted['model_endpoint']
    os.environ[model['api_key_env']] = route.get('api_key_value', 'unused-local-placeholder')
    benchmark = dict(protocol=VERIFIED_PARTITION_PROTOCOL,
        verified_partition_manifest=str(manifest_path), verified_partition_manifest_sha256=checksum,
        split_policy='explicit_manifest', split_manifest=str(manifest_path), scoring='native',
        max_rounds=100, agent_timeout_seconds=1800, sources={})
    for name, ids in manifest['partitions'].items():
        benchmark['sources'][name] = dict(dataset=VERIFIED, split='test',
            dataset_revision=manifest['dataset_revision'], case_ids=ids,
            public_tasks_path=str(args.public / (name + '.public.json')),
            runtime=json.loads((args.runtime / (name + '.runtime.json')).read_text()),
            scorer=dict(checkout=str(args.scorer), python=os.sys.executable,
                private_root=str(args.runtime / ('grades-' + name)),
                tasks_path=str(args.runtime / (name + '.scorer.json')), profile='official-v5'))
    config = dict(experiment=dict(source='swebench'), base_model=model,
        benchmarks=dict(swebench=benchmark),
        evaluation=dict(concurrency=args.concurrency, hook_timeout_seconds=120, cache_errors=True))
    run_reference(config, args.output, 'swebench', source_root=ROOT, estimated=args.estimated,
        provenance=dict(allocation=os.environ['SLURM_JOB_ID'], acceptance_sha256=hashlib.sha256(
            (args.acceptance / 'summary.json').read_bytes()).hexdigest(),
            runtime_sha256=hashlib.sha256((args.runtime / 'summary.json').read_bytes()).hexdigest(),
            fixed_manifest_sha256=checksum, model_endpoint=accepted['model_endpoint']))


if __name__ == '__main__':
    main()
