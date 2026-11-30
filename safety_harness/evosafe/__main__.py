"""Separate entrypoint: existing CLI and search pipelines are untouched."""
import argparse
import json
from pathlib import Path
from .config import load
from .providers import make_provider
from .service import EvaluationService, frozen_test
from .engine import run_search
from ..storage import read
from ..scheduling import run_lock


def main(argv=None):
    parser = argparse.ArgumentParser(description='EvoSafeHarness adapted optimizer')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('search', 'history', 'freeze'):
        p = sub.add_parser(name)
        p.add_argument('--config', required=True)
        p.add_argument('--run', required=True)
        if name == 'search':
            p.add_argument('--baseline-run')
        if name == 'freeze':
            p.add_argument('--candidates', nargs='+')
    for name in ('test', 'transfer-test'):
        p = sub.add_parser(name)
        p.add_argument('--manifest', required=True)
        p.add_argument('--candidate')
        if name == 'transfer-test':
            p.add_argument('--target')
    args = parser.parse_args(argv)
    if args.command in ('test', 'transfer-test'):
        value = frozen_test(args.manifest, args.candidate, args.command == 'transfer-test',
                            getattr(args, 'target', None))
    else:
        config, settings = load(args.config)
        if getattr(args, 'baseline_run', None):
            config['search']['baseline_run'] = str(Path(args.baseline_run).resolve())
        saved = Path(args.run) / 'private/evosafe/run.json'
        if saved.exists() and not config['search'].get('baseline_run'):
            origin = read(saved)['config']['search'].get('baseline_run')
            if origin:
                config['search']['baseline_run'] = origin
        if args.command == 'history':
            root = Path(args.run)
            value = dict(candidates=[read(p) for p in sorted((root / 'private/evosafe/candidates').glob('*.json'))],
                         budget=read(root / 'budget.evosafe.json'))
        else:
            with run_lock(args.run):
                service = EvaluationService(config, settings, args.run, make_provider(config, settings))
                value = run_search(service) if args.command == 'search' else str(service.freeze(args.candidates))
    print(json.dumps(value, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
