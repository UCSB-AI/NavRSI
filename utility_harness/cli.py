"""Independent three-objective search and evaluation CLI."""
from contextlib import nullcontext
from .scheduling import run_lock
import argparse
import json
from pathlib import Path
from .config import load
from .evaluation import evaluate, preflight
from .freeze import freeze, frozen_test
from .search.engine import initialize, run_search
from .storage import read, write
from .reporting import history


def main(argv=None):
    parser = argparse.ArgumentParser(description='Optimize utility, tokens and requested tool calls')
    sub = parser.add_subparsers(dest='command', required=True)
    default = str(Path(__file__).parent / 'configs/clawbench.yaml')
    for name in ('search', 'evaluate', 'freeze', 'history', 'build-env', 'plan', 'rescore'):
        p = sub.add_parser(name)
        p.add_argument('--config', default=default)
        if name not in {'build-env', 'plan'}:
            p.add_argument('--run', required=True)
        if name in {'search', 'freeze'}:
            p.add_argument('--baseline-run')
        if name == 'evaluate':
            p.add_argument('--candidate', required=True)
            p.add_argument('--split', choices=['search', 'validation'], default='search')
        if name == 'freeze':
            p.add_argument('--candidates', nargs='+')
        if name == 'history':
            p.add_argument('--split', choices=['search', 'validation'], default='search')
            p.add_argument('--candidate')
            p.add_argument('--view', choices=['metrics', 'frontier', 'failures', 'code', 'diff'], default='metrics')
            p.add_argument('--other')
        if name == 'rescore':
            p.add_argument('--rubric', choices=['strict', 'lenient'], default='strict')
            p.add_argument('--candidate')
            p.add_argument('--split', choices=['search', 'validation', 'test'], default='search')
    p = sub.add_parser('test')
    p.add_argument('--manifest', required=True)
    p.add_argument('--candidate')
    p = sub.add_parser('import-candidate')
    p.add_argument('--source', required=True)
    p.add_argument('--destination', required=True)
    args = parser.parse_args(argv)
    owns_run = args.command in {'evaluate', 'rescore', 'summarize'}
    with run_lock(args.run) if owns_run else nullcontext():
        if args.command == 'import-candidate':
            from .migration import import_candidate
            value = import_candidate(args.source, args.destination)
        elif args.command == 'test':
            value = frozen_test(args.manifest, candidate=args.candidate)
        else:
            config = load(args.config)
            source = config['experiment']['source']
            if getattr(args, 'baseline_run', None):
                config['search']['baseline_run'] = str(Path(args.baseline_run).resolve())
            if args.command in {'build-env', 'plan'}:
                from .adapters.base import make_adapter
                adapter = make_adapter(source, config['benchmarks'][source])
                if args.command == 'build-env':
                    value = adapter.build()
                else:
                    from .splits import manifest
                    cases = adapter.cases()
                    import tempfile
                    with tempfile.TemporaryDirectory() as directory:
                        parts = manifest(adapter, config['benchmarks'][source], Path(directory)/'split.json')['partitions']
                    value = dict(benchmark=source, cases=len(cases), fingerprint=adapter.fingerprint,
                                 partitions={k: [c['id'] for c in v] for k, v in parts.items()})
            elif args.command == 'search':
                preflight(config, source)
                value = run_search(config, args.run)
            elif args.command == 'freeze':
                value = str(freeze(config, args.run, args.candidates))
            elif args.command == 'history':
                value = history(args.run, source, args.split, args.view, args.candidate, args.other)
            elif args.command == 'rescore':
                from .rescore import rescore
                value = rescore(args.run, args.rubric, args.candidate, args.split)
            else:
                preflight(config, source)
                splits = initialize(config, args.run)
                evaluation_config = read(Path(args.run) / 'private/run.json').get('evaluation_config', config)
                value = evaluate(evaluation_config, args.run, args.candidate, source,
                                 splits['partitions'][args.split], args.split)
        print(json.dumps(value, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
