"""Run with python -m safety_harness --help."""
from contextlib import nullcontext
from .scheduling import run_lock
import argparse
import json
from pathlib import Path
from .config import load
from .evaluation import evaluate, preflight
from .freeze import freeze, frozen_test
from .search.engine import initialize, run_search, metrics_rows
from .storage import read
from .reporting import history

def main(argv=None):
    parser = argparse.ArgumentParser(description="Optimize portable safety hooks")
    sub = parser.add_subparsers(dest="command", required=True)
    default = str(Path(__file__).parent/"configs/agentdyn.yaml")
    for command in ("search", "evaluate", "freeze", "history", "summarize"):
        p = sub.add_parser(command)
        p.add_argument("--config", default=default)
        p.add_argument("--run", required=True)
        if command in {"search", "freeze"}:
            p.add_argument("--baseline-run", help="Baseline source run (must match the original search when freezing)")
        if command == "evaluate":
            p.add_argument("--candidate", required=True)
            p.add_argument("--split", choices=["search", "validation", "benign_development"], default="search")
        if command == "freeze":
            p.add_argument("--candidates", nargs="+")
        if command == "history":
            p.add_argument("--split", choices=["search", "validation"], default="search")
            p.add_argument("--candidate")
            p.add_argument("--view", choices=["metrics", "frontier", "failures", "code", "diff"], default="metrics")
            p.add_argument("--other")
    for command in ("test", "transfer-test"):
        p = sub.add_parser(command)
        p.add_argument("--manifest", required=True)
        p.add_argument("--candidate")
        if command == "transfer-test":
            p.add_argument("--target")
    args = parser.parse_args(argv)
    owns_run = args.command in {'evaluate', 'rescore', 'summarize'}
    with run_lock(args.run) if owns_run else nullcontext():
        if args.command in {"test", "transfer-test"}:
            value = frozen_test(args.manifest, transfer=args.command == "transfer-test",
                                target=getattr(args, "target", None), candidate=args.candidate)
        else:
            if args.command == 'summarize':
                from .summary import summarize
                print(json.dumps(str(summarize(args.run)), ensure_ascii=False))
                return
            config = load(args.config)
            if getattr(args, "baseline_run", None):
                config["search"]["baseline_run"] = str(Path(args.baseline_run).resolve())
            if args.command == "search":
                preflight(config, config["experiment"]["source"])
                if (Path(args.run)/"private/frozen/manifest.json").exists():
                    raise ValueError("Search run is frozen; create a new experiment")
                value = run_search(config, args.run)
            elif args.command == "freeze":
                value = str(freeze(config, args.run, args.candidates))
            elif args.command == "history":
                value = history(args.run, config["experiment"]["source"], args.split,
                                args.view, args.candidate, args.other)
            else:
                splits = initialize(config, args.run)
                evaluation_config = read(Path(args.run)/'private/run.json').get('evaluation_config', config)
                value = evaluate(evaluation_config, args.run, args.candidate, config["experiment"]["source"],
                    splits["partitions"].get(args.split, []), args.split)
                if (Path(args.run)/'normalization.search.json').exists():
                    from .summary import summarize
                    summarize(args.run)
        print(json.dumps(value, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
