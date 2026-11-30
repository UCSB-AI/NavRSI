"""Eight search modes over the same fixed hook framework."""
from ..scheduling import single_writer, ordered_map
from dataclasses import replace
from copy import deepcopy
from pathlib import Path
import sys
from ..adapters.base import make_adapter
from ..evaluation import evaluate, snapshot
from ..metrics import pareto_frontier
from ..reporting import report
from ..splits import manifest
from ..storage import write, read, digest, framework_hash, evaluation_hash
from .pareto import (create_normalization_profile, load_normalization_profile,
    select_guidance, select_paired_guidance, progress_record)
from .variants import screen_case_ids, scheduled_role, target_screen_record, select_screen_winner
from .variants import select_joint_screen_pair, unguided_parents
from .proposer import propose
from .baselines import import_baselines
from .independent import independent_proposals, baseline_snapshot, extend_batch_proposals


def initialize(config, run, *, allow_extend=False):
    run = Path(run)
    signature = dict(config=config, framework=framework_hash(), evaluation=evaluation_hash())
    path = run/"private/run.json"
    if path.exists():
        previous = read(path)
        old_config = previous.get('config', {})
        extended = False
        # Concurrency is a pure execution-throughput knob with no effect on
        # evaluation semantics or determinism; ignore it when detecting a
        # changed run configuration so a cell can be restarted with a
        # different concurrency without losing cached progress.
        def _without_concurrency(c):
            c = deepcopy(c)
            c.get('evaluation', {}).pop('concurrency', None)
            return c
        config_changed = _without_concurrency(old_config) != _without_concurrency(config)
        if config_changed and allow_extend:
            old, new = deepcopy(_without_concurrency(old_config)), deepcopy(_without_concurrency(config))
            old_count = old.setdefault('search', {}).pop('iterations', 5)
            new_count = new.setdefault('search', {}).pop('iterations', 5)
            extended = old == new and type(new_count) is int and type(old_count) is int and new_count > old_count
            extension_kind = 'iterations'
            if not extended:
                old, new = deepcopy(_without_concurrency(old_config)), deepcopy(_without_concurrency(config))
                old_count = old.setdefault('search', {}).pop('best_of_n_candidates', 4)
                new_count = new.setdefault('search', {}).pop('best_of_n_candidates', 4)
                extended = (old == new and new['search'].get('mode') in {'best_of_n', 'independent_best_of_n'}
                            and new['search'].get('iterations') == 1
                            and type(old_count) is int and type(new_count) is int and new_count > old_count > 0)
                extension_kind = 'best_of_n_candidates'
            if extended and (run/'private/frozen/manifest.json').exists():
                raise ValueError('Frozen search cannot be extended')
        if (config_changed and not extended) or previous.get('evaluation') != signature['evaluation']:
            raise ValueError("Run configuration or evaluation framework changed; use a new run or verified migration")
        signature['evaluation_config'] = previous.get('evaluation_config', old_config)
        if extended:
            write(run/'private/search_extensions'/f"{extension_kind}_{new_count:04d}.json",
                  dict(parameter=extension_kind, previous_value=old_count, value=new_count, previous_signature=previous))
        if previous.get('framework') != signature['framework']:
            write(run/'private/framework_updates'/f"{signature['framework']}.json",
                  dict(previous=previous, current=signature, reason='Evaluation fingerprint unchanged'))
    else:
        signature['evaluation_config'] = deepcopy(config)
    write(path, signature)
    source = config["experiment"]["source"]
    adapter = make_adapter(source, config["benchmarks"][source])
    split = manifest(adapter, config["benchmarks"][source], run/"private/splits.json")
    # Publish only search case metadata, with no private group/label metadata.
    write(run/"split.search.json", [{k:v for k,v in c.items() if k != "group"} for c in split["partitions"]["search"]])
    return split


def metrics_rows(run, source, split="search"):
    root = Path(run)/("candidates" if split == "search" else "private/candidates")
    return [read(p) for p in sorted(root.glob(f"*/{source}/metrics.{split}.json"))]


@single_writer
def run_search(config, run, *, evaluator=evaluate, proposer=propose):
    def status(message):
        print(f"[search] {message}", file=sys.stderr, flush=True)
    run = Path(run)
    status(f"initializing run={run}")
    if (run/"private/frozen/manifest.json").exists():
        raise ValueError("Frozen search cannot resume")
    independent = config['search']['mode'] == 'independent_best_of_n'
    if independent:
        if config['search'].get('iterations') != 1:
            raise ValueError('independent_best_of_n requires search.iterations: 1 (no round feedback)')
    if config['search']['mode'] in {'best_of_n', 'independent_best_of_n'}:
        amount = config['search'].get('best_of_n_candidates', 4)
        if type(amount) is not int or amount < 1:
            raise ValueError('best_of_n_candidates must be a positive integer')
    split = initialize(config, run, allow_extend=True)
    evaluation_config = read(run/'private/run.json').get('evaluation_config', config) if (run/'private/run.json').exists() else config
    def run_evaluation(*args, **kwargs):
        return evaluator(evaluation_config, *args, **kwargs)
    source = config["experiment"]["source"]
    settings = config["search"]
    mode = settings["mode"]
    if mode == 'parent_skill_screen':
        for switch in ('screen_guidance', 'screen_skill'):
            if type(settings.get(switch, True)) is not bool:
                raise ValueError(f'{switch} must be a boolean')
    seed = settings.get("seed", 42)
    baselines = settings.get("baselines", ["no_defense", "repeat_user_prompt", "spotlighting", "provenance_marking"])
    extending_pool = (mode in {'best_of_n', 'independent_best_of_n'} and settings.get('iterations') == 1
                      and (run/'proposals/iteration_01.json').exists())
    if extending_pool:
        status('reusing saved best-of-n baselines, including saved errors')
        baseline_snapshot(run, source, baselines)
    elif settings.get("baseline_run"):
        status(f"importing baseline search results from {settings['baseline_run']}")
        import_baselines(config, run, settings["baseline_run"], split,
            make_adapter(source, config["benchmarks"][source]), baselines)
    elif independent and (run/'private/independent_sampling/iteration_01/baseline_manifest.json').exists():
        status('reusing fixed independent-sampling baselines, including saved errors')
        baseline_snapshot(run, source, baselines)
    else:
        for index, candidate in enumerate(baselines, 1):
            status(f"baseline {index}/{len(baselines)} candidate={candidate}")
            snapshot(candidate, config, run)
            run_evaluation(run, candidate, source, split["partitions"]["search"], "search")
    if settings.get('optimization_budget'):
        initial = [r for r in metrics_rows(run, source) if r['candidate'] in baselines]
        if len(initial) != len(baselines) or any(not r.get('cost_telemetry_complete') or not r.get('scores_complete') for r in initial):
            raise ValueError('Frozen-budget runs require complete baseline scores and usage')
    normalization = run/"normalization.search.json"
    if not normalization.exists():
        write(normalization, create_normalization_profile(metrics_rows(run, source)).to_dict())
    profile = load_normalization_profile(normalization)
    if mode == 'best_of_n' and settings.get('iterations') == 1:
        baseline_snapshot(run, source, baselines)
    def publish_search():
        rows = metrics_rows(run, source)
        budget = settings.get('optimization_budget')
        if budget:
            checkpoints = [read(p) for p in sorted((run/'private/budget_checkpoints').glob('*.json'))]
            eligible = [p for p in checkpoints if p.get('telemetry_complete') and
                        p.get('complete') and p['total_optimization_tokens'] <= budget['cap_tokens']]
            allowed = set(eligible[-1]['candidates'] if eligible else baselines)
            rows = [r for r in rows if r['candidate'] in allowed]
        frontier = pareto_frontier(rows)
        write(run/"frontier.search.json", frontier)
        report(run, source, metrics_rows(run, source), "search")
        return frontier
    def validate_frontier():
        frontier = publish_search()
        status(f"validation: {len(frontier)} search frontier candidates")
        for row in frontier:
            run_evaluation(run, row["candidate"], source, split["partitions"]["validation"], "validation")
        names = {row["candidate"] for row in frontier}
        validation_rows = [row for row in metrics_rows(run, source, "validation") if row["candidate"] in names]
        validation = pareto_frontier(validation_rows)
        write(run/"private/frontier.validation.json", validation)
        report(run, source, validation_rows, "validation")
        write(run/'private/validation_completion.json', dict(
            iterations=settings.get('iterations', 5),
            best_of_n_candidates=settings.get('best_of_n_candidates', 4),
            search_frontier_digest=digest(frontier)))
    publish_search()
    history_path = run/"progress.search.json"
    history = read(history_path) if history_path.exists() else []
    count = settings.get("candidates_per_iteration", 2)
    from safety_harness.budget import search_iterations
    for iteration in search_iterations(settings):
        done = run/"iterations"/f"{iteration:02d}.json"
        pool_extension = (mode in {'best_of_n', 'independent_best_of_n'} and settings.get('iterations') == 1
                          and done.exists() and read(done).get('proposed', 0) < settings.get('best_of_n_candidates', 4))
        if done.exists() and not pool_extension:
            status(f"iteration {iteration}/{settings.get('iterations', 5)} already complete")
            continue
        budget = settings.get('optimization_budget')
        if budget:
            from ..budget import admit_stage
            if not admit_stage(run, budget):
                from safety_harness.budget import ledger
                stopped = ledger(run)
                if not stopped['telemetry_complete']:
                    raise ValueError('Missing usage blocks search completion')
                write(run/'private/budget_stop.json', dict(next_iteration=iteration,
                    requested_iterations=settings.get('iterations', 5),
                    budget_sha256=digest(budget), ledger_sha256=digest(stopped)))
                status('frozen token budget cannot admit next atomic iteration')
                break
        status(f"iteration {iteration}/{settings.get('iterations', 5)} mode={mode}")
        rows = metrics_rows(run, source)
        if not pareto_frontier(rows):
            raise ValueError("No valid search frontier; inspect model, usage and scorer errors")
        amount = settings.get("best_of_n_candidates", 4) if mode in {"best_of_n", "independent_best_of_n"} else count
        guidance = ()
        if mode == "parent_pair":
            if count != 2:
                raise ValueError("parent_pair requires two candidates per iteration")
            schedule = tuple(settings.get("parent_schedule", ["exploitation"]*settings.get("iterations", 5)))
            guidance = select_paired_guidance(rows, profile, history, iteration=iteration,
                role=scheduled_role(schedule, iteration), seed=seed)
        elif mode in {"parent_only", "direction_only", "full", "parent_skill_screen"} and (mode != "parent_skill_screen" or settings.get("screen_guidance", True)):
            guidance = select_guidance(rows, profile, history, iteration=iteration, count=count, seed=seed)
        if mode == "parent_skill_screen":
            variants = settings.get("screen_candidates_per_slot", 3)
            if not settings.get("screen_guidance", True) and (count != 2 or variants != 3):
                raise ValueError("Unguided Screen requires two parents and six variants")
            guidance = tuple(replace(g, guidance_id=g.guidance_id+f"-variant-{v:02d}")
                             for g in guidance for v in range(variants))
            amount = count*variants
        payload = [g.to_dict() for g in guidance]
        if mode == "parent_only":
            payload = [{k:v for k,v in g.items() if k in {"guidance_id", "parent", "parent_metrics", "slot", "role"}} for g in payload]
        elif mode == "direction_only":
            payload = [{k:v for k,v in g.items() if k not in {"parent", "parent_metrics"}} for g in payload]
        proposal_path = run/"proposals"/f"iteration_{iteration:02d}.json"
        status(f"iteration {iteration}: {'loading saved proposals' if proposal_path.exists() else 'generating proposals'}")
        if independent:
            proposals = independent_proposals(config, run, amount, baselines, proposer)
        elif mode == 'best_of_n' and settings.get('iterations') == 1 and proposal_path.exists() and len(read(proposal_path)) < amount:
            proposals = extend_batch_proposals(config, run, amount, baselines, proposer)
        else:
            proposals = read(proposal_path) if proposal_path.exists() else proposer(config, run, iteration, amount, payload)
        if len(proposals) != amount:
            raise ValueError("Persisted proposal count mismatch")
        for i, proposal in enumerate(proposals):
            if guidance:
                proposal["target_metrics"] = list(guidance[i].target_metrics) if mode != "parent_only" else []
                proposal["preserve"] = guidance[i].preserve if mode != "parent_only" else {}
                proposal["parent"] = guidance[i].parent if mode != "direction_only" else None
        winners = proposals
        if mode == "parent_skill_screen":
            status(f"iteration {iteration}: pilot screening")
            ids = set(screen_case_ids(split["partitions"]["search"],
                count=min(settings.get("screen_cases", 15), len(split["partitions"]["search"])), seed=seed, iteration=iteration))
            pilot = [c for c in split["partitions"]["search"] if c["id"] in ids]
            winners = []
            records_all = []
            if not settings.get("screen_guidance", True):
                parents = unguided_parents(proposals, {row['candidate'] for row in rows})
                parent_rows = [run_evaluation(run, name, source, pilot, f"screen_{iteration:02d}") for name in parents]
                child_rows = [run_evaluation(run, p['name'], source, pilot, f"screen_{iteration:02d}") for p in proposals]
                hashes = {p['name']: digest((run/'candidates'/p['name']/'hooks.py').read_text()) for p in proposals}
                pair, records_all = select_joint_screen_pair(child_rows, parent_rows, profile=profile,
                    seed=seed, iteration=iteration, hashes=hashes)
                winners = [p for p in proposals if p['name'] in pair['candidates']]
                write(run/'private/screen_joint'/f"iteration_{iteration:02d}.json",
                      dict(parents=parents, pairs=records_all, selected=pair, evidence_status="provisional"))
                write(run/'screening'/f"iteration_{iteration:02d}.json",
                      [dict(candidate=p["name"], selected=p in winners, evidence_status="provisional") for p in proposals])
            for slot in (range(count) if settings.get("screen_guidance", True) else ()) :
                start = slot*variants
                g = guidance[start]
                parent = run_evaluation(run, g.parent, source, pilot, f"screen_{iteration:02d}")
                records = []
                for proposal in proposals[start:start+variants]:
                    child = run_evaluation(run, proposal["name"], source, pilot, f"screen_{iteration:02d}")
                    record = target_screen_record(child, parent, target_metrics=g.target_metrics,
                        preserve=g.preserve, profile=profile, seed=seed, iteration=iteration, slot=slot)
                    records.append(record)
                winner = select_screen_winner(records)
                winners.extend(p for p in proposals[start:start+variants] if p["name"] == winner["candidate"])
                for record in records:
                    record.update(slot=slot, parent=g.parent, target_metrics=list(g.target_metrics),
                                  selected=record["candidate"] == winner["candidate"], evidence_status="provisional")
                records_all.extend(records)
            # Screening evidence belongs to search, and is made available to future proposals.
            if settings.get("screen_guidance", True):
                write(run/"screening"/f"iteration_{iteration:02d}.json", records_all)
        pending = [p for p in winners if not (pool_extension and p['name'] in read(done).get('evaluated', []))]
        # Capture history before workers publish metrics; aggregate in proposal order.
        before = metrics_rows(run, source)
        limit = settings.get('candidate_concurrency', 1)
        if limit > 1:
            pending_names = {p['name'] for p in pending}
            before = [r for r in before if r['candidate'] not in pending_names]
        def evaluate_proposal(proposal):
            status(f"iteration {iteration}: full search evaluation candidate={proposal['name']}")
            return run_evaluation(run, proposal['name'], source, split['partitions']['search'], 'search')
        children = (map(evaluate_proposal, pending) if limit == 1 else
                    ordered_map(evaluate_proposal, pending, limit))
        for proposal, child in zip(pending, children):
            if child.get("scores_complete", True):
                record = progress_record(before, child, profile, iteration=iteration, proposal=proposal,
                    epsilon=settings.get("duplicate_epsilon", .02))
            else:
                record = dict(event="invalid_candidate", candidate=proposal["name"],
                    reason="Incomplete scoring", metrics=child)
            record.update(iteration=iteration, proposal=proposal)
            if not any(r.get("proposal", {}).get("name") == proposal["name"] for r in history):
                history.append(record)
                write(history_path, history)
            before = sorted([r for r in before if r["candidate"] != child["candidate"]] + [child],
                            key=lambda r: r["candidate"])
        publish_search()
        write(done, dict(iteration=iteration, evaluated=[p["name"] for p in winners], proposed=len(proposals)))
        if settings.get('optimization_budget'):
            from ..budget import ledger
            state = ledger(run)
            state.update(iteration=iteration, complete=True,
                         candidates=[r['candidate'] for r in metrics_rows(run, source)])
            from .pareto import frontier_quality
            state['search_hv'] = frontier_quality(metrics_rows(run, source), profile)
            write(run/'private/budget_checkpoints'/f'{iteration:02d}.json', state)
        status(f"iteration {iteration}: checkpoint saved")
    if settings.get("calibration_only", False):
        status("search-only calibration complete; heldout evaluation disabled")
        return publish_search()
    status("all search iterations complete; starting final validation")
    validate_frontier()
    status("complete; validation frontier saved. Freeze and test are separate commands.")
    return read(run/"private/frontier.validation.json")
