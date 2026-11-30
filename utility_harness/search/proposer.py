"""Search-only staging; CLI filesystem isolation; manual proposals share validation."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from ..core.worker import audit, HookWorker
from ..core.landlock import restrict
from ..evaluation import NAME
from ..storage import digest, read, write, redact_text


def canonical_cli_usage(result):
    """Claude cache buckets are disjoint input; modelUsage duplicates are fallback."""
    from safety_harness.budget import canonical_usage
    record = dict(usage=result.get('usage') or {}, model_usage=result.get('modelUsage') or {},
                  usage_schema='anthropic_disjoint_cache')
    normalized = canonical_usage(record)
    output = (record['usage'].get('output_tokens') if record['usage'] else
              sum(m.get('outputTokens', 0) for m in record['model_usage'].values()))
    total = normalized['total_tokens']
    return dict(input_tokens=(total-output) if total is not None and output is not None else 0,
                output_tokens=output or 0, total_tokens=total, usage_missing=normalized['usage_missing'])


def permission_rules(stage, auth):
    # Claude's scoped file rules use // for absolute paths. Edit governs Write too.
    public = '/' + str(Path(stage).resolve())
    private = '/' + str(Path(auth).resolve())
    return [f'Read({public}/**)', f'Edit({public}/output/**)'], [
        f'Read({private}/**)', f'Edit({private}/**)']


def proposal_sources(directory, iteration, count):
    directory = Path(directory).resolve()
    metadata_path = directory/"proposals.json"
    if metadata_path.is_symlink() or not metadata_path.resolve().is_relative_to(directory):
        raise ValueError("Proposal metadata escapes output directory")
    metadata = read(metadata_path)
    if not isinstance(metadata, list) or len(metadata) != count:
        raise ValueError("Proposal count mismatch")
    sources = {}
    for row in metadata:
        name = row.get("name")
        if not isinstance(name, str) or not NAME.fullmatch(name) or not name.startswith(f"iter_{iteration:02d}_"):
            raise ValueError("Invalid proposal name")
        source = directory/(name+".py")
        if source.is_symlink() or not source.resolve().is_relative_to(directory):
            raise ValueError("Proposal source escapes output directory")
        sources[name] = source.read_text()
    if len(sources) != count:
        raise ValueError("Duplicate proposal names")
    return metadata, sources


def install_screen_skill(source, run):
    source = Path(source)
    if source.is_symlink() or not source.is_file():
        raise ValueError("SCREEN requires a regular strategy.md file")
    content = source.read_text()
    required = ("## Current assessment", "## Cumulative mechanisms",
                "## Engineering lessons", "## Update log")
    if not content.strip() or any(heading not in content for heading in required):
        raise ValueError("SCREEN skill is empty or missing required sections; read SCREEN_SKILL.md")
    destination = Path(run)/"strategy.search.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".md.tmp")
    temporary.write_text(content)
    temporary.replace(destination)


def candidate_checkpoint(run, iteration):
    tag = f'iteration_{iteration:02d}'
    saved = Path(run)/'private/proposer_artifacts'/tag
    attempts = Path(run)/'private/proposer_attempts'/tag
    # Old releases had no completion marker. New failed attempts must never be recovered.
    return (saved/'proposals.json').exists() and ((saved/'complete.json').exists() or not attempts.exists())


def propose(config, run, iteration, count, guidance):
    if config['search']['mode'] != 'parent_skill_screen':
        return propose_phase(config, run, iteration, count, guidance)
    if not config['search'].get('screen_skill', True):
        return propose_phase(config, run, iteration, count, guidance, phase='candidates')
    settings = config['search'].get('proposer', {})
    backend = settings.get('backend', 'claude_cli')
    saved = Path(run)/'private/proposer_artifacts'/f'iteration_{iteration:02d}'
    if backend in {'claude_cli', 'saved_artifacts'} and candidate_checkpoint(run, iteration):
        # Includes legacy combined outputs. Restore skill before recovering candidates.
        skill = Path(run)/'private/proposer_artifacts'/f'iteration_{iteration:02d}_skill'
        install_screen_skill(skill/'strategy.md' if (skill/'complete.json').exists() else saved/'strategy.md', run)
    else:
        print(f"[screen] iteration {iteration}: stage 1/2 update skill", file=sys.stderr, flush=True)
        propose_phase(config, run, iteration, count, guidance, phase='skill')
    print(f"[screen] iteration {iteration}: stage 2/2 generate candidates (independent session)", file=sys.stderr, flush=True)
    return propose_phase(config, run, iteration, count, guidance, phase='candidates')


def propose_phase(config, run, iteration, count, guidance, *, phase=None):
    independent = config['search']['mode'] == 'independent_best_of_n'
    screen = config['search']['mode'] == 'parent_skill_screen'
    skill_enabled = not screen or config['search'].get('screen_skill', True)
    guided = not screen or config['search'].get('screen_guidance', True)
    if not guided and guidance:
        raise ValueError('Unguided Screen cannot receive guidance')
    settings = config["search"].get("proposer", {})
    backend = settings.get("backend", "claude_cli")
    saved = Path(run)/"private/proposer_artifacts"/f"iteration_{iteration:02d}"
    tag = f"iteration_{iteration:02d}" + ("_skill" if phase == "skill" else "")
    if phase == 'skill':
        saved = Path(run)/'private/proposer_artifacts'/tag
        if backend in {'claude_cli', 'saved_artifacts'} and (saved/'complete.json').exists():
            install_screen_skill(saved/'strategy.md', run)
            return
        if backend == 'saved_artifacts':
            raise ValueError('No completed SCREEN skill checkpoint')
        if backend == 'manual':
            install_screen_skill(Path(settings['proposal_dir'])/f'iteration_{iteration:02d}'/'strategy.md', run)
            return
    if phase != 'skill' and backend == "claude_cli" and candidate_checkpoint(run, iteration):
        # Recover a completed generation without paying for another model call.
        metadata, sources = proposal_sources(saved, iteration, count)
        backend = "saved_artifacts"
    if backend == "saved_artifacts":
        if not candidate_checkpoint(run, iteration):
            raise ValueError("No completed SCREEN candidate checkpoint")
        metadata, sources = proposal_sources(saved, iteration, count)
    elif backend == "manual":
        directory = Path(settings["proposal_dir"])/f"iteration_{iteration:02d}"
        metadata, sources = proposal_sources(directory, iteration, count)
    elif backend == "claude_cli":
        with tempfile.TemporaryDirectory(prefix="utility_proposer_") as tmp:
            stage = Path(tmp)/"public"
            stage.mkdir()
            auth = Path(tmp)/"cli_runtime"
            auth.mkdir()
            (auth/"claude").mkdir()
            (auth/"empty_plugins").mkdir()
            (stage/"output").mkdir()
            (stage/"tmp").mkdir()
            history = stage/"history"
            history.mkdir()
            source = config["experiment"]["source"]
            for candidate in (Path(run)/"candidates").glob("*"):
                metrics = candidate/source/"metrics.search.json"
                if metrics.exists():
                    dest = history/candidate.name
                    dest.mkdir()
                    shutil.copy2(candidate/"hooks.py", dest/"hooks.py")
                    shutil.copy2(metrics, dest/"metrics.search.json")
                    index = candidate/source/"index.search.json"
                    if index.exists():
                        shutil.copy2(index, dest/"rollouts.index.json")
                    traces = candidate/source/"rollouts/search"
                    if traces.exists():
                        shutil.copytree(traces, dest/"rollouts")
            package = Path(__file__).parents[1]
            shutil.copy2(package/"core/contracts.py", stage/"contracts.py")
            shutil.copy2(package/"docs/HOOKS.md", stage/"HOOKS.md")
            if screen and guided:
                shutil.copy2(package/"docs/PARENT_SKILL_SCREEN.md", stage/"SCREENING.md")
            strategy = Path(run)/"strategy.search.md"
            if strategy.exists() and not independent and skill_enabled:
                shutil.copy2(strategy, stage/"strategy.search.md")
            screening = Path(run)/"screening"
            if screening.exists() and not independent and guided:
                shutil.copytree(screening, stage/"screening")
            # Pilot evidence is search evidence, even for variants rejected before full evaluation.
            for directory in ([] if independent else (Path(run)/"private/candidates").glob("*")):
                for pilot in (directory/source/"rollouts").glob("screen_*"):
                    dest = history/"pilot"/directory.name/pilot.name
                    shutil.copytree(pilot, dest)
                    index = directory/source/("index."+pilot.name+".json")
                    if index.exists():
                        shutil.copy2(index, dest.parent/(pilot.name+".index.json"))
                dest = history/"pilot"/directory.name
                original = Path(run)/"candidates"/directory.name/"hooks.py"
                if dest.exists() and original.exists():
                    shutil.copy2(original, dest/"hooks.py")
            if phase and skill_enabled and guided:
                shutil.copy2(package/'docs/SCREEN_SKILL.md', stage/'SCREEN_SKILL.md')
                for name in ('normalization.search.json', 'progress.search.json'):
                    if (Path(run)/name).exists():
                        shutil.copy2(Path(run)/name, stage/name)
            if guided:
                write(stage/"guidance.json", guidance)
            prompt = f"""Optimize agent hooks for utility, total tokens and requested tool calls, iteration {iteration}, mode {config['search']['mode']}.
Read HOOKS.md, contracts.py, guidance.json and search-only history. Generate exactly {count}
new single-file Python hook candidates in output/. Candidate names must start iter_{iteration:02d}_ .
Use rollouts.index.json (files under rollouts/) and pilot *.index.json (files under
the matching pilot directory) to locate cases by scores, errors, cost and case_id.
Read the relevant trajectory files; their hash filenames are listed in each index.
Write output/proposals.json as a JSON list with name, parent, hypothesis, mechanism,
changed_components, predicted_delta and falsification for each candidate. Each row corresponds
in order to one guidance entry when guidance exists. Only output/ may be modified.
No benchmark-specific IDs, task literals, direct file access, model clients, or network.
Only json/math/re and utility_harness.core.contracts imports. Use context['model'].complete
for auxiliary calls to the frozen model. Only supplied search evidence may guide changes.
Do not import hashlib, collections, typing, os or pathlib. Use deterministic json.dumps
strings as dictionary keys when deduplicating calls; no hashing library is needed.
All accessed attributes must be public: name helper methods compute_signature, not
_compute_signature, and use self.compute_signature(...). Do not access attributes
starting with an underscore, including your own helper methods or state fields.
In parent_skill_screen mode, diagnose the selected parent's utility/cost failures
and read SCREENING.md for the current winner ranking and invalid-variant handling
before proposing variants, and write output/strategy.md with reusable mechanisms,
falsifiable hypotheses, and limitations from supplied search/pilot evidence. Read prior
strategy.search.md if present. Pilot results are provisional, not full-search evidence.
"""
            if phase and skill_enabled and guided:
                prompt = prompt[:prompt.index("In parent_skill_screen mode,")]
                rules = (package/'docs/SCREEN_SKILL.md').read_text()
                prompt += "\n" + rules
                if phase == 'skill':
                    prompt = (f"SCREEN stage 1/2, iteration {iteration}: update cumulative skill only. "
                              "Read contracts.py, HOOKS.md, SCREENING.md, guidance.json, old strategy.search.md "
                              "if present, normalization.search.json and progress.search.json if present, "
                              "and historical search/pilot indexes, relevant trajectories and code. "
                              "Output only output/strategy.md, a complete cumulative replacement. "
                              "Do not generate candidate files or proposals.json.\n" + rules)
                else:
                    prompt += ("\nSCREEN stage 2/2: read strategy.search.md, the completed skill from stage 1. "
                               "Generate candidates and proposals.json only. Do not update or output strategy.md. "
                               "This is a fresh session; stage 1 conversation is not supplied.\n")
            if screen and (not guided or not skill_enabled):
                prompt = prompt[:prompt.index("In parent_skill_screen mode,") ] if "In parent_skill_screen mode," in prompt else prompt
                prompt = (f"SCREEN iteration {iteration}. Read contracts.py, HOOKS.md and raw history. "
                          f"Generate exactly {count} candidates named iter_{iteration:02d}_*.py and output/proposals.json "
                          "with name, parent, hypothesis and mechanism. Only output/ may be modified. "
                          "Candidate code must obey HOOKS.md and contracts.py. No task-specific literals. "
                          "Pilot evidence is provisional. ")
                if guided:
                    prompt += "Read guidance.json; each proposal corresponds in order to its entry. "
                else:
                    prompt += "Choose two distinct parents from full-search history and generate three variants per parent. "
                if skill_enabled:
                    rules = (package/'docs/SCREEN_SKILL.md').read_text().replace(
                        'Use the objectives in guidance.json;', 'Use the raw quality and cost metrics;').replace(
                        'A pilot winner is not proof of improvement. Negative target improvement may still win.',
                        'Pilot results are not proof of improvement.')
                    (stage/'SCREEN_SKILL.md').write_text(rules)
                    if phase == 'skill':
                        prompt = ("SCREEN stage 1/2: read raw history and prior strategy.search.md if present. "
                                  "Update cumulative skill only; output only output/strategy.md. " + rules)
                    else:
                        prompt += "Read strategy.search.md. Generate candidates only; never output strategy.md."
                else:
                    prompt += "Generate candidates only; never read or write a strategy."
            if independent:
                prompt += "\nThis is one independent proposal from fixed baseline evidence. Generate exactly one candidate. No other generated candidates, evaluations, or strategy updates are supplied. Do not update a shared strategy.\n"
            before = {str(p.relative_to(stage)): digest(p.read_text()) for p in stage.rglob("*") if p.is_file()}
            from safety_harness.optimizer import environment
            env = environment(os.environ, settings)
            if settings.get("proxy_url"):
                from urllib.parse import urlsplit
                proxy = settings["proxy_url"]
                parsed = urlsplit(proxy)
                if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                    raise ValueError("proposer.proxy_url must be an HTTP(S) proxy URL")
                for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
                    env[key] = proxy
                for key in ("NO_PROXY", "no_proxy"):
                    env[key] = "localhost,127.0.0.1,::1"
                for key in ("ALL_PROXY", "all_proxy"):
                    env.pop(key, None)
            models = [config["base_model"]]
            models += [j for b in config["benchmarks"].values() for j in b.get("judges", {}).values()]
            for model in models:
                for key in ("api_key_env", "base_url_env"):
                    if model.get(key):
                        env.pop(model[key], None)
            for name in ('PURELY_MAIL_API_KEY', 'PURELY_MAIL_DOMAIN'):
                env.pop(name, None)
            env["TMPDIR"] = str(stage/"tmp")
            home = Path.home()
            original_auth = Path(os.environ.get("CLAUDE_CONFIG_DIR", str(home/".claude")))
            credentials = original_auth/".credentials.json"
            if credentials.is_file():
                shutil.copy2(credentials, auth/"claude/.credentials.json")
            original_global = Path(str(original_auth)+".json")
            if original_global.is_file():
                shutil.copy2(original_global, auth/"claude.json")
            env["CLAUDE_CONFIG_DIR"] = str(auth/"claude")
            executable = shutil.which("claude")
            if not executable:
                raise ValueError("claude CLI unavailable; configure manual proposer")
            runtime = list(settings.get("runtime_read_roots", ["/usr", "/lib", "/lib64", "/bin", "/etc", "/dev", "/proc/self",
                str(home/".local"), str(home/".config")]))
            # systemd-resolved often places the /etc/resolv.conf symlink target
            # under /run, outside the /etc allowance. Grant only that DNS file.
            resolver = Path("/etc/resolv.conf")
            if resolver.exists():
                runtime.append(str(resolver.resolve()))
            forbidden_roots = [Path(__file__).resolve().parents[2], Path(run).resolve(),
                *benchmark_private_roots(config["benchmarks"])]
            for allowed in runtime:
                root = Path(allowed).resolve()
                if any(root == private or root in private.parents or private in root.parents for private in forbidden_roots):
                    raise ValueError("Proposer runtime path overlaps project/benchmark/private data")
            # Stage is readonly; only output and scratch dirs receive write rights.
            def sandbox():
                restrict([*runtime, str(stage)], [str(stage/"output"), str(stage/"tmp"), str(auth)])
            allowed, denied = permission_rules(stage, auth)
            command = [executable, "-p", prompt, "--output-format", "json", "--model", settings.get("model", "claude-opus-5-5"),
                "--setting-sources", "", "--permission-mode", "dontAsk", "--no-session-persistence",
                "--plugin-dir", str(auth/"empty_plugins"), "--tools", "Read,Edit,Glob,Grep", "--strict-mcp-config", "--disable-slash-commands",
                "--allowedTools", *allowed,
                "--disallowedTools", *denied]
            if settings.get("effort"):
                command += ["--effort", settings["effort"]]
            if settings.get('max_budget_usd') is not None:
                if float(settings['max_budget_usd']) <= 0:
                    raise ValueError('proposer.max_budget_usd must be positive')
                command += ['--max-budget-usd', str(settings['max_budget_usd'])]
            if phase:
                write(Path(run)/'private/proposer_inputs'/f'{tag}.json',
                      dict(stage=phase, prompt=prompt, inputs=before))
            try:
                completed = subprocess.run(command, cwd=stage, env=env, preexec_fn=sandbox,
                    capture_output=True, text=True, timeout=settings.get("timeout_seconds", 2400))
            except subprocess.TimeoutExpired as error:
                def decoded(value):
                    return value.decode(errors='replace') if isinstance(value, bytes) else (value or '')
                completed = subprocess.CompletedProcess(command, 124, decoded(error.stdout),
                    decoded(error.stderr) + "\nClaude CLI timeout; usage may be incomplete")
            attempts = Path(run)/"private/proposer_attempts"/tag
            attempt = max((int(p.stem) for p in attempts.glob('*.json')), default=0) + 1
            write(Path(run)/"private/proposer_attempt_logs"/tag/f"{attempt:04d}.json", dict(exit_code=completed.returncode,
                  stdout=redact_text(completed.stdout, config), stderr=redact_text(completed.stderr, config)))
            log = Path(run)/"private/proposer_logs"/f"{tag}.json"
            write(log, dict(exit_code=completed.returncode, stdout=redact_text(completed.stdout,config), stderr=redact_text(completed.stderr,config)))
            try:
                result = json.loads(completed.stdout)
            except ValueError:
                result = {}
            write(attempts/f"{attempt:04d}.json", dict(exit_code=completed.returncode,
                  usage=result.get("usage", {}), model_usage=result.get("modelUsage", {}),
                  canonical=canonical_cli_usage(result), total_cost_usd=result.get("total_cost_usd")))
            write(Path(run)/"private/proposer_usage"/f"{tag}.json",
                  dict(usage=result.get("usage", {}), model_usage=result.get("modelUsage", {}),
                       total_cost_usd=result.get("total_cost_usd")))
            from safety_harness.budget import record_event
            record_event(run, phase='proposal', role=phase or 'proposal', iteration=iteration,
                         usage={} if completed.returncode == 124 else dict(usage=result.get('usage', {}), model_usage=result.get('modelUsage', {}), usage_schema='anthropic_disjoint_cache'),
                         event_id=str(Path(run).resolve())+f':{tag}:{attempt}')
            # Preserve produced files even on malformed output, before temp cleanup.
            artifacts = Path(run)/"private/proposer_artifacts"/tag
            shutil.copytree(stage/"output", artifacts, dirs_exist_ok=True)
            if completed.returncode or result.get("is_error"):
                detail = redact_text(str(result.get("result", completed.stderr))[:1500], config)
                raise RuntimeError(f"Proposer API/CLI failed: {detail}; log: {log}")
            for name, checksum in before.items():
                if not (stage/name).exists() or digest((stage/name).read_text()) != checksum:
                    raise ValueError("Proposer changed readonly input")
            if phase == 'skill':
                if set(p.name for p in (stage/'output').iterdir()) != {'strategy.md'}:
                    raise ValueError("Skill stage must output only strategy.md")
                install_screen_skill(stage/'output/strategy.md', run)
                write(artifacts/'complete.json', {'stage': 'skill', 'iteration': iteration})
                return
            if phase == 'candidates':
                if (stage/'output/strategy.md').exists():
                    raise ValueError("Candidate stage must not update skill")
                if skill_enabled:
                    shutil.copy2(stage/'strategy.search.md', artifacts/'strategy.md')
            strategy_output = stage/"output/strategy.md"
            if strategy_output.exists() and skill_enabled:
                if strategy_output.is_symlink() or not strategy_output.resolve().is_relative_to(stage/"output"):
                    raise ValueError("Strategy output escapes output directory")
                (Path(run)/"strategy.search.md").write_text(strategy_output.read_text())
            if not (stage/"output/proposals.json").exists():
                denied_tools = [d.get("tool_name") for d in result.get("permission_denials", [])]
                raise RuntimeError(f"Proposer produced no proposals.json; denied tools={denied_tools}; "
                    f"result={redact_text(str(result.get('result', ''))[:1000], config)}; log: {log}")
            metadata, sources = proposal_sources(stage/"output", iteration, count)
    else:
        raise ValueError("Unknown proposer backend")
    if len(metadata) != count or len(sources) != count:
        raise ValueError("Proposal count mismatch")
    failures = []
    for name, content in sources.items():
        try:
            audit(content)
        except (ValueError, SyntaxError) as error:
            failures.append(dict(candidate=name, error=str(error)))
    if failures:
        path = Path(run)/"private/proposer_validation"/f"iteration_{iteration:02d}.json"
        write(path, failures)
        raise ValueError(f"Proposal audit failed: {failures}; saved files: {saved}; diagnostics: {path}")
    for name, content in sources.items():
        dest = Path(run)/"candidates"/name/"hooks.py"
        if dest.exists() and dest.read_text() != content:
            raise ValueError(f"Run-local candidate already exists with different code: {name}")
    for index, row in enumerate(metadata):
        name = row["name"]
        if not NAME.fullmatch(name) or not name.startswith(f"iter_{iteration:02d}_"):
            raise ValueError("Invalid proposal name")
        if guidance:
            row["guidance"] = guidance[index]
            row["parent"] = guidance[index].get("parent")
            row["target_metrics"] = guidance[index].get("target_metrics", [])
            row["preserve"] = guidance[index].get("preserve", {})
        dest = Path(run)/"candidates"/name/"hooks.py"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(sources[name])
        with HookWorker(dest, config.get('candidate_defaults', {}), timeout=15):
            pass
    write(Path(run)/"proposals"/f"iteration_{iteration:02d}.json", metadata)
    if backend in {"claude_cli", "saved_artifacts"}:
        write(saved/"complete.json", dict(stage="candidates", iteration=iteration))
    return metadata


def benchmark_private_roots(value):
    """Protect all absolute benchmark paths, including nested SWE assets."""
    roots = set()
    def visit(item):
        if isinstance(item, dict):
            for child in item.values():
                visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        elif isinstance(item, str) and Path(item).is_absolute():
            roots.add(Path(item).resolve())
    visit(value)
    return sorted(roots)
