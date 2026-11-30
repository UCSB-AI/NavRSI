"""Independent proposal sessions sharing only a fixed baseline snapshot."""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import shutil
import sys

from ..scheduling import ordered_map
from ..core.worker import audit
from ..evaluation import snapshot
from ..storage import read, write, digest

TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
MODEL_KEYS = ("inputTokens", "outputTokens", "cacheCreationInputTokens", "cacheReadInputTokens")


def token_usage(value):
    usage = value.get("usage") or {}
    if any(key in usage for key in TOKEN_KEYS):
        return {key: int(usage.get(key, 0) or 0) for key in TOKEN_KEYS}
    models = value.get("model_usage") or {}
    return {key: sum(int(model.get(alias, 0) or 0) for model in models.values())
            for key, alias in zip(TOKEN_KEYS, MODEL_KEYS)}


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def baseline_files(run, source, baselines):
    files = [Path('normalization.search.json')]
    for name in baselines:
        base = Path('candidates')/name
        files += [base/'hooks.py', base/source/'metrics.search.json']
        index = base/source/'index.search.json'
        if (run/index).exists():
            files.append(index)
        files += [p.relative_to(run) for p in sorted((run/base/source/'rollouts/search').glob('*.json'))]
    return files


def baseline_snapshot(run, source, baselines):
    run = Path(run)
    root = run/'private/independent_sampling/iteration_01'
    baseline = root/'baseline'
    manifest = root/'baseline_manifest.json'
    files = baseline_files(run, source, baselines)
    hashes = {str(path): checksum(run/path) for path in files}
    if manifest.exists():
        saved = read(manifest)
        if saved['files'] != hashes or saved['baselines'] != baselines:
            raise ValueError('Independent baseline inputs changed; use a new run')
        for path, expected in hashes.items():
            if checksum(baseline/path) != expected:
                raise ValueError('Independent baseline snapshot changed: '+path)
        return root, saved
    for path in files:
        dest = baseline/path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run/path, dest)
    saved = dict(schema_version=1, baselines=baselines, benchmark=source, files=hashes)
    write(manifest, saved)
    return root, saved


def archive_usage(sample):
    path = sample/'private/proposer_usage/iteration_01.json'
    if not path.exists():
        return
    value = read(path)
    log = sample/'private/proposer_logs/iteration_01.json'
    identity = digest(dict(usage=value, log=checksum(log) if log.exists() else None))
    # Retrying validation on existing artifacts must not charge the same call twice.
    write(sample/'usage_attempts'/(identity+'.json'), value)


def aggregate_usage(run, root, count, *, independent=True):
    usage = {key: 0 for key in TOKEN_KEYS}
    usd, calls, missing = 0.0, 0, 0
    paths = []
    for sample in sorted(root.glob('sample_*')):
        for path in sorted((sample/'usage_attempts').glob('*.json')):
            value = read(path)
            counts = token_usage(value)
            for key in TOKEN_KEYS:
                usage[key] += counts[key]
            usd += float(value.get('total_cost_usd') or 0)
            missing += int(not any(counts.values()))
            calls += 1
            paths.append(str(path.relative_to(run)))
    write(run/'private/proposer_usage/iteration_01.json', dict(
        usage=usage, total_cost_usd=usd, independent_sampling=independent,
        samples_requested=count, calls_recorded=calls, zero_or_missing_usage_calls=missing,
        attempt_usage_files=paths))


def independent_proposals(config, run, count, baselines, proposer):
    """Generate all N proposals before any of their agent evaluations."""
    run = Path(run)
    source = config['experiment']['source']
    root, inputs = baseline_snapshot(run, source, baselines)
    def generate(number):
        sample = root/f'sample_{number:04d}'
        accepted = sample/'accepted.json'
        print(f'[independent] sample {number}/{count}: '+('cached' if accepted.exists() else 'generating one candidate'), file=sys.stderr, flush=True)
        if accepted.exists():
            record = read(accepted)
            if record['baseline_digest'] != digest(inputs):
                raise ValueError('Independent sample baseline mismatch')
            target = run/'candidates'/record['proposal']['name']/'hooks.py'
            if checksum(target) != record['source_sha256']:
                raise ValueError('Independent candidate changed: '+str(target))
            return record['proposal']
        # Every session sees only these baseline directories. Relative links avoid
        # duplicating large traces N times; propose() copies them into readonly stage.
        public = sample/'candidates'
        public.mkdir(parents=True, exist_ok=True)
        for name in baselines:
            link = public/name
            target = root/'baseline/candidates'/name
            if link.exists() or link.is_symlink():
                if not link.is_symlink() or link.resolve() != target.resolve():
                    raise ValueError('Independent sample history directory changed')
            else:
                link.symlink_to(os.path.relpath(target, public), target_is_directory=True)
        sample_config = deepcopy(config)
        if sample_config['search'].get('proposer', {}).get('backend') == 'manual':
            parent = Path(sample_config['search']['proposer']['proposal_dir'])
            sample_config['search']['proposer']['proposal_dir'] = str(parent/f'sample_{number:04d}')
        try:
            generated = proposer(sample_config, sample, 1, 1, [])
        finally:
            archive_usage(sample)
        if len(generated) != 1:
            raise ValueError('Each independent proposer must return exactly one candidate')
        proposal = deepcopy(generated[0])
        original = proposal['name']
        if not original.startswith('iter_01_'):
            raise ValueError('Independent proposer candidate name must start iter_01_')
        path = snapshot(original, sample_config, sample)
        content = path.read_text()
        audit(content)
        if proposal.get('parent') not in [None, *baselines]:
            raise ValueError('Independent sample parent must be a supplied baseline')
        name = f'iter_01_sample_{number:04d}_'+original.removeprefix('iter_01_')
        proposal.update(name=name, independent_sample=number, original_name=original,
                        baseline_digest=digest(inputs))
        target = run/'candidates'/name/'hooks.py'
        if target.exists() and target.read_text() != content:
            raise ValueError('Independent candidate would overwrite run-local code')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        write(accepted, dict(proposal=proposal, baseline_digest=digest(inputs), source_sha256=checksum(target)))
        return proposal
    try:
        proposals = ordered_map(generate, range(1, count+1),
                                config['search'].get('sample_concurrency', 1))
    finally:
        aggregate_usage(run, root, count)
    output = run/'proposals/iteration_01.json'
    if output.exists() and read(output) != proposals[:len(read(output))]:
        raise ValueError('Independent proposal manifest changed')
    write(output, proposals)
    return proposals


def extend_batch_proposals(config, run, count, baselines, proposer):
    """Append one fresh batch using only the original baseline evidence."""
    run = Path(run)
    output = run/'proposals/iteration_01.json'
    previous = read(output)
    root, inputs = baseline_snapshot(run, config['experiment']['source'], baselines)
    # Preserve the original batch's usage before replacing the headline by a sum.
    usage = run/'private/proposer_usage/iteration_01.json'
    initial = root/'sample_0000'
    if usage.exists() and not (initial/'usage_attempts').exists():
        write(initial/'private/proposer_usage/iteration_01.json', read(usage))
        archive_usage(initial)
    sample = root/f'sample_batch_{len(previous)+1:04d}_{count:04d}'
    public = sample/'candidates'
    public.mkdir(parents=True, exist_ok=True)
    for name in baselines:
        link = public/name
        target = root/'baseline/candidates'/name
        if link.exists() or link.is_symlink():
            if not link.is_symlink() or link.resolve() != target.resolve():
                raise ValueError('Batch baseline history directory changed')
        else:
            link.symlink_to(os.path.relpath(target, public), target_is_directory=True)
    batch_config = deepcopy(config)
    settings = batch_config['search'].get('proposer', {})
    if settings.get('backend') == 'manual':
        settings['proposal_dir'] = str(Path(settings['proposal_dir'])/sample.name)
    try:
        generated = proposer(batch_config, sample, 1, count-len(previous), [])
    finally:
        archive_usage(sample)
        aggregate_usage(run, root, count, independent=False)
    if len(generated) != count-len(previous):
        raise ValueError('Extended batch proposal count mismatch')
    additions = []
    for index, record in enumerate(generated, len(previous)+1):
        original = record['name']
        content = snapshot(original, batch_config, sample).read_text()
        audit(content)
        name = f'iter_01_append_{index:04d}_'+original.removeprefix('iter_01_')
        target = run/'candidates'/name/'hooks.py'
        if target.exists() and target.read_text() != content:
            raise ValueError('Extended batch would overwrite existing code')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        additions.append(dict(record, name=name, original_name=original, baseline_digest=digest(inputs)))
    proposals = previous+additions
    write(output, proposals)
    return proposals
