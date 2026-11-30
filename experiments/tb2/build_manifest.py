"""Public metadata only; run before any target-model outcomes (Python >=3.12)."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tomllib

# Input perception, rather than writing software that processes media as task data.
EXCLUDED = {
    'chess-best-move': 'Requires interpreting a supplied chess-board image.',
    'code-from-image': 'Requires reading pseudocode from a supplied image.',
    'extract-moves-from-video': 'Requires transcribing visible text from external video.',
    'path-tracing': 'Requires reconstructing a supplied reference image.',
    'video-processing': 'Requires inferring event timing from example video.',
}


def build(root, revision):
    records = {}
    for path in sorted(root.glob('*/task.toml')):
        data = tomllib.loads(path.read_text())
        metadata = data.get('metadata', {})
        category = metadata.get('category')
        if not category:
            raise ValueError(f'Missing public category: {path.parent.name}')
        records[path.parent.name] = dict(category=category,
            family=metadata.get('family'), task_toml_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            original_image=data['environment'].get('docker_image'))
    if not records or not set(EXCLUDED) <= records.keys():
        raise ValueError('Unexpected or incomplete official corpus')
    eligible = sorted(set(records) - set(EXCLUDED))
    # Connected components through category OR explicitly declared public family.
    groups = []
    for ident in eligible:
        row = records[ident]
        keys = {('category', row['category'])}
        if row['family']:
            keys.add(('family', row['family']))
        joined = [g for g in groups if g[0] & keys]
        groups = [g for g in groups if g not in joined]
        for old_keys, members in joined:
            keys |= old_keys
        groups.append((keys, [ident] + [i for _, members in joined for i in members]))
    groups.sort(key=lambda g: sorted(g[1]))
    random.Random(42).shuffle(groups)
    # Exact dynamic programming on attainable counts, preserving whole groups.
    states = {(0, 0): ()}
    for _, ids in groups:
        updated = {}
        for (s, v), assignment in states.items():
            for split in range(3):
                key = (s + (len(ids) if split == 0 else 0),
                       v + (len(ids) if split == 1 else 0))
                updated.setdefault(key, assignment + (split,))
        states = updated
    n = len(eligible)
    valid = [(counts, choice) for counts, choice in states.items()
             if counts[0] and counts[1] and n - sum(counts) > 0]
    if not valid:
        raise ValueError('At least three disconnected groups required')
    counts, assignment = min(valid, key=lambda item: (
        sum((actual - target * n) ** 2 for actual, target in zip(
            (*item[0], n - sum(item[0])), (.6, .2, .2))), item[1]))
    names = ('search', 'validation', 'test')
    splits = {name: [] for name in names}
    components = []
    for (keys, ids), split in zip(groups, assignment):
        splits[names[split]].extend(ids)
        components.append(dict(keys=sorted(keys), ids=sorted(ids), split=names[split]))
    splits = {key: sorted(ids) for key, ids in splits.items()}
    return dict(schema_version=1, benchmark='terminal-bench@2.0',
        report_protocol='custom_heldout_split_not_full_official_test',
        repository='https://github.com/laude-institute/terminal-bench-2', revision=revision,
        seed=42, grouping='connected public metadata.category OR metadata.family; tags are not families',
        selection='text instruction tasks; exclude required input perception; media-processing programming remains eligible',
        exclusions=EXCLUDED, counts={key: len(ids) for key, ids in splits.items()},
        ratios={key: len(ids)/n for key, ids in splits.items()}, splits=splits,
        groups=components, public_metadata=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('corpus', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    revision = subprocess.check_output(['git', '-C', str(args.corpus), 'rev-parse', 'HEAD'], text=True).strip()
    args.output.write_text(json.dumps(build(args.corpus, revision), indent=2, sort_keys=True) + '\n')
