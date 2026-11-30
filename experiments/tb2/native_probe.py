"""Real official environments/verifiers with an empty state; no model acceptance."""
import argparse
import json
import os
from pathlib import Path
import uuid
from utility_harness.adapters.tb2 import TB2Adapter
from utility_harness.storage import write

ROOT = Path(__file__).resolve().parent


def run(output):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run only inside a Slurm allocation')
    output.mkdir(parents=True, exist_ok=False)
    ids = json.loads((ROOT / 'acceptance_cases.json').read_text())['case_ids']
    split = json.loads((ROOT / 'split_manifest.json').read_text())
    assert set(ids) <= set(split['splits']['search'])
    images = json.loads((ROOT / 'image_manifest.json').read_text())['tasks']
    adapter = TB2Adapter(dict(tasks_root=str(ROOT / '.corpus'), case_ids=ids,
        pinned_images={i: images[i]['image'] for i in ids}, require_image_pins=True))
    summary = {}
    for case in adapter.cases():
        ident = case['id']
        resource = 'tb2-native-probe-' + uuid.uuid4().hex[:12]
        episode = adapter.open(case, output / ident, resource)
        try:
            observation = episode.execute('terminal_exec', {'command': 'pwd; test ! -e /tests'})
            assert observation['exit_code'] == 0
            score = episode.score({})
            summary[ident] = dict(score=score, probe='empty_state_no_model')
        finally:
            episode.close()
        summary[ident]['cleanup_confirmed'] = True
        write(output / 'summary.json', summary)
        print(json.dumps({ident: summary[ident]}), flush=True)
        if score.get('scoring_error'):
            raise RuntimeError('Native verifier probe incomplete; inspect private evidence')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output.resolve())
