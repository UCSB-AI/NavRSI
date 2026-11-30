"""Check real train-row empty patch handling and v5 asset compatibility privately."""
import json
from pathlib import Path

from utility_harness.adapters.swebench_scoring import OfficialScorer

runtime = Path(__file__).resolve().parent / '.runtime'
rows = json.loads((runtime / 'private/search.json').read_text())
# Deterministic public metadata choice before any model outcome; never Verified.
row = min(rows, key=lambda r: r['instance_id'])
scorer = OfficialScorer(checkout=runtime / 'scorer', python=runtime / 'venv/bin/python',
    private_root=runtime / 'private/native-export-check', rows=[row],
    dataset_revision='e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6')
try:
    scorer.preflight()
    preflight = 'passed'
except ValueError as error:
    preflight = str(error)
empty = scorer.grade(row['instance_id'], '')
assert empty['resolved'] is False, empty
nonempty = scorer.grade(row['instance_id'], 'diff --git a/probe b/probe\n')
assert nonempty['resolved'] is None, nonempty
summary = dict(instance_id=row['instance_id'], source='official train',
    empty_patch_native_resolved=empty['resolved'], nonempty_patch=nonempty,
    preflight=preflight, acceptance='blocked on official v5 task assets')
(runtime.parent / 'native-export-check.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary))
