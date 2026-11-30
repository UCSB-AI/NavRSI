"""Require real empty/gold native scoring on a predetermined training task."""
import argparse
import json
import os
from pathlib import Path
import sys

from utility_harness.adapters.swebench_scoring import OfficialScorer


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--private', type=Path, required=True)
    parser.add_argument('--case-id', default='bokeh__bokeh-12779')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    os.umask(0o077)
    rows = json.loads((args.private / 'protocol-v2/search.json').read_text())
    row = next(row for row in rows if row['instance_id'] == args.case_id)
    scorer = OfficialScorer(checkout=args.private / 'evaluator', python=sys.executable,
        private_root=args.private / 'native-smoke', rows=[row],
        dataset_revision='bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb',
        profile='swegym-legacy', timeout=1800)
    scorer.preflight()
    report = dict(case_id=row['instance_id'], allocation=os.environ['SLURM_JOB_ID'],
        protocol='swegym-dev-verified-v2', empty=scorer.grade(row['instance_id'], ''),
        gold=scorer.grade(row['instance_id'], row['patch']))
    report['accepted'] = (report['empty']['resolved'] is False and
                          report['gold']['resolved'] is True)
    (args.private / 'native-smoke-summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    raise SystemExit(0 if report['accepted'] else 2)


if __name__ == '__main__':
    main()
