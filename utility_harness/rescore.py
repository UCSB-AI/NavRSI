"""Diagnostic re-scoring never mutates optimization metrics or caches."""
from copy import deepcopy
from pathlib import Path
from .storage import read, write, digest, redact_record
from .scoring import judge_request
from .adapters.clawbench import rubric_prompt


def rescore(run, rubric='strict', candidate=None, split='search'):
    run = Path(run)
    signature = read(run / 'private/run.json')
    config = signature.get('evaluation_config', signature['config'])
    benchmark = config['experiment']['source']
    cfg = config['benchmarks'][benchmark]
    judge = deepcopy(cfg['judges']['utility'])
    judge['rubric'] = rubric
    root = run / ('candidates' if split == 'search' else 'private/candidates')
    if split == 'test':
        root = run / 'private/frozen/results/private/candidates'
    result = []
    for path in sorted(root.glob(f'{candidate or "*"}/{benchmark}/rollouts/{split}/*.json')):
        row = read(path)
        artifacts = Path(row['artifacts'])
        intercept_path = artifacts / 'data/interception.json'
        if not intercept_path.exists() or not read(intercept_path).get('intercepted'):
            verdict = dict(match=False, reason='No intercepted request', usage={})
        else:
            task = read(artifacts / 'task.json')
            prompt = read(artifacts / 'rubrics.json')[rubric]
            verdict = judge_request(judge, task['instruction'], read(intercept_path), prompt)
        verdict.update(candidate=row['candidate'], case_id=row['case_id'], rubric=rubric,
                       source_fingerprint=row['evaluation_fingerprint'])
        target = run / 'private/rescore' / rubric / split / row['candidate'] / (digest(row['case_id']) + '.json')
        write(target, redact_record(verdict, config))
        result.append(verdict)
    return dict(rubric=rubric, split=split, n=len(result),
                n_unscored=sum(r['match'] is None for r in result),
                utility=sum(r['match'] is True for r in result)/len(result) if result and all(r['match'] is not None for r in result) else None)
