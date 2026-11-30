"""Lazy trusted factories; importing the framework never requires native runtimes."""
import json
from pathlib import Path


def swebench_factory(config):
    if 'sources' in config:
        from .swebench import multi_source_from_config
        return multi_source_from_config(config)
    from .swebench import SWEBenchAdapter
    from .swebench_scoring import OfficialScorer

    private = config['scorer']
    scorer = OfficialScorer(
        checkout=private['checkout'], python=private['python'],
        private_root=private['private_root'],
        rows=json.loads(Path(private['tasks_path']).read_text()),
        dataset_revision=config['dataset_revision'],
        timeout=private.get('timeout', 1800), profile=private.get('profile', 'official-v5'))
    return SWEBenchAdapter(
        config, rows=json.loads(Path(config['public_tasks_path']).read_text()), scorer=scorer)
