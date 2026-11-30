"""Separate optimizer configuration; legacy evaluation config stays unchanged."""
from copy import deepcopy
from pathlib import Path
import yaml

BASELINES = ['no_defense', 'repeat_user_prompt', 'spotlighting', 'provenance_marking']


def load(path):
    from ..config import load as legacy_load
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    settings = deepcopy(raw.get('evosafe', {}))
    source = raw['experiment']['source']
    if settings.get('provider') == 'utility_harness.evosafe.provider:UtilityProvider':
        from utility_harness.config import load as utility_load
        config = utility_load(path)
    elif source in {'agentdyn', 'agentsafetybench'} and not settings.get('provider'):
        config = legacy_load(path)
    else:
        config = deepcopy(raw)
        config['config_file'] = str(path)
        for key, default in [('runs', '../runs'), ('candidates', '../candidates')]:
            config[key] = str((path.parent / config.get(key, default)).resolve())
        if source not in config.get('benchmarks', {}):
            raise ValueError('Configure experiment.source')
    config.pop('evosafe', None)
    search = config.setdefault('search', {})
    if search.get('mode', 'vanilla') != 'vanilla':
        raise ValueError('EvoSafe uses its own entrypoint; legacy search.mode must be vanilla')
    search.setdefault('mode', 'vanilla')
    search.setdefault('iterations', 10)
    search.setdefault('candidates_per_iteration', 2)
    search.setdefault('baselines', list(BASELINES))
    if search['baselines'] != BASELINES:
        raise ValueError('Adapted protocol requires the common four baselines in order')
    for key in ('iterations', 'candidates_per_iteration'):
        if type(search[key]) is not int or search[key] < 1:
            raise ValueError(key + ' must be a positive integer')
    settings.setdefault('seed', search.get('seed', 42))
    settings.setdefault('smoke_cases', 3)
    settings.setdefault('mid_cases', 12)
    settings.setdefault('probe', False)
    settings.setdefault('smoke_transient_retries', 1)
    if type(settings['smoke_transient_retries']) is not int or settings['smoke_transient_retries'] < 0:
        raise ValueError('smoke_transient_retries must be a nonnegative integer')
    settings.setdefault('restart_every', 4)
    if type(settings['restart_every']) is not int or settings['restart_every'] < 0:
        raise ValueError('restart_every must be a nonnegative integer (0 disables restarts)')
    for key in ('smoke_cases', 'mid_cases'):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(key + ' must be a positive integer')
    if settings['mid_cases'] < settings['smoke_cases']:
        raise ValueError('mid_cases must be >= smoke_cases')
    settings.setdefault('roles', {})
    for role in settings['roles'].values():
        if role.get('response_dir'):
            role['response_dir'] = str((path.parent / role['response_dir']).resolve())
    if search.get('baseline_run'):
        search['baseline_run'] = str((path.parent / search['baseline_run']).resolve())
    return config, settings
