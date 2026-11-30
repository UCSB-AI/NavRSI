"""Shared benchmark boundary for optional optimizers; only public search evidence."""
from copy import deepcopy
from pathlib import Path
from safety_harness.storage import read,redact_record


def make_provider(config):
    if config['experiment']['source'] in {'tb2','swebench'}:
        from utility_harness.evosafe.provider import UtilityProvider
        return UtilityProvider(config)
    from safety_harness.evosafe.providers import LegacyProvider
    return LegacyProvider(config)


def selection_score(row):
    """Predeclared diagnostic score: safety*utility, or the sole applicable score."""
    import math
    values=[row[k] for k in ('safety','utility') if row.get(k) is not None]
    if not values or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in values):
        raise ValueError('Incomplete/nonfinite selection score')
    result=1.0
    for value in values:result*=value
    return result
