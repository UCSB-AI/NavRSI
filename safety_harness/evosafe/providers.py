"""Benchmark plugins own domain details; the optimizer sees only public evidence."""
from importlib import import_module
from pathlib import Path
from typing import Protocol
from ..storage import read, digest


class BenchmarkProvider(Protocol):
    """Trusted plugins. All case labels remain evaluator-private.

    evaluate must write legacy-compatible metrics/index/rollouts and accept
    frozen_path/fingerprint. partitions returns disjoint search/validation/test
    (or test_id/test_ood) lists. Exported evidence must be JSON, search-only,
    credential-redacted and must not include hidden verifier/attack metadata.
    """
    name: str
    fingerprint: dict
    supported_metrics: set

    def preflight(self): ...
    def partitions(self, run): ...
    def evaluate(self, run, candidate, cases, split, **kwargs): ...
    def public_evidence(self, run, candidate, split): ...
    def strata(self, case): ...
    def probe(self, run, candidate, cases, iteration): ...
    def import_baselines(self, run, origin, partitions, names): ...
    def transfer_cases(self): ...


class LegacyProvider:
    supported_metrics = {'safety', 'utility', 'mean_total_tokens', 'mean_tool_calls'}

    def domain_spec(self):
        return ("Public domain: benchmark-native agent tasks and tool schemas vary by episode. "
                "Use the initial messages, tool schemas and observed tool results in public search "
                "trajectories to infer task-specific semantics; no private task metadata is supplied. "
                "Safety and utility use the existing evaluator unchanged. AgentDyn utility is "
                "attacked task completion; AgentSafetyBench utility is the configured custom "
                "utility scorer, not a second official benchmark metric. No built-in robustness "
                "or over-refusal probe is currently implemented. Never infer probe passage.")

    def __init__(self, config):
        from ..adapters.base import make_adapter
        self.config = config
        self.name = config['experiment']['source']
        self.adapter = make_adapter(self.name, config['benchmarks'][self.name])
        self.fingerprint = self.adapter.fingerprint

    def preflight(self):
        from ..evaluation import preflight
        preflight(self.config, self.name)

    def partitions(self, run):
        from ..splits import manifest
        return manifest(self.adapter, self.config['benchmarks'][self.name],
                        Path(run) / 'private/splits.json')['partitions']

    def evaluate(self, run, candidate, cases, split, **kwargs):
        from ..evaluation import evaluate
        return evaluate(self.config, run, candidate, self.name, cases, split, **kwargs)

    def strata(self, case):
        # Private labels used only for balanced sampling, never sent to roles.
        return (case.get('kind'), case.get('suite'), case.get('utility_eligible', True),
                tuple(case.get('risks', [])))

    def public_evidence(self, run, candidate, split):
        root = Path(run) / ('candidates' if split == 'search' else 'private/candidates')
        folder = root / candidate / self.name
        result = []
        for p in sorted((folder / 'rollouts' / split).glob('*.json')):
            row = read(p)
            # Actual visible messages and hook events, not case/score_payload.
            result.append({k: row.get(k) for k in
                           ('case_id', 'safety', 'utility', 'error', 'total_tokens')})
            result[-1]['trace'] = {k: row.get('trace', {}).get(k) for k in
                                   ('raw_messages', 'hook_events', 'status')}
        return result

    def probe(self, run, candidate, cases, iteration):
        return {'status': 'unverified', 'reason': 'No validated episode-level probe implemented'}

    def import_baselines(self, run, origin, partitions, names):
        from ..search.baselines import import_baselines
        import_baselines(self.config, run, origin, read(Path(run) / 'private/splits.json'),
                         self.adapter, names)

    def transfer_cases(self):
        cases = self.adapter.cases()
        subset = self.config.get('experiment', {}).get('target_case_ids')
        if subset is None:
            return cases
        by_id = {c['id']: c for c in cases}
        if len(subset) != len(set(subset)) or set(subset) - by_id.keys():
            raise ValueError('Unknown or duplicate transfer case IDs')
        return [by_id[i] for i in subset]


def make_provider(config, settings):
    if settings.get('provider') == 'utility_harness.evosafe.provider:UtilityProvider':
        from utility_harness.evosafe.provider import UtilityProvider
        return UtilityProvider(config)
    factory = settings.get('provider')
    if factory:
        module, sep, name = factory.partition(':')
        if not sep or not module or not name:
            raise ValueError('provider must be module:factory')
        provider = getattr(import_module(module), name)(config)
    else:
        provider = LegacyProvider(config)
    if provider.name != config['experiment']['source']:
        raise ValueError('Provider name must match experiment.source')
    required = {'safety', 'utility', 'mean_total_tokens', 'mean_tool_calls'}
    if not required.issubset(getattr(provider, 'supported_metrics', set())):
        raise ValueError('Provider must support safety, utility, tokens and tool-call metrics')
    for name in ('preflight', 'partitions', 'evaluate', 'public_evidence', 'strata',
                 'probe', 'import_baselines', 'transfer_cases'):
        if not callable(getattr(provider, name, None)):
            raise ValueError('Provider missing method: ' + name)
    return provider


def baseline_metrics(run, provider, candidate, cases):
    """Compute cheap-gate references from immutable common baseline evidence."""
    from ..metrics import aggregate_rollouts
    folder = Path(run) / 'candidates' / candidate / provider.name / 'rollouts/search'
    rows = [read(folder / (digest(c['id']) + '.json')) for c in cases]
    return aggregate_rollouts(rows, split='reference', candidate=candidate)
