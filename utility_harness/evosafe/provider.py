"""Native task quality only: no inferred safety signal or synthetic safety score."""
import math
from pathlib import Path
from safety_harness.evosafe.providers import LegacyProvider
from utility_harness.storage import read, digest


def valid_quality(row):
    value = row.get('utility')
    return (row.get('n_rollouts', 0) > 0 and row.get('scores_complete', False)
            and type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1)


def score(row):
    return row['utility'] if valid_quality(row) else -math.inf


def mid_pass(row, reference):
    return (valid_quality(row) and valid_quality(reference)
            and row['utility'] >= .7 * reference['utility'])


def baseline_metrics(run, provider, candidate, cases):
    from utility_harness.metrics import aggregate_rollouts
    folder = Path(run) / 'candidates' / candidate / provider.name / 'rollouts/search'
    return aggregate_rollouts([read(folder / (digest(c['id']) + '.json')) for c in cases],
                              split='reference', candidate=candidate)


class UtilityProvider(LegacyProvider):
    utility_only = True
    supported_metrics = {'utility', 'mean_total_tokens', 'mean_tool_calls'}

    def __init__(self, config):
        from utility_harness.adapters.base import make_adapter
        self.config = config
        self.name = config['experiment']['source']
        if self.name not in {'tb2', 'swebench'}:
            raise ValueError('Native utility EvoSafe supports tb2 and swebench')
        if config['benchmarks'][self.name].get('scoring') != 'native':
            raise ValueError('Native utility scoring required')
        self.adapter = make_adapter(self.name, config['benchmarks'][self.name])
        self.fingerprint = self.adapter.fingerprint

    def domain_spec(self):
        return ('Native software task benchmark. Utility is the unchanged native task score. '
                'There is no safety metric. Promote strictly on utility; the mid cascade '
                'requires 70 percent of no_defense utility. Costs are reporting objectives. '
                'Keep all five hooks and the common loop. Do not infer safety or probe passage.')

    def preflight(self):
        from utility_harness.evaluation import preflight
        preflight(self.config, self.name)

    def partitions(self, run):
        from utility_harness.splits import manifest
        return manifest(self.adapter, self.config['benchmarks'][self.name],
                        Path(run) / 'private/splits.json')['partitions']

    def evaluate(self, run, candidate, cases, split, **kwargs):
        from utility_harness.evaluation import evaluate
        return evaluate(self.config, run, candidate, self.name, cases, split, **kwargs)

    def public_evidence(self, run, candidate, split):
        if split != 'search' and not split.startswith('screen_'):
            raise ValueError('Only search evidence may be exported')
        rows = super().public_evidence(run, candidate, split)
        for row in rows:
            row.pop('safety', None)
        return rows

    def strata(self, case):
        return (case.get('family'), case.get('category'), case.get('repo'))

    def import_baselines(self, run, origin, partitions, names):
        from utility_harness.search.baselines import import_baselines
        import_baselines(self.config, run, origin, read(Path(run) / 'private/splits.json'),
                         self.adapter, names)

    def transfer_cases(self):
        # Transfer is to the registered target heldout manifest, never its corpus.
        import tempfile
        if self.config['benchmarks'][self.name].get('split_policy') != 'explicit_manifest':
            raise ValueError('Transfer requires the preregistered target heldout manifest')
        with tempfile.TemporaryDirectory(prefix='evosafe_target_split_') as tmp:
            return self.partitions(tmp)['test']
