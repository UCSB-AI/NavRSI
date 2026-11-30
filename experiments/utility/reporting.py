"""Attach declared optimization-budget provenance without changing test metrics."""
import argparse
import json
from pathlib import Path

from utility_harness.storage import read, write


def annotate(config, report):
    provenance = config.get('protocol_budget_provenance')
    if not isinstance(provenance,dict) or type(provenance.get('calibration_is_estimate')) is not bool:
        raise ValueError('Explicit frozen budget provenance required')
    result = dict(report)
    result['optimization_budget_provenance'] = provenance
    result['reported_budget_is_estimated'] = provenance['calibration_is_estimate']
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args = parser.parse_args()
    # Formal configs written by the controller are JSON, also valid YAML.
    write(args.report,annotate(json.loads(args.config.read_text()),read(args.report)))


if __name__ == '__main__':
    main()
