"""Test a harness unchanged on another coding benchmark (no search, no tuning).

The target run's frozen manifest (e.g. its Base Harness run) is cloned so that the model, endpoints, splits and
framework stay identical; its only candidate becomes the transferred hooks file. Then run
    python -m utility_harness test --manifest <out>/private/frozen/manifest.json

usage: python experiments/transfer/transfer_harness.py --hooks <hooks.py> \
           --target-manifest <target_run>/private/frozen/manifest.json --out <out_dir> [--name NAME]
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from utility_harness.freeze import endpoints
from utility_harness.storage import framework_hash
from utility_harness.storage import digest


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--hooks', type=Path, required=True, help='source harness (hooks.py) to transfer')
    ap.add_argument('--target-manifest', type=Path, required=True, help='frozen manifest of a run on the target')
    ap.add_argument('--out', type=Path, required=True, help='new run directory for the transfer test')
    ap.add_argument('--name', default=None, help='candidate name (default: xfer_<hooks stem>)')
    a = ap.parse_args()
    name = a.name or f'xfer_{a.hooks.stem}'
    frozen = a.out / 'private/frozen'
    if (frozen / 'manifest.json').exists():
        raise SystemExit(f'{frozen / "manifest.json"} already exists')
    (frozen / 'candidates').mkdir(parents=True, exist_ok=True)
    shutil.copy2(a.hooks, frozen / 'candidates' / f'{name}.py')
    manifest = json.loads(a.target_manifest.read_text())
    manifest.pop('manifest_sha256', None)
    manifest['candidates'] = {name: {'file': f'candidates/{name}.py',
                                     'sha256': hashlib.sha256(a.hooks.read_bytes()).hexdigest()}}
    manifest['transfer_provenance'] = {'source_hooks': str(a.hooks.resolve()),
                                       'target_manifest': str(a.target_manifest.resolve())}
    manifest['framework'] = framework_hash()               # current code / endpoints of this checkout
    manifest['endpoints'] = endpoints(manifest['config'])
    manifest['manifest_sha256'] = digest(manifest)
    (frozen / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(frozen / 'manifest.json')


if __name__ == '__main__':
    main()
