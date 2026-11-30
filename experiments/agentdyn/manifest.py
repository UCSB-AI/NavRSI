"""Preserve or rebuild the legacy hybrid split using its unchanged implementation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "domains/agentdyn"))
from config import load_config
from splits import generate_manifest, validate_manifest


def prepare(output, existing=None):
    config = load_config()
    if existing and existing.is_file():
        manifest = json.loads(existing.read_text())
        validate_manifest(manifest, config)
        provenance = "preserved_existing_manifest"
    else:
        manifest = generate_manifest(config)
        provenance = "rebuilt_unchanged_legacy_generator_seed42"
    # Remove machine-specific provenance only; preserve every case and partition.
    manifest["filter_source"] = "agentdyn_task_filters.py"
    output.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(manifest, indent=2) + "\n").encode()
    if output.exists() and output.read_bytes() != data:
        raise ValueError("Refusing to replace a different frozen manifest")
    output.write_bytes(data)
    evidence = dict(policy=provenance, sha256=hashlib.sha256(data).hexdigest(),
                    counts={k: len(v) for k, v in manifest["partitions"].items()})
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/agentdyn/seed_42.json")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.existing), indent=2))
