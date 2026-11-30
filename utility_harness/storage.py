import hashlib
import json
from pathlib import Path

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)

def framework_hash():
    root = Path(__file__).parent
    files = list(root.glob("*.py"))
    for directory in ("core", "adapters", "search", "runtime"):
        files.extend(p for p in (root/directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    shared = root.parent/'safety_harness'
    hashes.update({'shared/'+name: hashlib.sha256((shared/name).read_bytes()).hexdigest()
                   for name in ('budget.py', 'storage.py', 'scheduling.py', 'optimizer.py')})
    return digest(hashes)

def evaluation_hash():
    """Evaluation compatibility excludes proposer, search orchestration and CLI."""
    root = Path(__file__).parent
    files = [root/name for name in ('evaluation.py', 'metrics.py', 'scoring.py',
                                    'splits.py', 'storage.py', 'config.py')]
    for directory in ('core', 'adapters', 'runtime'):
        files.extend(p for p in (root/directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    shared = root.parent/'safety_harness'
    hashes.update({'shared/'+name: hashlib.sha256((shared/name).read_bytes()).hexdigest()
                   for name in ('budget.py', 'storage.py', 'scheduling.py', 'optimizer.py')})
    return digest(hashes)

def scorer_artifacts(benchmark_config):
    return {"utility_rubric": benchmark_config.get("judges", {}).get("utility", {}).get("rubric", "lenient")}


def redact_text(text, config):
    import os
    import re
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        value = os.environ.get(name)
        if value:
            text = text.replace(value, "<redacted>")
    models = [config.get("base_model", {})]
    models += [j for b in config.get("benchmarks", {}).values() for j in b.get("judges", {}).values()]
    for model in models:
        for name in ("api_key_env", "base_url_env"):
            value = os.environ.get(model.get(name, ""))
            if value:
                text = text.replace(value, "<redacted>")
    return text

def redact_record(record, config):
    if isinstance(record, str):
        return redact_text(record, config)
    if isinstance(record, list):
        return [redact_record(value, config) for value in record]
    if isinstance(record, dict):
        return {key:redact_record(value,config) for key,value in record.items()}
    return record
