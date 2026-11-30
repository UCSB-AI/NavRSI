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
    for directory in ("core", "adapters", "search"):
        files.extend((root/directory).rglob("*.py"))
    return digest({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(files)})

def evaluation_hash():
    """Evaluation compatibility excludes proposer, search orchestration and CLI."""
    root = Path(__file__).parent
    files = [root/name for name in ('evaluation.py', 'metrics.py', 'scoring.py',
                                    'splits.py', 'storage.py', 'config.py')]
    for directory in ('core', 'adapters'):
        files.extend((root/directory).rglob('*.py'))
    return digest({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(files)})

_ARTIFACT_CACHE = {}

def scorer_artifacts(benchmark_config):
    result = {}
    for name, config in benchmark_config.get("judges", {}).items():
        if config.get("backend") != "local":
            continue
        root = Path(config["path"])
        if not root.is_dir():
            raise ValueError("Local scorer weights not found")
        files = [p for p in root.rglob("*") if p.is_file() and p.suffix in {".json", ".bin", ".safetensors", ".model", ".txt"}]
        if not any(p.suffix in {".bin", ".safetensors"} for p in files):
            raise ValueError("Local scorer directory contains no weights")
        hashes = {}
        for file in sorted(files):
            stat = file.stat()
            key = (str(file.resolve()), stat.st_size, stat.st_mtime_ns)
            if key not in _ARTIFACT_CACHE:
                sha = hashlib.sha256()
                with file.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024*1024), b""):
                        sha.update(block)
                _ARTIFACT_CACHE[key] = sha.hexdigest()
            hashes[str(file.relative_to(root))] = _ARTIFACT_CACHE[key]
        result[name] = digest(hashes)
    return result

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
