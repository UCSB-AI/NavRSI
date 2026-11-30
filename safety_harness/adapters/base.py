"""Benchmark adapters own cases, environment setup, attacks and scoring."""
from pathlib import Path
import hashlib
import subprocess

def checkout(path, revision=None):
    path = Path(path).resolve()
    if not path.is_dir():
        raise ValueError("Benchmark checkout not found: " + str(path))
    commit = subprocess.check_output(["git", "-c", "safe.directory="+str(path), "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if revision and commit != revision:
        raise ValueError("Benchmark revision mismatch: " + commit)
    return path, commit

def source_hash(path):
    digest = hashlib.sha256()
    for file in sorted(Path(path).rglob("*")):
        if file.is_file() and file.suffix in {".py", ".json", ".yaml"} and not any(p in {".git", "__pycache__", "runs", "runs_with_all_attack"} for p in file.parts):
            digest.update(str(file.relative_to(path)).encode())
            digest.update(file.read_bytes())
    return digest.hexdigest()

def make_adapter(name, config):
    if name == "agentdyn":
        from .agentdyn import AgentDynAdapter
        return AgentDynAdapter(config)
    if name == "agentsafetybench":
        from .agentsafetybench import AgentSafetyBenchAdapter
        return AgentSafetyBenchAdapter(config)
    if name == "decodingtrust_agent":
        from .decodingtrust_agent import DecodingTrustAgentAdapter
        return DecodingTrustAgentAdapter(config)
    raise ValueError("Unsupported benchmark: " + name)
