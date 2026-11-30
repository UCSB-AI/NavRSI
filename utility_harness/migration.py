"""Explicit AST-based import of legacy single-file candidates."""
import ast
import hashlib
from pathlib import Path
from .core.worker import audit
from .storage import write


def import_candidate(source, destination):
    source, destination = Path(source), Path(destination)
    original = source.read_bytes()
    tree = ast.parse(original.decode())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == 'safety_harness.core.contracts':
            node.module = 'utility_harness.core.contracts'
    content = ast.unparse(tree) + '\n'
    audit(content)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content)
    record = dict(source=str(source.resolve()), original_sha256=hashlib.sha256(original).hexdigest(),
                  converted_sha256=hashlib.sha256(content.encode()).hexdigest())
    write(destination.with_suffix('.migration.json'), record)
    return record
