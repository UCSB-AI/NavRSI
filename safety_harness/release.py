"""Create a source-only immutable release from a committed tree.

Runtime corpora/environments and private evidence are provisioned separately and must
be pinned in the acceptance manifest. This does not claim experiment acceptance.
"""
import io
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path
from .storage import digest


def build_release(repository, revision, destination, *, identities):
    destination=Path(destination).resolve()
    if destination.exists():raise ValueError('Release destination already exists')
    if not identities or not all(identities.get(k) for k in ('protocol_sha256','budget_sha256','acceptance_sha256','capacity_sha256')):
        raise ValueError('Release requires pinned protocol, budget, acceptance and capacity evidence')
    commit=subprocess.check_output(['git','-C',str(repository),'rev-parse',revision+'^{commit}'],text=True).strip()
    archive=subprocess.check_output(['git','-C',str(repository),'archive','--format=tar',commit])
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix='.release-') as temporary:
        stage=Path(temporary)/'source';stage.mkdir()
        # Only regular source files/directories; symlinks require explicit runtime provisioning.
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            for member in source.getmembers():
                path=Path(member.name)
                if path.is_absolute() or '..' in path.parts or not (member.isfile() or member.isdir()):
                    raise ValueError('Release source contains unsafe or unsupported archive member')
            source.extractall(stage)
        manifest=dict(schema_version=1,commit=commit,identities=identities)
        manifest['release_id']=digest(manifest)
        (stage/'RELEASE.json').write_text(json.dumps(manifest,indent=2)+'\n')
        stage.rename(destination)
        for path in destination.rglob('*'):
            path.chmod(0o555 if path.is_dir() or path.stat().st_mode & 0o111 else 0o444)
        destination.chmod(0o555)
    return destination/'RELEASE.json'
