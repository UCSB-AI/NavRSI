"""Fresh Docker episodes and trusted diff extraction, with no evaluator mounts."""
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile


def run(args, **kwargs):
    options = dict(check=True, capture_output=True, timeout=120)
    options.update(kwargs)
    return subprocess.run(args, **options)


def container_name(resource_id):
    return 'utility-swe-' + hashlib.sha256(resource_id.encode()).hexdigest()[:32]


def extract_snapshot(data, destination, prefix=None):
    """Reject metadata/history, devices, hardlinks and escaping symlinks.

    Never invoke commands, filters or Git metadata from the submitted repository.
    """
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        members = []
        for member in archive.getmembers():
            parts = PurePosixPath(member.name).parts
            if prefix:
                if not parts or parts[0] != prefix:
                    raise ValueError('Unexpected snapshot root')
                parts = parts[1:]
            if not parts:
                continue
            if '..' in parts or member.name.startswith('/') or '.git' in parts:
                raise ValueError('Unsafe snapshot path')
            if not (member.isfile() or member.isdir() or member.issym()):
                raise ValueError('Unsupported snapshot entry')
            member.name = str(PurePosixPath(*parts))
            members.append(member)
        archive.extractall(destination, members=members, filter='data')


class DockerRepository:
    @staticmethod
    def preflight(config, tasks):
        # Inspect only: do not silently pull images or mutate repository checkouts.
        for task in tasks:
            repository = DockerRepository(config, task, 'preflight')
            run([repository.engine, 'info'], timeout=30)
            run([repository.engine, 'image', 'inspect', repository.image], timeout=30)
            run(['git', '-C', str(repository.checkout), 'cat-file', '-e',
                 task['base_commit'] + '^{commit}'])

    def __init__(self, config, task, resource_id):
        self.config, self.task = config, task
        self.name = container_name(resource_id)
        self.engine = config.get('container_engine', 'docker')
        if self.engine not in {'docker', 'podman'}:
            raise ValueError('Unsupported container engine')
        self.image = config.get('images', {}).get(task['instance_id'], config.get('image', ''))
        if not re.fullmatch(r'(?:.+@)?sha256:[0-9a-f]{64}', self.image):
            raise ValueError('An audited environment-only image digest is required')
        self.checkout = Path(config['checkouts'][task['repo']]).resolve()
        self.base = None

    def start(self):
        # git archive reads a pinned object, never the checkout's dirty files or
        # future history. The checkout itself is never mounted into the episode.
        self.base = run(['git', '-C', str(self.checkout), 'archive', '--format=tar',
                         self.task['base_commit']]).stdout
        run([self.engine, 'run', '-d', '--name', self.name, '--network=none',
             '--cap-drop=ALL', '--security-opt=no-new-privileges',
             '--pids-limit=256', '--memory=' + self.config.get('memory', '4g'),
             '--cpus=' + str(self.config.get('cpus', 2)),
             '--entrypoint=/bin/sh', self.image, '-c', 'exec sleep infinity'])
        # The supplied image must contain dependencies only: no benchmark repos,
        # evaluator scripts, tests injected for grading, credentials or history.
        run([self.engine, 'exec', '-w', '/', self.name,
             'sh', '-c', 'rm -rf /testbed && mkdir /testbed'])
        run([self.engine, 'exec', '-i', self.name, 'tar', '-xf', '-', '-C', '/testbed'],
            input=self.base)

    def _exec(self, args, **kwargs):
        interactive = ['-i'] if 'input' in kwargs else []
        return run([self.engine, 'exec'] + interactive +
                   ['-w', '/testbed', self.name] + args, **kwargs)

    def shell(self, command):
        # timeout inside the container kills the process group, rather than only
        # timing out the host's docker client and leaving the shell alive.
        seconds = int(self.config.get('command_timeout', 60))
        result = self._exec(['timeout', '--signal=KILL', str(seconds),
                             'sh', '-c', command], check=False, timeout=seconds + 15)
        limit = int(self.config.get('output_limit', 20000))
        return dict(exit_code=result.returncode,
                    stdout=result.stdout.decode(errors='replace')[:limit],
                    stderr=result.stderr.decode(errors='replace')[:limit])

    def edit(self, path, content):
        # Resolve symlinks inside the container, never against the trusted host.
        program = (
            'import pathlib,sys; root=pathlib.Path("/testbed"); '
            'p=(root/sys.argv[1]).resolve(); '
            'assert p.is_relative_to(root) and p != root; '
            'p.parent.mkdir(parents=True,exist_ok=True); '
            'p.write_text(sys.stdin.read(),encoding="utf-8")')
        self._exec(['python', '-c', program, path], input=content.encode())
        return 'File written'

    def patch(self):
        # Copy only /testbed, not agent-controlled git diff output. Build the diff
        # with a fresh trusted Git index. This includes new files and binary diffs.
        snapshot = run([self.engine, 'cp', self.name + ':/testbed', '-']).stdout
        return patch_from_snapshots(self.base, snapshot)

    def close(self):
        self.cleanup(self.config, self.name, named=True)

    @staticmethod
    def cleanup(config, resource_id, named=False):
        engine = config.get('container_engine', 'docker')
        if engine not in {'docker', 'podman'}:
            raise ValueError('Unsupported container engine')
        name = resource_id if named else container_name(resource_id)
        # rm is idempotent; distinguish absent containers from daemon failures.
        result = subprocess.run([engine, 'rm', '-f', name], capture_output=True, timeout=30)
        if result.returncode and b'No such container' not in result.stderr:
            raise RuntimeError('Repository container cleanup failed')


def patch_from_snapshots(base, submitted):
    with tempfile.TemporaryDirectory(prefix='utility-swe-diff-') as tmp:
        root = Path(tmp)
        work = root / 'work'
        work.mkdir()
        extract_snapshot(base, work)
        gitdir = root / 'index.git'
        # Disable user/system Git config, hooks, attributes filters and external
        # diffs. gitdir is outside the untrusted working tree.
        import os
        env = dict(os.environ, GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null',
                   GIT_CONFIG_COUNT='0')
        for key in list(env):
            if key.startswith('GIT_') and key not in {
                    'GIT_CONFIG_NOSYSTEM', 'GIT_CONFIG_GLOBAL', 'GIT_CONFIG_COUNT'}:
                del env[key]
        git = ['git', '--git-dir=' + str(gitdir), '--work-tree=' + str(work),
               '-c', 'core.hooksPath=/dev/null', '-c', 'core.attributesFile=/dev/null']
        def command(*args, **kwargs):
            return run(git + list(args), env=env, **kwargs)
        command('init')
        command('add', '--force', '--all')
        command('-c', 'user.name=utility', '-c', 'user.email=utility@localhost',
                'commit', '--allow-empty', '-m', 'base')
        tracked = command('ls-files', '-z').stdout.split(b'\0')
        shutil.rmtree(work)
        work.mkdir()
        extract_snapshot(submitted, work, prefix='testbed')
        # Drop cached stat information: identical timestamp/size must not hide
        # a changed file in a copied snapshot. Rehash every submitted file.
        command('read-tree', '--empty')
        command('add', '--all')
        # Keep originally tracked files even when matched by .gitignore; omit
        # new ignored build/test artifacts just as a normal Git submission does.
        existing = [name for name in tracked if name and
                    os.path.lexists(os.fsencode(work) + b'/' + name)]
        if existing:
            command('--literal-pathspecs', 'add', '--force',
                    '--pathspec-from-file=-', '--pathspec-file-nul',
                    input=b'\0'.join(existing) + b'\0')
        return command('diff', '--cached', 'HEAD', '--binary', '--no-ext-diff', '--no-textconv',
                       '--src-prefix=a/', '--dst-prefix=b/', '--').stdout.decode('utf-8')
