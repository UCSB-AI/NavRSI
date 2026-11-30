"""Single coordinator ownership and bounded, ordered independent work."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import fcntl


def positive_limit(value):
    if type(value) is not int or value < 1:
        raise ValueError('Concurrency limits must be positive integers')
    return value


def ordered_map(function, values, limit=1):
    positive_limit(limit)
    if limit == 1:
        return [function(value) for value in values]
    # Executor exit drains running work even on failure before ownership is released.
    with ThreadPoolExecutor(max_workers=limit) as pool:
        return list(pool.map(function, values))


@contextmanager
def run_lock(run, *, blocking=False):
    root = Path(run).resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Never unlink: replacing the inode would let two coordinators acquire it.
    with (root / '.coordinator.lock').open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as error:
            raise RuntimeError('Run already has a coordinator: ' + str(root)) from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def single_writer(function):
    @wraps(function)
    def locked(config, run, *args, **kwargs):
        with run_lock(run):
            return function(config, run, *args, **kwargs)
    return locked


def frozen_writer(function):
    @wraps(function)
    def locked(path, *args, **kwargs):
        with run_lock(Path(path).resolve().parent / 'results'):
            return function(path, *args, **kwargs)
    return locked
