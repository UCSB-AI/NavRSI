"""Run-wide, process-safe throttling and circuit breaker for PurelyMail."""
import fcntl
import hashlib
import math
from pathlib import Path
import random
import re
import sys
import time

from ..core.infrastructure import InfrastructureError
from ..storage import read, write


class MailRateLimitError(InfrastructureError):
    pass


def is_rate_limit(error):
    # The native helper reports API errors in this exact format. Do not retry
    # timeouts: a create request with a lost response may have succeeded.
    return bool(re.match(r'^PurelyMail (?:createUser|deleteUser) failed \(rateLimit\)(?::|$)', str(error)))


def control_directory(artifacts):
    artifacts = Path(artifacts).resolve()
    for parent in artifacts.parents:
        if parent.name == 'artifacts' and parent.parent.name == 'private':
            return parent.parent / 'mail-api'
    return artifacts.parent / '.mail-api'


class MailAPIController:
    def __init__(self, directory, api_key, settings=None):
        settings = settings or {}
        self.attempts = settings.get('max_attempts', 4)
        if not isinstance(self.attempts, int) or isinstance(self.attempts, bool) or self.attempts < 1:
            raise ValueError('mail_api.max_attempts must be a positive integer')
        self.interval = float(settings.get('min_interval_seconds', 1))
        self.initial = float(settings.get('initial_backoff_seconds', 5))
        self.maximum = float(settings.get('max_backoff_seconds', 30))
        self.jitter = float(settings.get('jitter_fraction', 0.2))
        if (not all(math.isfinite(v) for v in (self.interval, self.initial, self.maximum, self.jitter))
                or min(self.interval, self.initial) < 0 or self.maximum < self.initial
                or not 0 <= self.jitter <= 1):
            raise ValueError('Invalid mail_api interval/backoff/jitter settings')
        self.directory = Path(directory)
        # Share all create/delete requests for this credential, without persisting it.
        self.ident = hashlib.sha256(api_key.encode()).hexdigest()
        self.state_path = self.directory / (self.ident + '.json')
        self.lock_path = self.directory / (self.ident + '.lock')

    def rearm(self):
        """Explicit evaluation/resume boundary; workers never reset the circuit."""
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = read(self.state_path) if self.state_path.exists() else {}
            state['blocked'] = False
            write(self.state_path, state)

    def request(self, request, endpoint, body, api_key, on_attempt=None):
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open('a') as lock:
            # Keep the lock through the retry sequence. Other workers cannot each
            # start their own retry burst during this account's cooldown.
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = read(self.state_path) if self.state_path.exists() else {}
            if state.get('blocked'):
                raise MailRateLimitError('PurelyMail API circuit is open after rateLimit; resume later')
            delay = self.initial
            for attempt in range(self.attempts):
                while state.get('next_request_at', 0) > time.time():
                    time.sleep(max(0, min(1, state['next_request_at'] - time.time())))
                if on_attempt:
                    on_attempt()
                # Persist before the network request so process death still leaves
                # spacing for the next worker. The native HTTP timeout is 15s.
                state['next_request_at'] = time.time() + self.interval
                write(self.state_path, state)
                try:
                    return request(endpoint, body, api_key)
                except Exception as error:
                    if not is_rate_limit(error):
                        raise
                    wait = min(self.maximum, delay * (1 + random.uniform(0, self.jitter)))
                    state.update(next_request_at=max(state['next_request_at'], time.time() + wait),
                                 last_rate_limit_at=time.time(), endpoint=endpoint)
                    if attempt + 1 == self.attempts:
                        state['blocked'] = True
                        write(self.state_path, state)
                        raise MailRateLimitError(
                            f'PurelyMail {endpoint} rateLimit exhausted {self.attempts} attempts; '
                            'evaluation stopped, resume later') from error
                    print(f'[mail-api] {endpoint} rateLimit, attempt {attempt + 1}/{self.attempts}; '
                          f'retrying in {wait:.1f}s', file=sys.stderr, flush=True)
                    write(self.state_path, state)
                    delay = min(self.maximum, delay * 2)
