import multiprocessing
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from utility_harness.adapters.clawbench import ClawBenchAdapter, ClawBenchEpisode
from utility_harness.adapters.mail_api import MailAPIController, MailRateLimitError
from utility_harness.storage import read, write


RATE_ERROR = 'PurelyMail createUser failed (rateLimit): Your account has hit API rate limits.'
FAST = dict(min_interval_seconds=0, initial_backoff_seconds=0, max_backoff_seconds=0,
            jitter_fraction=0, max_attempts=3)


def shared_request_worker(directory, active, peak, starts):
    controller = MailAPIController(directory, 'test-key', dict(FAST, min_interval_seconds=0.04))
    def request(*args):
        with active.get_lock():
            active.value += 1
            peak.value = max(peak.value, active.value)
        starts.put(time.time())
        time.sleep(0.015)
        with active.get_lock():
            active.value -= 1
        return {}
    controller.request(request, 'createUser', {}, 'test-key')


class MailAPITests(unittest.TestCase):
    def controller(self, directory, **settings):
        return MailAPIController(directory, 'test-key', dict(FAST, **settings))

    def test_retries_explicit_rate_limit_and_shared_circuit_stops_later_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = Mock(side_effect=RuntimeError(RATE_ERROR))
            controller = self.controller(tmp)
            with self.assertRaisesRegex(MailRateLimitError, '3 attempts'):
                controller.request(request, 'createUser', {}, 'test-key')
            self.assertEqual(request.call_count, 3)
            second_worker = self.controller(tmp)
            with self.assertRaisesRegex(MailRateLimitError, 'circuit is open'):
                second_worker.request(request, 'createUser', {}, 'test-key')
            self.assertEqual(request.call_count, 3)
            controller.rearm()
            request.side_effect = None
            request.return_value = {}
            second_worker.request(request, 'createUser', {}, 'test-key')
            self.assertEqual(request.call_count, 4)

    def test_backoff_with_jitter_recovers_and_non_rate_errors_do_not_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            now = [100.0]
            sleeps = []
            def sleep(seconds):
                sleeps.append(seconds)
                now[0] += seconds
            controller = self.controller(tmp, initial_backoff_seconds=2, max_backoff_seconds=10,
                                         jitter_fraction=0.25)
            request = Mock(side_effect=[RuntimeError(RATE_ERROR), RuntimeError(RATE_ERROR), {}])
            with patch('utility_harness.adapters.mail_api.time.time', side_effect=lambda: now[0]), \
                    patch('utility_harness.adapters.mail_api.time.sleep', side_effect=sleep), \
                    patch('utility_harness.adapters.mail_api.random.uniform', return_value=0.25):
                self.assertEqual(controller.request(request, 'createUser', {}, 'test-key'), {})
            self.assertAlmostEqual(sum(sleeps), 7.5)  # 2*1.25 + 4*1.25
            for error in (TimeoutError('lost response'), RuntimeError('PurelyMail createUser failed (invalidToken): no')):
                request = Mock(side_effect=error)
                with self.assertRaises(type(error)):
                    controller.request(request, 'createUser', {}, 'test-key')
                request.assert_called_once()

    def test_processes_share_spacing_and_serialize_network_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = multiprocessing.get_context('spawn')
            active, peak = ctx.Value('i', 0), ctx.Value('i', 0)
            starts = ctx.Queue()
            workers = [ctx.Process(target=shared_request_worker, args=(tmp, active, peak, starts)) for _ in range(3)]
            try:
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join(10)
                    self.assertEqual(worker.exitcode, 0)
                times = sorted(starts.get(timeout=2) for _ in workers)
                self.assertEqual(peak.value, 1)
                self.assertTrue(all(b-a >= 0.035 for a,b in zip(times, times[1:])))
            finally:
                for worker in workers:
                    if worker.is_alive():
                        worker.kill()
                    worker.join()
                starts.close()

    def make_adapter(self):
        adapter = object.__new__(ClawBenchAdapter)
        adapter.config = {'mail_api': FAST}
        adapter.root = Path(__file__).resolve().parents[2]/'ClawBench'
        adapter.engine = 'docker'
        adapter.mail_settings = lambda: ('test-key', 'example.test')
        return adapter

    def test_rejected_creation_never_deletes_but_success_is_cleaned_once(self):
        for rejected in (True, False):
            with self.subTest(rejected=rejected), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)/'attempt'
                root.mkdir()
                adapter = self.make_adapter()
                episode = ClawBenchEpisode(adapter, {}, root, 'resource')
                def request(endpoint, *args):
                    if endpoint == 'createUser':
                        pending = read(root/'resources.json')
                        self.assertFalse(pending['email_created'])
                        self.assertEqual(pending['email_creation_status'], 'pending')
                        if rejected:
                            raise RuntimeError(RATE_ERROR)
                    return {}
                mail = SimpleNamespace(purelymail_request=Mock(side_effect=request))
                if rejected:
                    with self.assertRaises(MailRateLimitError):
                        episode.create_email(mail, 'test-key', 'example.test')
                else:
                    episode.create_email(mail, 'test-key', 'example.test')
                with patch('utility_harness.adapters.clawbench.command',
                           return_value=SimpleNamespace(returncode=1)), \
                        patch('utility_harness.adapters.clawbench.native_module', return_value=mail):
                    adapter.cleanup(root, 'resource')
                    adapter.cleanup(root, 'resource')
                deletes = [c for c in mail.purelymail_request.call_args_list if c.args[0]=='deleteUser']
                self.assertEqual(len(deletes), 0 if rejected else 1)
                state = read(root/'resources.json')
                self.assertEqual(state['email_created'], not rejected)

    def test_lost_create_response_remains_reconcilable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'attempt'
            root.mkdir()
            adapter = self.make_adapter()
            episode = ClawBenchEpisode(adapter, {}, root, 'resource')
            mail = SimpleNamespace(purelymail_request=Mock(side_effect=TimeoutError('lost response')))
            with self.assertRaises(TimeoutError):
                episode.create_email(mail, 'test-key', 'example.test')
            state = read(root/'resources.json')
            self.assertFalse(state['email_created'])
            self.assertEqual(state['email_creation_status'], 'unknown')
            mail.purelymail_request.side_effect = None
            with patch('utility_harness.adapters.clawbench.command', return_value=SimpleNamespace(returncode=1)), \
                    patch('utility_harness.adapters.clawbench.native_module', return_value=mail):
                self.assertTrue(adapter.cleanup(root, 'resource')['email_deleted'])
            self.assertEqual(mail.purelymail_request.call_args.args[0], 'deleteUser')

    def test_delete_limit_is_shared_and_repeated_cleanup_does_not_hit_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'attempt'
            root.mkdir()
            adapter = self.make_adapter()
            write(root/'resources.json', dict(email='x@example.test', email_created=True))
            mail = SimpleNamespace(purelymail_request=Mock(side_effect=RuntimeError(
                'PurelyMail deleteUser failed (rateLimit): no')))
            with patch('utility_harness.adapters.clawbench.command', return_value=SimpleNamespace(returncode=1)), \
                    patch('utility_harness.adapters.clawbench.native_module', return_value=mail):
                self.assertTrue(adapter.cleanup(root, 'resource')['mail_rate_limited'])
                adapter.cleanup(root, 'resource')
            self.assertEqual(mail.purelymail_request.call_count, 3)
            self.assertFalse(read(root/'resources.json').get('email_deleted', False))
