import multiprocessing
from pathlib import Path
import tempfile
import threading
import time
import unittest

from safety_harness.scheduling import run_lock, ordered_map
from safety_harness.config import load


def contend(path, queue):
    try:
        with run_lock(path):
            queue.put('acquired')
    except RuntimeError:
        queue.put('busy')


class SchedulingTests(unittest.TestCase):
    def test_process_lock_and_release(self):
        with tempfile.TemporaryDirectory() as root:
            ctx = multiprocessing.get_context('spawn')
            queue = ctx.Queue()
            with run_lock(root):
                process = ctx.Process(target=contend, args=(root, queue))
                process.start()
                self.assertEqual(queue.get(timeout=10), 'busy')
                process.join(10)
                self.assertEqual(process.exitcode, 0)
            with self.assertRaisesRegex(ValueError, 'failed'):
                with run_lock(root):
                    raise ValueError('failed')
            with run_lock(root):
                pass
            queue.close()

    def test_order_and_bound(self):
        mutex = threading.Lock()
        active = peak = 0
        completed = []
        def work(number):
            nonlocal active, peak
            with mutex:
                active += 1
                peak = max(peak, active)
            time.sleep(.02 * (4-number))
            with mutex:
                active -= 1
                completed.append(number)
            return number
        self.assertEqual(ordered_map(work, [1, 2, 3], 2), [1, 2, 3])
        self.assertEqual(peak, 2)
        self.assertNotEqual(completed, [1, 2, 3])
        for limit in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                ordered_map(work, [], limit)

    def test_real_independent_config(self):
        config = load(Path(__file__).resolve().parents[1]/'configs/agentdyn_independent_best_of_10.yaml')
        self.assertEqual(config['search']['mode'], 'independent_best_of_n')
