# Owner(s): ["oncall: distributed"]

"""Checks how MultiProcContinuousTest combines rank results and shuts down."""

import multiprocessing
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest.mock import patch

import torch.testing._internal.common_distributed as cd
from torch.testing._internal.common_distributed import requires_nccl, skip_if_lt_x_gpu
from torch.testing._internal.common_utils import run_tests, TestCase


# A class where one rank fails after a collective and the other passes; run in a
# subprocess so its workers and teardown are real.
_ONE_RANK_FAILS = textwrap.dedent(
    """
    import torch
    import torch.distributed as dist
    from torch.testing._internal.common_distributed import MultiProcContinuousTest
    from torch.testing._internal.common_utils import run_tests

    class OneRankFails(MultiProcContinuousTest):
        world_size = 2

        @classmethod
        def backend_str(cls, device):
            return "nccl"

        def test_one_rank_fails(self):
            torch.cuda.set_device(self.rank)
            t = torch.ones(4, device="cuda")
            dist.all_reduce(t)
            torch.cuda.synchronize()
            if self.rank == 1:
                raise AssertionError("rank 1 failed on purpose")

    if __name__ == "__main__":
        run_tests()
    """
)


# Built in a function so unittest doesn't collect and spawn them.
def _classes():
    class Fake(cd.MultiProcContinuousTest):
        def test_x(self):
            pass

    class Hung(cd.MultiProcContinuousTest):
        pass

    return Fake, Hung


class TestMultiProcContinuousHarness(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.Fake, cls.Hung = _classes()

    # Targets of spawned processes, which pickle them by qualified name

    @staticmethod
    def _sleep(*args):
        time.sleep(1000)

    @staticmethod
    def _exit_immediately(*args):
        os._exit(1)

    @staticmethod
    def _exit_after_put(q):
        q.put("done")

    @staticmethod
    def _put_and_sleep(q, rv, delay=0.0):
        time.sleep(delay)
        q.put(rv)
        time.sleep(1000)

    def _wait(self, results):
        # results holds each rank's result in the order the ranks stopped
        self.Fake.poison_pill = False
        t = self.Fake("test_x")
        t.rank = t.MAIN_PROCESS_RANK
        rvs = {i: t.id() if r == "ok" else r for i, r in enumerate(results)}
        with patch.object(self.Fake, "_wait_for_workers", lambda self: rvs):
            t.test_x()

    def _start(self, targets):
        # One worker per (target, *args); its completion queue comes first
        ctx = multiprocessing.get_context("spawn")
        t = self.Fake("test_x")
        t.processes, t.completion_queues = [], []
        for target, *args in targets:
            q = ctx.Queue()
            p = ctx.Process(target=target, args=(q, *args), daemon=True)
            p.start()
            t.processes.append(p)
            t.completion_queues.append(q)

        def stop():
            for p in t.processes:
                p.kill()
                p.join()

        self.addCleanup(stop)
        return t

    def test_failure_beats_skip(self):
        for results in (
            [unittest.SkipTest("s"), ValueError("v")],
            [ValueError("v"), unittest.SkipTest("s")],
        ):
            with self.assertRaises(ValueError):
                self._wait(results)
            self.assertTrue(self.Fake.poison_pill)

    def test_wrong_result_is_failure(self):
        with self.assertRaisesRegex(AssertionError, "Expected rv"):
            self._wait(["other", unittest.SkipTest("s")])
        self.assertTrue(self.Fake.poison_pill)

    def test_skip(self):
        with self.assertRaises(unittest.SkipTest):
            self._wait([unittest.SkipTest("s"), "ok"])
        self.assertFalse(self.Fake.poison_pill)

    def test_pass(self):
        self._wait(["ok", "ok"])
        self.assertFalse(self.Fake.poison_pill)

    def test_poison_pill_not_inherited(self):
        # A failure in a base test class must not skip a subclass's tests.
        Sub = type("Sub", (self.Fake,), {"task_queues": []})
        self.Fake.poison_pill = True
        try:
            with patch.object(Sub, "_ensure_processes_spawned"):
                Sub("test_x").setUp()
                Sub.poison_pill = True
                with self.assertRaisesRegex(unittest.SkipTest, "Previous test failed"):
                    Sub("test_x").setUp()
        finally:
            self.Fake.poison_pill = False

    def test_root_cause_beats_generic_crash(self):
        with self.assertRaisesRegex(ValueError, "root cause"):
            self._wait([RuntimeError("Exited with -6"), ValueError("root cause")])
        self.assertTrue(self.Fake.poison_pill)

    def test_root_cause_beats_killed_rank(self):
        t = self._start([(self._sleep,), (self._put_and_sleep, ValueError("v"))])
        with patch.object(t, "failure_grace_seconds", 1.0):
            killed = t._wait_for_workers()[0]
        with self.assertRaisesRegex(ValueError, "root cause"):
            self._wait([killed, ValueError("root cause")])

    def test_wait_for_workers_collects_every_rank(self):
        tid = self.Fake("test_x").id()
        t = self._start([(self._put_and_sleep, tid), (self._put_and_sleep, tid, 1.0)])
        self.assertEqual(t._wait_for_workers(), {0: tid, 1: tid})

    def test_failure_kills_blocked_ranks(self):
        t = self._start([(self._sleep,), (self._put_and_sleep, ValueError("v"))])
        with patch.object(t, "failure_grace_seconds", 1.0):
            results = t._wait_for_workers()
        self.assertEqual(list(results), [1, 0])
        self.assertIsInstance(results[1], ValueError)
        self.assertRegex(str(results[0]), "killed while still running after rank 1")
        self.assertFalse(t.processes[0].is_alive())

    def test_skip_does_not_kill_slower_ranks(self):
        tid = self.Fake("test_x").id()
        skip = unittest.SkipTest("s")
        t = self._start([(self._put_and_sleep, skip), (self._put_and_sleep, tid, 2.0)])
        with patch.object(t, "failure_grace_seconds", 0.5):
            results = t._wait_for_workers()
        self.assertEqual(results[1], tid)

    def test_retrieve_result_detects_dead_worker_quickly(self):
        ctx = multiprocessing.get_context("spawn")
        q = ctx.Queue()
        p = ctx.Process(target=self._exit_immediately, daemon=True)
        p.start()
        p.join()
        start = time.monotonic()
        rv = cd.retrieve_result_from_completion_queue(p, q, timeout=300)
        elapsed = time.monotonic() - start
        self.assertIsInstance(rv, RuntimeError)
        self.assertIn("Exited with 1", str(rv))
        # Must not sleep for timeout // 4 (75s) when worker is already dead.
        self.assertLess(elapsed, 2.0)

    def test_retrieve_result_returns_queued_item_after_exit(self):
        ctx = multiprocessing.get_context("spawn")
        q = ctx.Queue()
        p = ctx.Process(target=self._exit_after_put, args=(q,), daemon=True)
        p.start()
        p.join()
        rv = cd.retrieve_result_from_completion_queue(p, q, timeout=30)
        self.assertEqual(rv, "done")

    def test_teardown_kills_hung_ranks(self):
        ctx = multiprocessing.get_context("spawn")
        procs = [ctx.Process(target=self._sleep, daemon=True) for _ in range(3)]
        for p in procs:
            p.start()
        self.Hung._processes_spawned = True
        self.Hung.processes = procs
        self.Hung.task_queues = []
        self.Hung.rdvz_file = "/nonexistent"
        start = time.monotonic()
        with patch.object(cd, "TIMEOUT_DEFAULT", 2):
            with self.assertRaisesRegex(
                RuntimeError, r"ranks \[0, 1, 2\] did not exit"
            ):
                self.Hung.tearDownClass()
        # One shared deadline, not one per rank.
        self.assertLess(time.monotonic() - start, 5)
        for p in procs:
            self.assertFalse(p.is_alive())

    def test_teardown_aborts_after_failure(self):
        # After a failure the workers are told to abort their process groups,
        # not to destroy them gracefully, which can wait on the failed rank.
        class Q:
            def __init__(self):
                self.items = []

            def put(self, x):
                self.items.append(x)

        for poison_pill, expected in ((False, None), (True, cd._ABORT_AND_EXIT)):
            Sub = type("Sub", (self.Hung,), {})
            Sub._processes_spawned = True
            Sub.poison_pill = poison_pill
            Sub.processes = []
            Sub.task_queues = [Q(), Q()]
            Sub.rdvz_file = "/nonexistent"
            Sub.tearDownClass()
            self.assertEqual([q.items for q in Sub.task_queues], [[expected]] * 2)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_one_rank_failure_exits_quickly(self):
        # A rank that fails must not leave the others hung in process group
        # teardown until the class timeout, which hides the real failure.
        timeout = 60
        with tempfile.TemporaryDirectory() as d:
            script = os.path.join(d, "one_rank_fails.py")
            with open(script, "w") as f:
                f.write(_ONE_RANK_FAILS)
            env = dict(os.environ, DISTRIBUTED_TESTS_DEFAULT_TIMEOUT=str(timeout))
            start = time.monotonic()
            proc = subprocess.run(
                [sys.executable, script],
                cwd=d,
                env=env,
                capture_output=True,
                text=True,
                timeout=2 * timeout + 60,
            )
            elapsed = time.monotonic() - start
        out = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0, out)
        self.assertIn("rank 1 failed on purpose", out)
        self.assertNotIn("did not exit within", out)
        self.assertLess(elapsed, timeout, out)


if __name__ == "__main__":
    run_tests()
