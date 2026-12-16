import importlib.util
import sys
import time
import unittest
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[3]


def load_module():
    path = _ROOT / "python/sglang/srt/disaggregation/decode_pd_credit.py"
    spec = importlib.util.spec_from_file_location("decode_pd_credit", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeController:
    def __init__(self):
        self.grants = []
        self.revokes = []
        self.closed = False

    def grant(self, session, credit_bytes, valid_for_ms):
        self.grants.append((session, credit_bytes, valid_for_ms))
        return True

    def revoke(self, session):
        self.revokes.append(session)
        return True

    def reset(self, session):
        return True

    def close(self):
        self.closed = True


class FakeEvent:
    def __init__(self, done=False, error=None):
        self.done = done
        self.error = error

    def query(self):
        if self.error is not None:
            raise self.error
        return self.done


def wait_until(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.001)
    raise AssertionError("condition was not met before timeout")


class TestDecodePdCredit(unittest.TestCase):
    def setUp(self):
        self.module = load_module()
        self.controller = FakeController()
        self.credit = self.module.DecodePdCredit(
            self.controller,
            "decode-a:2345",
            grant_bytes=1024,
            valid_for_ms=100000,
            poll_interval=0.0001,
        )
        self.credit.start()

    def tearDown(self):
        self.credit.close()

    def test_overlapping_forward_steps_do_not_grant_early(self):
        first = self.credit.enter_forward()
        second = self.credit.enter_forward()
        self.assertEqual(len(self.controller.revokes), 1)
        self.credit.complete_forward(first, FakeEvent(done=True))
        wait_until(lambda: first not in self.credit.snapshot()["forward_steps"])
        self.assertEqual(len(self.controller.grants), 1)
        self.credit.complete_forward(second, FakeEvent(done=True))
        wait_until(lambda: len(self.controller.grants) == 2)

    def test_swap_out_and_forward_reasons_are_united(self):
        forward = self.credit.enter_forward()
        swap = self.credit.enter_swap_out()
        self.credit.complete_forward(forward, FakeEvent(done=True))
        wait_until(lambda: forward not in self.credit.snapshot()["forward_steps"])
        self.assertEqual(len(self.controller.grants), 1)
        self.credit.complete_swap_out(swap, FakeEvent(done=True))
        wait_until(lambda: len(self.controller.grants) == 2)

    def test_abort_restores_credit_when_no_reason_remains(self):
        step = self.credit.enter_forward()
        self.credit.abort_forward(step)
        self.assertEqual(len(self.controller.grants), 2)

    def test_refresh_lease(self):
        self.credit.refresh_lease()
        self.assertEqual(len(self.controller.grants), 2)

    def test_auto_refresh_prevents_lease_expiry(self):
        controller = FakeController()
        credit = self.module.DecodePdCredit(
            controller,
            "decode-b:3456",
            grant_bytes=1024,
            valid_for_ms=50,
            poll_interval=0.0001,
        )
        credit.start()
        try:
            wait_until(lambda: len(controller.grants) >= 3)
        finally:
            credit.close()

    def test_event_error_is_fail_open(self):
        step = self.credit.enter_forward()
        self.credit.complete_forward(step, FakeEvent(error=RuntimeError("event")))
        wait_until(lambda: len(self.controller.grants) == 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
