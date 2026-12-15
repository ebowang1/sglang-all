import concurrent.futures
import importlib.util
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch


_ROOT = Path(__file__).resolve().parents[3]


def load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FakeRawEngine:
    def __init__(self, on_write=None, rc=0):
        self.calls = []
        self.on_write = on_write
        self.rc = rc

    def transfer_sync_write(self, session, buffer, peer_address, length):
        return self.batch_transfer_sync_write(
            session, [buffer], [peer_address], [length]
        )

    def batch_transfer_sync_write(self, session, buffers, peer_addresses, lengths):
        self.calls.append((session, buffers[0], peer_addresses[0], lengths[0]))
        if self.on_write is not None:
            self.on_write(self.calls[-1])
        return self.rc


class TestPdCreditGate(unittest.TestCase):
    def setUp(self):
        self.module = load_module(
            "pd_credit_gate", "python/sglang/srt/disaggregation/pd_credit_gate.py"
        )

    def gate(self, chunk=4, max_block=0.01):
        return self.module.PdCreditGate(
            chunk_bytes=chunk, max_block_seconds=max_block
        )

    def test_grant_chunks_and_preserves_order(self):
        gate = self.gate()
        gate.grant("decode", 1, 12, 1.0)
        raw = FakeRawEngine()
        rc = gate.batch_transfer_sync_write(
            raw, "decode", [1000, 2000], [3000, 4000], [6, 6]
        )
        self.assertEqual(rc, 0)
        self.assertEqual(
            raw.calls,
            [
                ("decode", 1000, 3000, 4),
                ("decode", 1004, 3004, 2),
                ("decode", 2000, 4000, 4),
                ("decode", 2004, 4004, 2),
            ],
        )
        state = gate.snapshot("decode")
        self.assertEqual(state["remaining_bytes"], 0)
        self.assertEqual(state["fail_open_count"], 0)

    def test_revoke_waits_for_new_grant(self):
        gate = self.gate(max_block=1.0)
        gate.grant("decode", 1, 100, 1.0)
        raw = FakeRawEngine(on_write=lambda _: gate.revoke("decode", 2))
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                gate.batch_transfer_sync_write,
                raw,
                "decode",
                [1000],
                [3000],
                [12],
            )
            time.sleep(0.05)
            self.assertEqual(len(raw.calls), 1)
            self.assertFalse(future.done())
            gate.grant("decode", 3, 100, 1.0)
            self.assertEqual(future.result(timeout=1.0), 0)
        self.assertEqual([call[3] for call in raw.calls], [4, 4, 4])
        self.assertEqual(gate.snapshot("decode")["fail_open_count"], 0)

    def test_stale_epochs_are_ignored(self):
        gate = self.gate()
        self.assertTrue(gate.grant("decode", 10, 100, 1.0))
        self.assertFalse(gate.grant("decode", 9, 100, 1.0))
        self.assertTrue(gate.revoke("decode", 11))
        self.assertFalse(gate.grant("decode", 10, 100, 1.0))
        self.assertEqual(gate.snapshot("decode")["epoch"], 11)
        self.assertTrue(gate.snapshot("decode")["revoked"])
        self.assertTrue(gate.grant("decode", 12, 100, 1.0))

    def test_expired_lease_fails_open_after_watchdog(self):
        gate = self.gate(max_block=0.01)
        gate.grant("decode", 1, 100, 0.01)
        time.sleep(0.02)
        raw = FakeRawEngine()
        self.assertEqual(gate.transfer_sync_write(raw, "decode", 1000, 3000, 4), 0)
        self.assertEqual(raw.calls[0][3], 4)
        self.assertEqual(gate.snapshot("decode")["fail_open_count"], 1)

    def test_new_target_starts_blocked_but_other_target_runs(self):
        gate = self.gate(max_block=0.02)
        gate.grant("decode-b", 1, 100, 1.0)
        raw = FakeRawEngine()
        self.assertEqual(gate.transfer_sync_write(raw, "decode-b", 1000, 3000, 4), 0)
        self.assertEqual(gate.transfer_sync_write(raw, "decode-a", 2000, 4000, 4), 0)
        self.assertEqual(len(raw.calls), 2)
        self.assertEqual(gate.snapshot("decode-a")["fail_open_count"], 1)
        self.assertEqual(gate.snapshot("decode-b")["fail_open_count"], 1)

    def test_unlisted_sessions_bypass_only_until_registered(self):
        gate = self.module.PdCreditGate(
            chunk_bytes=4, max_block_seconds=0.01, allow_unlisted=True
        )
        raw = FakeRawEngine()
        self.assertEqual(gate.transfer_sync_write(raw, "other", 1000, 3000, 4), 0)
        gate.register_target("decode")
        self.assertEqual(gate.transfer_sync_write(raw, "decode", 1000, 3000, 4), 0)
        self.assertEqual(gate.snapshot("decode")["fail_open_count"], 1)

    def test_reset_allows_new_controller_epoch(self):
        gate = self.gate()
        gate.grant("decode", 100, 100, 1.0)
        gate.reset("decode")
        self.assertEqual(gate.snapshot("decode")["epoch"], -1)
        self.assertTrue(gate.snapshot("decode")["revoked"])
        self.assertTrue(gate.grant("decode", 1, 100, 1.0))

    def test_transfer_failure_does_not_refund_reserved_credit(self):
        gate = self.gate()
        gate.grant("decode", 1, 100, 1.0)
        raw = FakeRawEngine(rc=-1)
        self.assertEqual(gate.transfer_sync_write(raw, "decode", 1000, 3000, 4), -1)
        self.assertEqual(gate.snapshot("decode")["remaining_bytes"], 96)

    def test_wrapper_uses_credit_gate_when_enabled(self):
        wrapper_module = self._load_wrapper()
        gate = self.gate()
        gate.grant("decode", 1, 100, 1.0)
        raw = FakeRawEngine()
        wrapper = object.__new__(wrapper_module.MooncakeTransferEngine)
        wrapper.engine = raw
        wrapper.set_pd_credit_gate(gate)
        self.assertEqual(wrapper.transfer_sync("decode", 1000, 3000, 8), 0)
        self.assertEqual(wrapper.batch_transfer_sync("decode", [2000], [4000], [4]), 0)
        self.assertEqual([call[3] for call in raw.calls], [4, 4, 4])

    def _load_wrapper(self):
        environ = types.ModuleType("sglang.srt.environ")
        environ.envs = types.SimpleNamespace()
        network = types.ModuleType("sglang.srt.utils.network")
        network.NetworkAddress = object
        network.get_free_port = lambda: 0
        with patch.dict(
            "sys.modules",
            {
                "sglang": types.ModuleType("sglang"),
                "sglang.srt": types.ModuleType("sglang.srt"),
                "sglang.srt.environ": environ,
                "sglang.srt.utils": types.ModuleType("sglang.srt.utils"),
                "sglang.srt.utils.network": network,
            },
        ):
            return load_module(
                "mooncake_transfer_engine",
                "python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
