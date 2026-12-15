import importlib.util
import sys
import unittest
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[3]


def load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class DropFirstAckAgent:
    def __init__(self, base):
        self.base = base
        self.dropped = False

    def handle_credit_message(self, message):
        response = self.base(message)
        if message.get("type") == "GRANT" and not self.dropped:
            self.dropped = True
            raise ConnectionAbortedError("simulated ACK loss")
        return response


class TestPdCreditControl(unittest.TestCase):
    def setUp(self):
        self.control = load_module(
            "pd_credit_control",
            "python/sglang/srt/disaggregation/pd_credit_control.py",
        )
        self.gate_module = load_module(
            "pd_credit_gate", "python/sglang/srt/disaggregation/pd_credit_gate.py"
        )
        self.gate = self.gate_module.PdCreditGate(
            chunk_bytes=4, max_block_seconds=0.01
        )
        self.agent = self.control.PdCreditAgent(self.gate, timeout=0.2)
        self.controller = self.control.PdCreditController(timeout=0.2)
        self.session = "decode-a:2345"
        self.controller.register_target(self.session, *self.agent.address)

    def tearDown(self):
        self.controller.close()
        self.agent.close()

    def test_grant_revoke_and_ping(self):
        self.assertTrue(self.controller.grant(self.session, 100, 1000))
        self.assertEqual(self.gate.snapshot(self.session)["remaining_bytes"], 100)
        self.assertTrue(self.controller.revoke(self.session))
        self.assertTrue(self.gate.snapshot(self.session)["revoked"])
        self.assertTrue(self.controller.ping(self.session))

    def test_reconnect_after_agent_restart(self):
        self.controller.close()
        self.agent.close()
        self.agent = self.control.PdCreditAgent(self.gate, timeout=0.2)
        self.controller.register_target(self.session, *self.agent.address)
        self.assertTrue(self.controller.grant(self.session, 100, 1000))

        self.agent.close()
        with self.assertRaises(self.control.PdCreditProtocolError):
            self.controller.revoke(self.session)
        self.controller.unregister_target(self.session, *self.agent.address)
        self.agent = self.control.PdCreditAgent(self.gate, timeout=0.2)
        self.controller.register_target(self.session, *self.agent.address)
        self.assertTrue(self.controller.grant(self.session, 100, 1000))

    def test_lost_ack_does_not_retry_same_epoch(self):
        self.agent.close()
        self.controller.unregister_target(self.session, *self.agent.address)
        self.agent = self.control.PdCreditAgent(self.gate, timeout=0.2)
        original_handler = self.agent.handle_credit_message
        self.agent.handle_credit_message = DropFirstAckAgent(original_handler).handle_credit_message
        self.controller.register_target(self.session, *self.agent.address)
        with self.assertRaises(self.control.PdCreditProtocolError):
            self.controller.grant(self.session, 100, 1000)
        self.assertEqual(self.gate.snapshot(self.session)["remaining_bytes"], 100)
        self.assertTrue(self.controller.grant(self.session, 100, 1000))
        self.assertEqual(self.gate.snapshot(self.session)["remaining_bytes"], 100)

    def test_fanout_to_multiple_prefill_agents(self):
        gate_b = self.gate_module.PdCreditGate(
            chunk_bytes=4, max_block_seconds=0.01
        )
        agent_b = self.control.PdCreditAgent(gate_b, timeout=0.2)
        try:
            self.controller.register_target(self.session, *agent_b.address)
            self.assertTrue(self.controller.grant(self.session, 100, 1000))
            self.assertEqual(self.gate.snapshot(self.session)["remaining_bytes"], 100)
            self.assertEqual(gate_b.snapshot(self.session)["remaining_bytes"], 100)
            self.assertTrue(self.controller.revoke(self.session))
            self.assertTrue(self.gate.snapshot(self.session)["revoked"])
            self.assertTrue(gate_b.snapshot(self.session)["revoked"])
        finally:
            agent_b.close()

    def test_reset_allows_new_controller_epoch(self):
        self.assertTrue(self.controller.grant(self.session, 100, 1000))
        self.controller.reset(self.session)
        self.assertEqual(self.gate.snapshot(self.session)["epoch"], -1)
        self.assertTrue(self.controller.grant(self.session, 100, 1000))

    def test_invalid_frame_is_an_agent_error(self):
        connection = self.control.PdCreditConnection(*self.agent.address, timeout=0.2)
        with self.assertRaises(self.control.PdCreditProtocolError):
            connection.request(
                {
                    "type": "GRANT",
                    "session": "",
                    "epoch": 1,
                    "credit_bytes": 100,
                    "valid_for_ms": 1000,
                }
        )
        connection.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
