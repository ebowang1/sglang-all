import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


_ROOT = Path(__file__).resolve().parents[3]


def load(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class TestPdCreditRuntime(unittest.TestCase):
    def setUp(self):
        decode = load(
            "decode_pd_credit", "python/sglang/srt/disaggregation/decode_pd_credit.py"
        )
        control = load(
            "pd_credit_control", "python/sglang/srt/disaggregation/pd_credit_control.py"
        )
        gate = load(
            "pd_credit_gate", "python/sglang/srt/disaggregation/pd_credit_gate.py"
        )
        with patch.dict(
            "sys.modules",
            {
                "sglang": types.ModuleType("sglang"),
                "sglang.srt": types.ModuleType("sglang.srt"),
                "sglang.srt.disaggregation": types.ModuleType(
                    "sglang.srt.disaggregation"
                ),
                "sglang.srt.disaggregation.decode_pd_credit": decode,
                "sglang.srt.disaggregation.pd_credit_control": control,
                "sglang.srt.disaggregation.pd_credit_gate": gate,
            },
        ):
            self.runtime = load(
                "pd_credit_runtime",
                "python/sglang/srt/disaggregation/pd_credit_runtime.py",
            )

    def test_parse_targets(self):
        self.assertEqual(
            self.runtime.parse_targets("p0:19090,p1:19091"),
            [("p0", 19090), ("p1", 19091)],
        )
        with self.assertRaises(ValueError):
            self.runtime.parse_targets("missing-port")

    def test_validate_config_requires_decode_targets(self):
        args = types.SimpleNamespace(
            enable_pd_rdma_credit=True,
            disaggregation_mode="decode",
            disaggregation_transfer_backend="mooncake",
            pd_credit_port=19090,
            pd_credit_targets=None,
        )
        with self.assertRaisesRegex(ValueError, "pd-credit-targets"):
            self.runtime.validate_config(args)

    def test_create_decode_credit_registers_all_targets(self):
        kv_manager = types.SimpleNamespace(
            get_session_id=lambda: "decode-a:2345",
            kv_args=types.SimpleNamespace(gpu_id=None),
        )
        credit = self.runtime.create_decode_credit(
            kv_manager, "p0:19090,p1:19091"
        )
        self.assertEqual(
            set(credit.controller._connections["decode-a:2345"]),
            {("p0", 19090), ("p1", 19091)},
        )
        credit.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
