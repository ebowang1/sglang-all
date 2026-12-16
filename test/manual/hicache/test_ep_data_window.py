"""CPU tests for P2 marker ordering, fallback and isolated source generation."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]


def load(file):
    spec = importlib.util.spec_from_file_location(file.stem, file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


policy = load(ROOT / "python/sglang/srt/mem_cache/prefill_ep_qos.py")
builder = load(ROOT / "sglang-run/loc-PD/patch_deepep_window.py")


class DataWindow(unittest.TestCase):
    def test_both_paths(self):
        for shared in (0, 0x2000):
            signal = Mock()
            signal.data_window_args.return_value = (0x1000, shared, 5)
            trace = []
            native = SimpleNamespace(set_data_window=lambda *a: trace.append(a))
            producer = object()
            event = SimpleNamespace(current_stream_wait=lambda: trace.append("join"))

            def core(x, prev):
                self.assertIs(prev, producer)
                trace.append("op")
                return x, event

            with patch.object(policy, "_DATA_WINDOW", True), patch.dict(
                sys.modules, deep_ep_cpp=native
            ):
                policy.prearm_read_window(signal)
                ret = policy.run_with_completion(signal, producer, None, core, 123)
            self.assertEqual(ret[0], 123)
            self.assertEqual(trace, [(4096, shared, 5), "op", "join", (0, 0, 0)])
            signal.arm_reads.assert_not_called()
            signal.write.assert_not_called()

    def test_unwind(self):
        signal = Mock()
        signal.data_window_args.return_value = (100, 200, 1)
        bind = Mock()
        with patch.object(policy, "_DATA_WINDOW", True), patch.dict(
            sys.modules, deep_ep_cpp=SimpleNamespace(set_data_window=bind)
        ):
            with self.assertRaisesRegex(RuntimeError, "submit"):
                policy.run_with_completion(
                    signal, None, Mock(), Mock(side_effect=RuntimeError("submit"))
                )
        bind.assert_called_with(0, 0, 0)

    def test_outer(self):
        sig = Mock()
        with patch.object(policy, "_DATA_WINDOW", False):
            policy.prearm_read_window(sig)
            sig.arm_reads.assert_called_once()

    def test_native_order(self):
        cpp = """namespace deep_ep {
Buffer::internode_dispatch() {
    internode::cached_notify();
    internode::notify_dispatch();
    internode::dispatch(comm_stream);
    EventHandle(comm_stream);
}
Buffer::internode_combine() {
    internode::cached_notify();
    internode::combine(comm_stream);
    EventHandle(comm_stream);
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}"""
        patched, cu = builder.inject(cpp, "")
        self.assertIn("ep_qos_mark<<<1, 1, 0, stream>>>", cu)
        for op in ("dispatch", "combine"):
            block = patched.split("Buffer::internode_" + op)[1].split("EventHandle")[0]
            pause = block.index("qos_window.publish(comm_stream, true)")
            call = block.index("internode::" + op + "(")
            self.assertLess(block.rindex("notify"), pause)
            self.assertLess(pause, call)
            self.assertEqual(block[call:].count("publish(comm_stream, false)"), 2)
        with self.assertRaises(ValueError):
            builder.inject(patched, cu)
        with self.assertRaises(ValueError):
            builder.inject(cpp.replace("notify_dispatch", "unknown"), "")


if __name__ == "__main__":
    unittest.main()
