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

            with patch.multiple(policy, _DATA_WINDOW=True, _EARLY_READ=False), patch.dict(
                sys.modules, deep_ep_cpp=native
            ):
                policy.prearm_read_window(signal)
                ret = policy.run_with_completion(signal, producer, None, core, 123)
            self.assertEqual(ret[0], 123)
            self.assertEqual(trace, [(4096, shared, 5), "op", "join", (0, 0, 0)])
            signal.arm_reads.assert_not_called()
            signal.write.assert_not_called()

    def test_read_slot_precedes_layout_and_releases_after_join(self):
        for op in ("dispatch", "combine"):
            trace = []
            sig = Mock()
            sig.data_window_args.return_value = (111, 0, 1)
            sig.arm_reads.side_effect = lambda: trace.append("pause")
            sig.release_reads.side_effect = lambda: trace.append("release")
            prev = SimpleNamespace(current_stream_wait=lambda: trace.append("producer"))
            native = SimpleNamespace(set_data_window=lambda *a: trace.append(a))

            def capture():
                trace.append("capture")
                return "new-event"

            def core(event):
                self.assertEqual(event, "new-event")
                trace.append(op)
                return (SimpleNamespace(current_stream_wait=lambda: trace.append("join")),)

            with patch.multiple(policy, _DATA_WINDOW=True, _EARLY_READ=True), patch.dict(
                sys.modules, deep_ep_cpp=native
            ):
                policy.prearm_read_window(sig)
                policy.run_with_completion(sig, prev, capture, core)
            sig.data_window_args.assert_called_once_with(local_only=True)
            sig.write.assert_not_called()
            self.assertEqual(trace, [
                (111, 0, 1), "producer", "pause", "capture", op, "join",
                "release", (0, 0, 0),
            ])

    def test_early_read_failure_releases_and_unbinds(self):
        for failure in ("capture", "submit", "join"):
            sig = Mock()
            sig.data_window_args.return_value = (111, 0, 1)
            event = Mock()
            core = Mock(return_value=(event,))
            capture = Mock()
            fail = dict(capture=capture, submit=core, join=event.current_stream_wait)
            fail[failure].side_effect = RuntimeError(failure)
            bind = Mock()
            with patch.multiple(policy, _DATA_WINDOW=True, _EARLY_READ=True), patch.dict(
                sys.modules, deep_ep_cpp=SimpleNamespace(set_data_window=bind)
            ):
                with self.assertRaisesRegex(RuntimeError, failure):
                    policy.run_with_completion(sig, None, capture, core)
            sig.arm_reads.assert_called_once()
            sig.release_reads.assert_called_once()
            bind.assert_called_with(0, 0, 0)

    def test_sm_only_never_publishes_read_pause(self):
        sig = Mock(read_group=None)
        sig.data_window_args.return_value = (111, 0, 1)
        event, prev, capture = Mock(), Mock(), Mock()
        core = Mock(return_value=(event,))
        with patch.multiple(policy, _DATA_WINDOW=True, _EARLY_READ=True), patch.dict(
            sys.modules, deep_ep_cpp=SimpleNamespace(set_data_window=Mock())
        ):
            policy.run_with_completion(sig, prev, capture, core)
        core.assert_called_once_with(prev)
        sig.arm_reads.assert_not_called()
        sig.release_reads.assert_not_called()
        capture.assert_not_called()

    def test_unwind(self):
        signal = Mock()
        signal.data_window_args.return_value = (100, 200, 1)
        bind = Mock()
        with patch.multiple(policy, _DATA_WINDOW=True, _EARLY_READ=False), patch.dict(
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
