"""Dependency-free control-plane tests, runnable even on hosts without PyTorch."""

import importlib.util
import unittest
from contextvars import Context
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch


# Import the real policy without initializing the GPU serving package.
_ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location(
    "prefill_ep_qos", _ROOT / "python/sglang/srt/mem_cache/prefill_ep_qos.py"
)
qos = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qos)


def settings(**overrides):
    defaults = dict(
        enable_prefill_ep_qos=True,
        device="cuda",
        enable_hierarchical_cache=True,
        disable_radix_cache=False,
        hicache_io_backend="kernel",
        hicache_mem_layout="layer_first",
        moe_a2a_backend="deepep",
        deepep_mode="auto",
        disaggregation_mode="null",
        enable_pdmux=False,
        enable_two_batch_overlap=False,
        enable_single_batch_overlap=False,
        speculative_algorithm=None,
        cuda_graph_config=SimpleNamespace(prefill=SimpleNamespace(backend="disabled")),
    )
    return SimpleNamespace(**(defaults | overrides))


class TestConfig(unittest.TestCase):
    def test_off_does_not_require_any_backend_settings(self):
        qos.validate_config(SimpleNamespace(enable_prefill_ep_qos=False))

    def test_supported_settings_are_not_rewritten(self):
        for layout in ("layer_first", "page_first"):
            for mode in ("normal", "auto"):
                args = settings(hicache_mem_layout=layout, deepep_mode=mode)
                before = repr(args)
                qos.validate_config(args)
                self.assertEqual(repr(args), before)

    def test_incompatible_combinations_are_rejected(self):
        for name, value in {
            "device": "cpu",
            "enable_hierarchical_cache": False,
            "disable_radix_cache": True,
            "hicache_io_backend": "direct",
            "hicache_mem_layout": "page_first_direct",
            "moe_a2a_backend": "mooncake",
            "deepep_mode": "low_latency",
            "disaggregation_mode": "decode",
            "enable_pdmux": True,
            "enable_two_batch_overlap": True,
            "enable_single_batch_overlap": True,
            "speculative_algorithm": "EAGLE",
            "cuda_graph_config": SimpleNamespace(
                prefill=SimpleNamespace(backend="breakable")
            ),
        }.items():
            with self.subTest(name=name), self.assertRaisesRegex(
                ValueError, "prefill-ep-qos"
            ):
                qos.validate_config(settings(**{name: value}))


class TestWindow(unittest.TestCase):
    def test_disabled_registry_does_not_import_torch(self):
        with patch.dict(qos._signals, {}, clear=True), patch.dict("sys.modules", torch=None):
            self.assertIsNone(qos.registered_signal("cuda"))
            self.assertIsNone(qos.active_signal())

    def test_one_slot_per_device_and_current_device_lookup(self):
        def device(value, index=None):
            kind, _, ordinal = str(value).partition(":")
            return SimpleNamespace(type=kind, index=int(ordinal) if ordinal else index)

        torch = SimpleNamespace(
            device=device,
            version=SimpleNamespace(cuda="12.8"),
            cuda=SimpleNamespace(current_device=lambda: 1),
        )
        factory = Mock(side_effect=lambda dev: object())
        modules = {
            "torch": torch,
            "sglang.jit_kernel.hicache_qos": SimpleNamespace(HiCacheQosSignal=factory),
        }
        with patch.dict("sys.modules", modules), patch.dict(qos._signals, {}, clear=True):
            zero = qos.initialize_signal("cuda", 0)
            one = qos.initialize_signal("cuda:1", 1)
            self.assertIs(qos.initialize_signal("cuda", 0), zero)
            self.assertIsNot(one, zero)
            self.assertIs(qos.registered_signal("cuda:0"), zero)
            self.assertIs(qos.registered_signal("cuda"), one)
            self.assertIsNone(qos.registered_signal("cpu"))
            with self.assertRaises(RuntimeError):
                qos.initialize_signal("cuda:1", 0)
            self.assertEqual(factory.call_count, 2)

    def test_uninitialized_enabled_scope_is_not_silently_ignored(self):
        with patch.dict(qos._signals, {}, clear=True), self.assertRaises(RuntimeError):
            with qos.prefill_forward_scope(1):
                self.fail("unreachable")

    def test_device_and_forward_context_are_isolated(self):
        first, second = object(), object()
        with patch.dict(qos._signals, {0: first, 1: second}), qos.prefill_forward_scope(0):
            self.assertIs(qos.active_signal(), first)
            self.assertIsNone(Context().run(qos.active_signal))
            with self.assertRaises(LookupError), qos.prefill_forward_scope(1):
                self.assertIs(qos.active_signal(), second)
                raise LookupError()
            self.assertIs(qos.active_signal(), first)
        self.assertIsNone(qos.active_signal())

    def test_markers_bracket_each_ep_not_the_expert_compute(self):
        operations = MagicMock()
        with qos.communication_window(operations):
            operations.dispatch()
            operations.stream_wait()
        operations.expert_compute()
        with qos.communication_window(operations):
            operations.combine()
            operations.stream_wait()
        self.assertEqual(
            operations.mock_calls,
            [
                call.write(True),
                call.dispatch(),
                call.stream_wait(),
                call.write(False),
                call.expert_compute(),
                call.write(True),
                call.combine(),
                call.stream_wait(),
                call.write(False),
            ],
        )

    def test_async_completion_orders_the_two_streams(self):
        ops = MagicMock()
        captured = object()
        ops.capture.return_value = captured
        result = (object(), ops.completion)
        ops.submit.return_value = result
        actual = qos.run_with_completion(ops, ops.producer, ops.capture, ops.submit, 42)
        self.assertIs(actual, result)
        self.assertEqual(
            ops.mock_calls,
            [
                call.producer.current_stream_wait(),
                call.write(True),
                call.capture(),
                call.submit(42, captured),
                call.completion.current_stream_wait(),
                call.write(False),
            ],
        )

    def test_completion_failure_releases_before_propagating(self):
        ops = MagicMock()
        ops.submit.return_value = (ops.completion,)
        ops.completion.current_stream_wait.side_effect = RuntimeError("failed join")
        with self.assertRaisesRegex(RuntimeError, "failed join"):
            qos.run_with_completion(ops, None, ops.capture, ops.submit)
        self.assertEqual(ops.mock_calls[-1], call.write(False))

    def test_pause_and_communication_exceptions_release_the_slot(self):
        for marker_failure in (False, True):
            with self.subTest(marker_failure=marker_failure):
                signal = Mock()
                if marker_failure:
                    signal.write.side_effect = [RuntimeError("marker"), None]
                with self.assertRaises(RuntimeError), qos.communication_window(signal):
                    raise RuntimeError("dispatch")
                self.assertEqual(signal.write.call_args_list, [call(True), call(False)])


if __name__ == "__main__":
    unittest.main()
