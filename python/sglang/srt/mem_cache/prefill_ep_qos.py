"""Rank-local coordination for eager Prefill DeepEP and HiCache L1/L2 copies.

No CUDA import, JIT, allocation, or device query is needed on the disabled path.
The registry deliberately owns the signal for the worker process lifetime: an
already queued copy on another stream can still reference it after a forward.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from sglang.jit_kernel.hicache_qos import HiCacheQosSignal
    from sglang.srt.server_args import ServerArgs


_WINDOW_MODE = os.environ.get("QOS_EP_WINDOW", "outer")
_DATA_WINDOW = _WINDOW_MODE in ("data", "early_read")
_EARLY_READ = _WINDOW_MODE == "early_read"
_signals: dict[int, HiCacheQosSignal] = {}
_init_lock = Lock()
_forward_signal: ContextVar[HiCacheQosSignal | None] = ContextVar(
    "prefill_ep_qos_forward_signal", default=None
)


def eligible_ep_collective(modes, mode):
    """Require global evidence of eager prefill work, including padded ranks."""
    prefill = (mode.EXTEND, mode.MIXED)
    allowed = (*prefill, mode.DECODE, mode.IDLE)
    return any(m in prefill for m in modes) and all(m in allowed for m in modes)


def validate_config(args: ServerArgs) -> None:
    """Validate effective (already normalized) settings; never change EP routing."""
    if not args.enable_prefill_ep_qos:
        return
    if args.device != "cuda":
        raise ValueError("--enable-prefill-ep-qos requires NVIDIA CUDA")
    if not args.enable_hierarchical_cache or args.disable_radix_cache:
        raise ValueError("--enable-prefill-ep-qos requires prefix caching and HiCache")
    if args.hicache_io_backend != "kernel" or args.hicache_mem_layout not in (
        "layer_first",
        "page_first",
    ):
        raise ValueError(
            "--enable-prefill-ep-qos requires HiCache kernel I/O with "
            "layer_first or page_first layout"
        )
    if args.moe_a2a_backend != "deepep" or args.deepep_mode not in ("auto", "normal"):
        raise ValueError("--enable-prefill-ep-qos requires DeepEP normal or auto mode")
    if args.disaggregation_mode == "decode" or args.enable_pdmux:
        raise ValueError(
            "--enable-prefill-ep-qos requires a Prefill-capable worker without PD multiplexing"
        )
    if args.enable_two_batch_overlap or args.enable_single_batch_overlap:
        raise ValueError("--enable-prefill-ep-qos does not support TBO or SBO")
    if args.speculative_algorithm is not None:
        raise ValueError("--enable-prefill-ep-qos does not cover draft KV pools")
    if args.cuda_graph_config.prefill.backend != "disabled":
        raise ValueError(
            "--enable-prefill-ep-qos requires eager Prefill; "
            "set --cuda-graph-backend-prefill disabled (Decode graphs need not be disabled)"
        )


def initialize_signal(device: str, gpu_id: int) -> HiCacheQosSignal:
    import torch

    from sglang.jit_kernel.hicache_qos import HiCacheQosSignal

    dev = torch.device(device)
    if (
        dev.type != "cuda"
        or torch.version.cuda is None
        or dev.index not in (None, gpu_id)
    ):
        raise RuntimeError(
            f"Prefill EP QoS requires an NVIDIA CUDA worker, got {dev} / GPU {gpu_id}"
        )
    with _init_lock:
        if gpu_id not in _signals:
            _signals[gpu_id] = HiCacheQosSignal(torch.device("cuda", gpu_id))
        return _signals[gpu_id]


def registered_signal(device) -> HiCacheQosSignal | None:
    if not _signals:
        return None
    if isinstance(device, int):
        return _signals.get(device)
    import torch

    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    return _signals.get(index)


@contextmanager
def prefill_forward_scope(device) -> Iterator[None]:
    signal = registered_signal(device)
    if signal is None:
        raise RuntimeError(f"Prefill EP QoS signal was not initialized on {device}")
    token = _forward_signal.set(signal)
    try:
        yield
    finally:
        _forward_signal.reset(token)
        # Also unwind an early READ marker if a hook failed before phase B.
        if getattr(signal, "read_group", None) is not None:
            signal.release_reads()


def prearm_read_window(signal) -> None:
    if signal is not None and not _DATA_WINDOW:
        signal.arm_reads()


def active_signal() -> HiCacheQosSignal | None:
    return _forward_signal.get()


@contextmanager
def communication_window(signal: HiCacheQosSignal) -> Iterator[None]:
    """Only entered on a single eager forward stream, around one normal EP op.

    Caller makes the EP stream depend on the pause and joins its completion
    before leaving the scope. Neither marker synchronizes the device or CPU.
    """
    try:
        signal.write(True)
        yield
    finally:
        signal.write(False)


def run_with_completion(signal, previous_event, capture_event, operation, *args):
    """Order an async DeepEP op returning ``(*outputs, completion_event)``."""
    if _DATA_WINDOW:
        from deep_ep_cpp import set_data_window

        # Phase B runs after buffer setup and hooks. In early_read mode the
        # producer stream owns the READ slot; native markers own only SM.
        early = _EARLY_READ and signal.read_group is not None
        binding = (
            signal.data_window_args(local_only=True)
            if early
            else signal.data_window_args()
        )
        set_data_window(*binding)
        try:
            if early:
                if previous_event is not None:
                    previous_event.current_stream_wait()
                signal.arm_reads()
                # The old event was captured before PAUSE. Order the layout
                # (or cached_notify for Combine) behind a fresh event.
                event = capture_event()
            else:
                event = previous_event if previous_event is not None else capture_event()
            result = operation(*args, event)
            result[-1].current_stream_wait()
            return result
        finally:
            try:
                if early:
                    # On success this is ordered after the data kernel and its
                    # SM release. On a submission failure, fail open.
                    signal.release_reads()
            finally:
                set_data_window(0, 0, 0)
    if previous_event is not None:
        previous_event.current_stream_wait()
    with communication_window(signal):
        # A previously captured event does not order the new PAUSE on the internal
        # communication stream. Capture its replacement *after* writing the marker.
        result = operation(*args, capture_event())
        result[-1].current_stream_wait()
    return result
