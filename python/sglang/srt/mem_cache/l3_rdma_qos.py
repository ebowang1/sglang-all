"""Mooncake L3 RDMA READ control sharing the Prefill EP window signal.

The C++ watcher lives on the exact TransferEngine passed to MooncakeStore. This
module only owns registration and lifetime; it does not issue transfers.
"""

from __future__ import annotations

import atexit
import logging
from threading import Lock

logger = logging.getLogger(__name__)
_engines = {}
_lock = Lock()


def validate_config(args) -> None:
    if not args.enable_hicache_l3_rdma_qos:
        return
    if args.device != "cuda":
        raise ValueError("--enable-hicache-l3-rdma-qos requires NVIDIA CUDA")
    if not args.enable_hierarchical_cache or args.hicache_storage_backend != "mooncake":
        raise ValueError(
            "--enable-hicache-l3-rdma-qos requires HiCache Mooncake L3 storage"
        )
    if args.moe_a2a_backend != "deepep" or args.deepep_mode not in ("auto", "normal"):
        raise ValueError("L3 RDMA QoS requires DeepEP normal or auto mode")
    if args.disaggregation_mode == "decode" or args.enable_pdmux:
        raise ValueError("L3 RDMA QoS currently requires a Prefill-capable worker")
    if args.enable_two_batch_overlap or args.enable_single_batch_overlap:
        raise ValueError("L3 RDMA QoS does not support TBO or SBO")
    if args.speculative_algorithm is not None:
        raise ValueError("L3 RDMA QoS does not cover speculative draft workers")
    if args.cuda_graph_config.prefill.backend != "disabled":
        raise ValueError("L3 RDMA QoS requires --cuda-graph-backend-prefill disabled")


def register_engine(shared_engine, targets, *, local_dev="cpu:0", remote_dev="cpu:0"):
    """Attach a watcher to the shared engine and the rank's existing signal."""
    from sglang.srt.mem_cache.prefill_ep_qos import registered_signal

    gpu_id = shared_engine.gpu_id
    signal = registered_signal(gpu_id)
    if signal is None:
        raise RuntimeError(f"No Prefill EP QoS signal initialized for GPU {gpu_id}")
    if isinstance(targets, str):
        targets = [item.strip() for item in targets.split(",") if item.strip()]
    targets = list(targets or [])
    if not targets:
        raise ValueError(
            "Mooncake L3 RDMA QoS requires storage extra_config.rdma_qos_targets"
        )
    engine = shared_engine.engine
    rc = engine.register_pause_signal(
        signal.host_address,
        local_dev,
        targets,
        remote_dev,
        "read",
    )
    if rc != 0:
        raise RuntimeError(f"Failed to register Mooncake RDMA watcher: rc={rc}")
    with _lock:
        previous = _engines.pop(gpu_id, None)
        # register_pause_signal() already replaces the watcher on this C++
        # engine. Unregistering the same Python wrapper here would tear down
        # the newly registered watcher and leave _engines with an inactive one.
        if previous is not None and previous.engine is not engine:
            previous.engine.unregister_pause_signal()
        _engines[gpu_id] = shared_engine
    logger.info(
        "Mooncake L3 RDMA QoS watcher registered: gpu=%s targets=%s local=%s remote=%s",
        gpu_id,
        targets,
        local_dev,
        remote_dev,
    )


def watcher_errors(gpu_id: int) -> int:
    with _lock:
        engine = _engines.get(gpu_id)
    return 0 if engine is None else engine.engine.pause_watcher_errors()


def _unregister_all() -> None:
    with _lock:
        engines = list(_engines.values())
        _engines.clear()
    for engine in engines:
        try:
            engine.engine.unregister_pause_signal()
        except Exception:
            logger.exception("Failed to unregister Mooncake RDMA QoS watcher")


atexit.register(_unregister_all)
