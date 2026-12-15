"""Dynamic Mooncake PD WRITE rules sharing the Prefill EP window signal."""

from __future__ import annotations

from threading import RLock

from sglang.srt.mem_cache.l3_rdma_qos import register_engine_rules_for_owner


_TARGETS = {}
_lock = RLock()


def validate_config(args) -> None:
    if not args.enable_pd_rdma_qos:
        return
    if args.device != "cuda":
        raise ValueError("--enable-pd-rdma-qos requires NVIDIA CUDA")
    if args.disaggregation_mode != "prefill":
        raise ValueError("--enable-pd-rdma-qos requires --disaggregation-mode prefill")
    if args.disaggregation_transfer_backend != "mooncake":
        raise ValueError("--enable-pd-rdma-qos requires Mooncake PD transfer")
    if args.moe_a2a_backend != "deepep" or args.deepep_mode not in ("auto", "normal"):
        raise ValueError("PD RDMA QoS requires DeepEP normal or auto mode")
    if args.enable_pdmux:
        raise ValueError("PD RDMA QoS does not support PD multiplexing")
    if args.enable_two_batch_overlap or args.enable_single_batch_overlap:
        raise ValueError("PD RDMA QoS does not support TBO or SBO")
    if args.speculative_algorithm is not None:
        raise ValueError("PD RDMA QoS does not cover speculative draft workers")
    if args.cuda_graph_config.prefill.backend != "disabled":
        raise ValueError("PD RDMA QoS requires --cuda-graph-backend-prefill disabled")


def register_target(shared_engine, remote_agent, remote_dev):
    """Add or replace one Decode target without dropping other PD/L3 rules."""
    if not isinstance(remote_agent, str) or not remote_agent.strip():
        raise ValueError("PD remote_agent must be a non-empty string")
    if not isinstance(remote_dev, str) or not remote_dev.strip():
        raise ValueError("PD remote_dev must be a non-empty string")
    remote_agent = remote_agent.strip()
    remote_dev = remote_dev.strip()
    gpu_id = shared_engine.gpu_id
    with _lock:
        updated = dict(_TARGETS.get(gpu_id, {}))
        if updated.get(remote_agent) == remote_dev:
            return
        updated[remote_agent] = remote_dev
        rules = [
            (f"cuda:{gpu_id}", agent, remote, "write")
            for agent, remote in updated.items()
        ]
        register_engine_rules_for_owner(shared_engine, "pd", rules)
        _TARGETS[gpu_id] = updated


def clear_targets(shared_engine):
    """Remove this rank's PD rules while preserving L3 rules."""
    gpu_id = shared_engine.gpu_id
    with _lock:
        if not _TARGETS.pop(gpu_id, None):
            return
        register_engine_rules_for_owner(shared_engine, "pd", [])
