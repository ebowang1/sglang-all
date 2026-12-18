"""Mooncake L3 RDMA control sharing the Prefill EP window signal.

The C++ watcher lives on the exact TransferEngine passed to MooncakeStore. This
module only owns registration and lifetime; it does not issue transfers.
"""

from __future__ import annotations

import atexit
import logging
import os
from threading import RLock

logger = logging.getLogger(__name__)
_engines = {}
_limit_only = {}
_rule_groups = {}
_lock = RLock()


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


_DIRECTIONS = frozenset(("read", "write", "all"))


def _normalize_rules(rules):
    normalized = []
    for rule in rules or []:
        if isinstance(rule, (str, bytes)):
            raise ValueError("A pause rule must contain four fields, not a string")
        try:
            values = tuple(rule)
            local_dev, remote_agent, remote_dev, direction = values
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Each pause rule must be (local_dev, remote_agent, remote_dev, direction)"
            ) from exc
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("Pause rule fields must be non-empty strings")
        local_dev, remote_agent, remote_dev, direction = (
            value.strip() for value in values
        )
        if direction not in _DIRECTIONS:
            raise ValueError(
                f"Invalid RDMA pause direction {direction!r}; expected read, write, or all"
            )
        normalized.append((local_dev, remote_agent, remote_dev, direction))
    if not normalized:
        raise ValueError("Mooncake RDMA QoS requires at least one pause rule")
    return normalized


def register_limit_only(shared_engine, targets, limit):
    """Use the same Mooncake READ gate with no GPU publisher or watcher."""
    import mmap
    import tempfile

    ranks = int(os.environ.get("SGLANG_L3_QOS_LOCAL_RANKS", "1"))
    if not 1 <= ranks <= 64 or type(limit) is not int or not 1 <= limit <= 65535:
        raise ValueError("Invalid L3 READ group size or WQE limit")
    if not isinstance(targets, list):
        raise ValueError("Expected a list of L3 READ targets")
    rules = _normalize_rules([("cpu:0", t, "cpu:0", "read") for t in targets])
    # The C++ binding retains its own read-only mapping. The anonymous page
    # stays zero for this engine's lifetime, even when SM copy QoS is active.
    with tempfile.TemporaryFile(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as page:
        page.truncate(mmap.PAGESIZE)
        shared_engine.engine.configure_l3_read_group(
            page.fileno(), ranks, limit, [r[1] for r in rules]
        )
    with _lock:
        _limit_only[shared_engine.gpu_id] = shared_engine


def register_engine(
    shared_engine,
    targets,
    *,
    local_dev="cpu:0",
    remote_dev="cpu:0",
    direction="read",
):
    """Attach one L3 rule group to the rank's existing Prefill EP signal."""
    if isinstance(targets, str):
        targets = [item.strip() for item in targets.split(",") if item.strip()]
    targets = list(targets or [])
    if not targets:
        raise ValueError(
            "Mooncake L3 RDMA QoS requires storage extra_config.rdma_qos_targets"
        )
    rules = [(local_dev, target, remote_dev, direction) for target in targets]
    from sglang.srt.mem_cache.prefill_ep_qos import registered_signal

    signal = registered_signal(shared_engine.gpu_id)
    group = getattr(signal, "read_group", None)
    if os.getenv("QOS_EP_WINDOW") == "early_read" and group is None:
        raise RuntimeError("early_read requires a shared L3 READ group")
    if group is not None:
        # The native group charges only DRAM READs. PUT is covered by the
        # existing endpoint watcher on the same, early GPU signal.
        if (direction not in ("read", "all")
                or (direction == "all" and os.getenv("QOS_EP_WINDOW") != "early_read")
                or not local_dev.startswith(("cpu:", "numa:"))):
            raise ValueError("L3 group requires CPU READ or early_read GET+PUT rules")
        group.attach(shared_engine.engine, [r[1] for r in _normalize_rules(rules)])
        logger.info(
            "L3 READ group attached gpu=%s ranks=%s max_outstanding_wqe=%s",
            shared_engine.gpu_id,
            group.ranks,
            group.limit,
        )
    if os.getenv("SGLANG_PD_CACHE_POLICY") in ("both", "l3"):
        if group is None or direction != "all":
            raise ValueError("adaptive PD prefetch needs a native READ group and PUT watcher")
        # Avoid a second, unconditional endpoint pause on urgent GETs.
        rules = [(src, target, dst, "write") for src, target, dst, _ in rules]
    register_engine_rules_for_owner(shared_engine, "l3", rules)


def _replace_rule_groups(shared_engine, groups):
    from sglang.srt.mem_cache.prefill_ep_qos import registered_signal

    gpu_id = shared_engine.gpu_id
    signal = registered_signal(gpu_id)
    if signal is None:
        raise RuntimeError(f"No Prefill EP QoS signal initialized for GPU {gpu_id}")
    engine = shared_engine.engine
    with _lock:
        merged = []
        seen = set()
        for rules in groups.values():
            for rule in rules:
                if rule not in seen:
                    seen.add(rule)
                    merged.append(rule)
        if not merged:
            previous = _engines.pop(gpu_id, None)
            _rule_groups.pop(gpu_id, None)
            if previous is not None:
                previous.engine.unregister_pause_signal()
            return
        # The shared gate is checked synchronously at post. Keep the local
        # watcher for legacy rules and reduce its resume polling interval.
        group = getattr(signal, "read_group", None)
        poll = (10,) if group is not None else ()
        address = signal.host_address
        if group is not None and os.getenv("QOS_EP_WINDOW") == "early_read":
            if set(groups) - {"l3", "pd"} or any(
                not local.startswith("cuda:") or direction != "write"
                for local, _, _, direction in groups.get("pd", ())
            ):
                raise ValueError("early_read requires colocated L3 or CUDA PD WRITE rules")
            if {x[1] for x in groups.get("l3", ())} & {x[1] for x in groups.get("pd", ())}:
                raise ValueError("Store and Decode agents must be distinct")
            # Watch this rank's CPU alias, not the local SM word or CUDA alias.
            # Senders check their configured slots (one for rank-local).
            address = group.host_address
        rc = engine.register_pause_rules(address, merged, *poll)
        if rc != 0:
            raise RuntimeError(f"Failed to register Mooncake RDMA watcher: rc={rc}")
        previous = _engines.get(gpu_id)
        # register_pause_rules() already replaces the watcher on this C++
        # engine. Unregistering the same Python wrapper here would tear down
        # the newly registered watcher and leave _engines with an inactive one.
        if previous is not None and previous.engine is not engine:
            previous.engine.unregister_pause_signal()
        _engines[gpu_id] = shared_engine
        _rule_groups[gpu_id] = groups
    logger.info(
        "Mooncake RDMA QoS watcher registered: gpu=%s rules=%s",
        gpu_id,
        merged,
    )


def register_engine_rules(shared_engine, rules):
    """Replace all watcher rules with one explicit rule list."""
    _replace_rule_groups(shared_engine, {"default": _normalize_rules(rules)})


def register_engine_rules_for_owner(shared_engine, owner, rules):
    """Merge one owner's rules without overwriting other owners' rules."""
    gpu_id = shared_engine.gpu_id
    with _lock:
        groups = dict(_rule_groups.get(gpu_id, {}))
        if rules:
            groups[owner] = _normalize_rules(rules)
        else:
            groups.pop(owner, None)
        _replace_rule_groups(shared_engine, groups)


def read_group_snapshot():
    """Read counters only at profile boundaries, outside the request path."""
    with _lock:
        return {
            gpu: {
                **shared.engine.l3_read_group_stats(),
                "watcher_errors": shared.engine.pause_watcher_errors(),
            }
            for gpu, shared in {**_limit_only, **_engines}.items()
            if hasattr(shared.engine, "l3_read_group_stats")
        }


def watcher_errors(gpu_id: int) -> int:
    with _lock:
        engine = _engines.get(gpu_id)
    return 0 if engine is None else engine.engine.pause_watcher_errors()


def _unregister_all() -> None:
    with _lock:
        engines = list(_engines.values())
        _engines.clear()
        _limit_only.clear()
        _rule_groups.clear()
    for engine in engines:
        try:
            engine.engine.unregister_pause_signal()
        except Exception:
            logger.exception("Failed to unregister Mooncake RDMA QoS watcher")


atexit.register(_unregister_all)
