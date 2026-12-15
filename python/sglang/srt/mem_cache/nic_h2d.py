"""NIC-detour HiCache H2D arm (HND): pinned Host DDR -> CX7 RDMA WRITE -> GPU HBM.

Why this needs three steps
--------------------------
`hnd.ib_engine.IBGather` writes a *contiguous* destination range: after a gather,
``recv[i]`` holds ``host_storage[src_indices[i]]``. HiCache, by contrast, fills
arbitrary ``device_indices`` rows of a device pool. It also owns its own MR
staging buffer, so the HiCache host pool cannot be used as the RDMA source
directly. The arm therefore runs

  1. host index_select: host_pool[layer][host_indices] -> staged rows
  2. NIC RDMA WRITE gather: staged rows -> contiguous device receive buffer
  3. device index_copy: receive buffer -> device_pool[layer][device_indices]

Steps 1 and 3 are copies the SM-native kernel does not pay. They are measured
separately (see ``_last_staging_s`` / ``_last_completion_s``) so the paper can
report the NIC transfer on its own as well as the arm's end-to-end cost. Removing
them needs external-MR registration of the HiCache host pool and of the device
pool rows, which the current HND C++ API does not expose.

Scope
-----
H2D only. The HND backend has no primitive that writes scattered host slots from
scattered device rows, which is what ``backup_from_device_all_layer`` needs, so
D2H stays on the native kernel in this arm. ``load_layer`` is therefore the only
route that changes.

Ordering
--------
Every call runs on the controller's ``load_stream``. The NIC completion is polled
on the host, so the receive buffer is ready before step 3 is enqueued.
``IBGather.read_recv`` performs the system-scope fence plus volatile loads that
GPUDirect RDMA visibility requires; never read the receive buffer with ``clone``.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

_MAX_SGE_PER_WR = 30  # CX7 max_send_sge; IIBGather caps it internally anyway


def validate_config(args) -> None:
    """Reject arms that cannot be measured, before any allocation happens."""
    if not args.hicache_nic_h2d:
        return
    if args.enable_prefill_ep_qos:
        raise ValueError(
            "--hicache-nic-h2d and --enable-prefill-ep-qos are separate arms; "
            "run them as separate servers so each baseline is clean"
        )
    if args.device != "cuda":
        raise ValueError("--hicache-nic-h2d requires NVIDIA CUDA")
    if not args.enable_hierarchical_cache or args.disable_radix_cache:
        raise ValueError("--hicache-nic-h2d requires prefix caching and HiCache")
    if args.hicache_io_backend != "kernel":
        raise ValueError("--hicache-nic-h2d requires --hicache-io-backend kernel")
    if args.hicache_mem_layout not in ("layer_first", "page_first"):
        raise ValueError(
            "--hicache-nic-h2d requires a layer_first or page_first HiCache layout"
        )
    if args.hicache_nic_max_fetch <= 0:
        raise ValueError("--hicache-nic-max-fetch must be positive")
    if args.hicache_nic_num_qps <= 0 or args.hicache_nic_qp_depth <= 0:
        raise ValueError("--hicache-nic-num-qps and --hicache-nic-qp-depth must be positive")
    if not 0 <= args.hicache_nic_traffic_class <= 255:
        raise ValueError("--hicache-nic-traffic-class must be in [0, 255]")
    if args.speculative_algorithm is not None:
        raise ValueError("--hicache-nic-h2d does not cover draft KV pools")
    import importlib.util

    if importlib.util.find_spec("hnd") is None:
        raise ValueError(
            "--hicache-nic-h2d needs the HND extension. Build it in the container "
            "(HND_ENABLE_IB=1 python setup.py build_ext --inplace) and put its "
            "directory on PYTHONPATH."
        )


class NicH2dPlan:
    """Per-pool H2D route that moves KV through the NIC instead of through the SM."""

    def __init__(self, host, device_pool, item_bytes, layer_views, device_views,
                 *, max_fetch_entries, num_qps, qp_queue_depth, device_name,
                 traffic_class=0):
        from hnd.dualpath import NicWriteGatherPath

        self.item_bytes = item_bytes
        self.host_layers = layer_views
        self.device_layers = device_views
        self.device_pool = device_pool
        self.max_fetch_entries = max_fetch_entries
        self.traffic_class = traffic_class
        self._cpu_indices = None
        self._cpu_indices_key = None
        self._last_staging_s = None
        self._last_nic_s = None
        self._last_completion_s = None
        self._calls = 0
        # One engine drives every layer: staging is refilled per call, so its
        # capacity only has to cover the largest single load batch.
        self.path = NicWriteGatherPath(
            source=_empty_pinned(max_fetch_entries, item_bytes),
            max_fetch_entries=max_fetch_entries,
            num_qps=num_qps,
            gpu_num_qps=0,
            qp_queue_depth=qp_queue_depth,
            max_sge_per_wr=_MAX_SGE_PER_WR,
            num_threads=128,
            device_name=device_name,
            traffic_class=traffic_class,
        )
        self.staging = self.path.host_storage()
        self._contiguous = None

    # ------------------------------------------------------------------ routes

    def load_layer(self, device_pool, host_indices, device_indices, layer_id,
                   io_backend):
        import torch

        if device_pool is not self.device_pool or io_backend != "kernel":
            raise ValueError("Cannot reroute a NIC-bound HiCache host pool")
        count = int(host_indices.numel())
        if count == 0:
            return
        if count > self.max_fetch_entries:
            raise ValueError(
                f"HiCache NIC H2D batch of {count} rows exceeds the engine's "
                f"{self.max_fetch_entries}; raise --hicache-nic-max-fetch"
            )
        if self.item_bytes % 4:
            raise ValueError(
                f"NIC H2D needs a 4-byte-aligned item, got {self.item_bytes}"
            )

        src_cpu = self._host_indices_cpu(host_indices, layer_id, count)
        staging = self.staging[:count]
        start = time.perf_counter()
        torch.index_select(self.host_layers[layer_id], 0, src_cpu, out=staging)
        self._last_staging_s = time.perf_counter() - start

        start = time.perf_counter()
        self.path.write_gather_cpu_host(
            torch.arange(count, dtype=torch.int32)
        )
        self._last_nic_s = time.perf_counter() - start

        start = time.perf_counter()
        # Fenced read: GPUDirect RDMA writes bypass the GPU caches.
        received = self.path.read_recv(count)
        self.device_layers[layer_id].index_copy_(0, device_indices, received)
        self._last_completion_s = time.perf_counter() - start
        self._calls += 1

    def offload_all(self, device_pool, host_indices, device_indices, io_backend):
        raise NotImplementedError(
            "NIC H2D arm keeps D2H on the native kernel; bind only the load route"
        )

    # ------------------------------------------------------------------ helpers

    def _host_indices_cpu(self, host_indices, layer_id, count):
        """Convert the page indices once per load batch, not once per layer."""
        import torch

        key = (host_indices.data_ptr(), count)
        if layer_id == 0 or key != self._cpu_indices_key:
            if host_indices.device.type != "cpu":
                host_indices = host_indices.to("cpu", non_blocking=False)
            self._cpu_indices = host_indices.to(torch.int64)
            self._cpu_indices_key = key
        return self._cpu_indices

    def describe(self) -> str:
        return (
            f"NIC H2D item_bytes={self.item_bytes} "
            f"max_fetch={self.max_fetch_entries} device={self.path.engine.device_name} "
            f"traffic_class={self.traffic_class}"
        )

    def stats(self) -> dict:
        return {
            "calls": self._calls,
            "staging_s": self._last_staging_s,
            "nic_s": self._last_nic_s,
            "completion_s": self._last_completion_s,
        }

    def close(self) -> None:
        self.path.close()


def _empty_pinned(rows: int, item_bytes: int):
    import torch

    return torch.empty((rows, item_bytes), dtype=torch.uint8, pin_memory=True)


def _byte_rows(layer):
    """Expose one storage row per token without copying strided page_first views."""
    import torch

    if layer.stride(-1) != 1:
        raise ValueError("NIC H2D requires contiguous elements within each HiCache row")
    return layer.view(torch.uint8).reshape(layer.shape[0], -1)


def _plan_for_pool(pool, device_pool, *, max_fetch_entries, num_qps,
                   qp_queue_depth, device_name, traffic_class=0):
    """Build a plan for an MLA or DSA host pool, reusing the QoS view logic."""
    if type(pool).__name__ == "MLATokenToKVPoolHost":
        buffer = pool.kv_buffer
        raw_layers = buffer.unbind(0 if pool.layout == "layer_first" else 1)
        raw_device_layers = device_pool.kv_buffer
        item_bytes = pool.token_stride_size
    else:
        raise ValueError(
            "NIC H2D arm currently covers the MLA main KV pool; "
            f"got {type(pool).__name__}"
        )
    if buffer.device.type != "cpu" or not buffer.is_pinned():
        raise ValueError("NIC H2D requires pinned HiCache host storage")
    if item_bytes <= 0 or item_bytes % 4:
        raise ValueError(f"NIC H2D requires a 4-byte-aligned item, got {item_bytes}")
    layer_views = [_byte_rows(layer) for layer in raw_layers]
    device_views = [_byte_rows(layer) for layer in raw_device_layers]
    if any(
        layer.shape[1] != item_bytes or layer.stride(1) != 1
        for layer in (*layer_views, *device_views)
    ):
        raise ValueError("NIC H2D requires contiguous uint8 elements within each HiCache row")
    return NicH2dPlan(
        pool,
        device_pool,
        item_bytes,
        layer_views,
        device_views,
        max_fetch_entries=max_fetch_entries,
        num_qps=num_qps,
        qp_queue_depth=qp_queue_depth,
        device_name=device_name,
        traffic_class=traffic_class,
    )


def bind_nic_h2d(host_pool, device_pool, io_backend, *, max_fetch_entries, num_qps,
                 qp_queue_depth, device_name, device_index, traffic_class=0):
    """Bind the NIC H2D route on every covered pool, or reject the whole stack.

    Mirrors ``bind_prefill_ep_qos``: anything unsupported fails before any pool is
    published, so a partial arm can never be measured.
    """
    import torch

    from sglang.srt.mem_cache.hicache_storage import PoolName
    from sglang.srt.mem_cache.memory_pool_host import HostPoolGroup

    if io_backend != "kernel":
        raise ValueError(f"NIC H2D requires kernel HiCache I/O, got {io_backend!r}")
    if isinstance(device_index, int):
        device_index = torch.device("cuda", device_index)

    if type(host_pool) is HostPoolGroup:
        entries = list(host_pool.entries)
        anchor = [e for e in entries if e.name == PoolName.KV]
        extra = [e for e in entries if e.name != PoolName.KV]
        if len(anchor) != 1 or any(e.device_pool is not device_pool for e in entries):
            raise ValueError("NIC H2D requires exactly one shared main KV device pool")
        if extra:
            # The DSA indexer sidecar is far smaller than the KV payload; keeping
            # it on the native kernel leaves one SM copy next to the NIC route and
            # is reported explicitly rather than silently mixed into the arm.
            names = ", ".join(str(e.name) for e in extra)
            logging.getLogger(__name__).warning(
                "HiCache NIC H2D arm: %s stays on the native SM copy; only the main "
                "KV pool is routed through the NIC",
                names,
            )
        pool = anchor[0].host_pool
    else:
        pool = host_pool

    with torch.cuda.device(device_index):
        plan = _plan_for_pool(
            pool,
            device_pool,
            max_fetch_entries=max_fetch_entries,
            num_qps=num_qps,
            qp_queue_depth=qp_queue_depth,
            device_name=device_name,
            traffic_class=traffic_class,
        )
    if getattr(pool, "_prefill_ep_qos", None) is not None:
        plan.close()
        raise ValueError("A HiCache pool cannot be bound to QoS and NIC at once")
    pool._nic_h2d = plan
    logging.getLogger(__name__).info(
        "HiCache NIC H2D arm: %s layout=%s H2D=nic D2H=native", plan.describe(), pool.layout
    )
    return plan
