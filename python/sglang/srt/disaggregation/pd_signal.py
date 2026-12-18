"""Opt-in PD WRITE control. No sockets, CUDA or Mooncake imports when disabled."""
from __future__ import annotations

import atexit
import json
import os
import threading
from contextlib import contextmanager

_PROBE = bool(os.getenv("SGLANG_PD_STEP_DIR"))
if _PROBE:
    from sglang.srt.disaggregation import pd_probe

REPLY = b"PD_SIGNAL_V1"
_decode = None
_runtime = None


def validate_config(args):
    full = args.enable_pd_remote_signal
    if not full and not args.pd_write_wqe_limit:
        return
    if not (1 <= args.pd_write_wqe_limit <= 65535):
        raise ValueError("PD signal and bounded runs require --pd-write-wqe-limit in [1,65535]")
    if (args.device != "cuda" or args.disaggregation_mode not in ("prefill", "decode")
            or args.disaggregation_transfer_backend != "mooncake"
            or args.enable_pd_rdma_credit or args.enable_hisparse
            or args.enable_pdmux or args.enable_two_batch_overlap
            or args.enable_single_batch_overlap or args.speculative_algorithm is not None
            or args.pp_size != 1):
        raise ValueError("PD core requires CUDA Mooncake P/D, PP1, ordinary HBM, no Credit/TBO/SBO")
    if not full:
        if args.enable_pd_rdma_qos or args.enable_hicache_l3_rdma_qos or args.enable_prefill_ep_qos:
            raise ValueError("The PD limit-only baseline must not enable dynamic protection")
        return
    if args.moe_a2a_backend != "deepep" or args.attention_backend != "dsa":
        raise ValueError("PD core requires DSA and DeepEP")
    if args.disaggregation_mode == "prefill":
        if not (args.enable_prefill_ep_qos and args.enable_pd_rdma_qos
                and args.enable_hicache_l3_rdma_qos and
                os.environ.get("QOS_EP_WINDOW") == "early_read" and
                os.environ.get("SGLANG_L3_QOS_LOCAL_RANKS") == "1"):
            raise ValueError("PD full Prefill requires rank-local early_read, SM, L3 and PD QoS")
        cfg = args.hicache_storage_backend_extra_config
        if isinstance(cfg, str):
            cfg = json.loads(cfg)
        if not cfg or cfg.get("rdma_qos_direction") != "all" or not cfg.get("l3_read_wqe_limit"):
            raise ValueError("PD full needs L3 GET+PUT and a matching READ budget")
    elif (args.deepep_mode != "low_latency" or args.enable_pd_rdma_qos
          or args.enable_hierarchical_cache or args.enable_torch_compile):
        raise ValueError("Decode needs LowLatency EP, no local HiCache, PD watcher or torch.compile")


class MergedWindow:
    """These calls enqueue ordered GPU markers at capture time and in eager mode."""

    def __init__(self, write, dense, freq):
        self.write, self.dense, self.freq = write, dense, freq
        self.active = False
        self.starts = 0
        self.fallbacks = self.aborts = 0

    def attention(self, layer):
        if layer >= self.dense and layer % self.freq == 0:
            if self.active:
                raise RuntimeError("Missing previous PD Combine completion")
            self.starts += 1
            self.write(True)
            self.active = True

    def dispatch(self):
        # Padding-only participants can reach EP without a local DSA launch.
        if not self.active:
            self.fallbacks += 1
            self.write(True)
            self.active = True

    def complete(self):
        if self.active:
            self.write(False)
            self.active = False


def initialize_decode(device, config, *, remote=True):
    global _decode
    import torch
    from sglang.jit_kernel.hicache_qos import _marker_module

    if _decode is not None:
        raise RuntimeError("PD remote signal supports one Decode runner per worker")
    with torch.cuda.device(device):
        # Graph replay must increment on the GPU, not in the Python capture.
        marker = _marker_module()
        if not remote:
            if not _PROBE:
                raise ValueError("Timing-only markers require a step probe")
            # Keep identical GPU timing boundaries without writing the host
            # control word, creating a control QP, or starting a publisher.
            pd_probe.init(marker, device)

            def timestamps(pause):
                pd_probe.tick(10 if pause else 17)
                pd_probe.tick(11 if pause else 18)

            _decode = MergedWindow(timestamps, config.first_k_dense_replace, config.moe_layer_freq)
            return _decode

        from mooncake.engine import PdSignalPublisher

        counter = torch.zeros(1, dtype=torch.int64, device=device)
        host = torch.zeros(1, dtype=torch.int64, pin_memory=True)
        mapped = marker.mapped_host_address(counter, host.data_ptr())

        def enqueue(pause):
            if _PROBE:
                pd_probe.tick(10 if pause else 17)
            marker.write_pd(counter, counter.data_ptr(), mapped, pause)
            if _PROBE:
                pd_probe.tick(11 if pause else 18)

        if _PROBE:
            pd_probe.init(marker, device)
        win = MergedWindow(enqueue, config.first_k_dense_replace, config.moe_layer_freq)
        win.host = host
        win.publisher = PdSignalPublisher(host.data_ptr())
        atexit.register(win.publisher.close)
        _decode = win
        return win


def current():
    return _decode


@contextmanager
def forward_guard():
    if _PROBE:
        pd_probe.tick((1 << 40) + pd_probe.iteration)
    try:
        yield
    finally:
        if _PROBE:
            pd_probe.tick((2 << 40) + pd_probe.iteration)
        if _decode is not None and _decode.active:
            _decode.aborts += 1
            _decode.complete()


def install(manager):
    global _runtime
    from mooncake.engine import PdSignalLink

    if manager.server_args.disaggregation_mode == "prefill" and _PROBE:
        from sglang.srt.disaggregation import pd_prefill_trace

        pd_prefill_trace.init()
    _runtime = SessionLinks(manager, PdSignalLink, _decode)
    return _runtime


def stats():
    if _PROBE:
        pd_probe.dump()
    return _runtime.stats() if _runtime else None


class SessionLinks:
    """One RC pair per live P engine and D session, negotiated via PD bootstrap.

    Session descriptors travel only over the existing trusted bootstrap path.
    Never put MR keys, addresses or descriptors in logs or metrics.
    """

    def __init__(self, manager, factory, window):
        self.engine = manager.engine.engine
        self.device = manager.engine.get_ib_device()
        self.affinity = os.getenv("SGLANG_PD_GPU_HCAS")
        if self.affinity:
            self.gpu = int(manager.kv_args.gpu_id)
            if self.device != json.loads(self.affinity)[str(self.gpu)]:
                raise ValueError("PD engine does not match local GPU affinity")
        self.gid = int(os.getenv("PD_SIGNAL_GID", "3"))
        self.limit = manager.server_args.pd_write_wqe_limit
        self.remote = manager.server_args.enable_pd_remote_signal
        self.is_p = manager.server_args.disaggregation_mode == "prefill"
        self.factory, self.window = factory, window
        self.lock = threading.Lock()
        self.pending = {}
        self.bound = {}
        self.write_targets = {}
        self.prefix_stats = dict(prefix_requests=0, prefix_tokens=0,
                                 prefix_late=0, promotions=0)
        if _PROBE:
            self.gpu = int(manager.kv_args.gpu_id)
            self.probe_targets = {}
        self.errors = 0
        if not hasattr(self.engine, "register_pd_write_target"):
            raise RuntimeError("Rebuild Mooncake including pd_write_gate.h")
        if self.remote and not self.is_p and window is None:
            raise RuntimeError("Decode GPU signal was not initialized before graph capture")
        if self.remote and (not self.device or "," in self.device):
            raise ValueError("Select one PD control HCA per GPU")

    def offer(self, info, lengths):
        key = f"{info['rank_ip']}:{info['rank_port']}"
        with self.lock:
            if key not in self.pending:
                link = self.factory(self.device, self.gid, False) if self.remote else None
                self.pending[key] = (link, threading.Event())
            link, ready = self.pending[key]
            payload = dict(version=1, key=key, sizes=[int(n) for n in lengths],
                           limit=self.limit, peer=link.descriptor() if link else None)
        return json.dumps(payload).encode("ascii"), ready

    def accept(self, registration, payload):
        """Bind the real destination KV extents, never an entire peer NIC."""
        if not payload:
            raise ValueError("Missing PD signal registration")
        msg = json.loads(payload)
        session = registration.mooncake_session_id
        addresses = registration.dst_kv_ptrs
        sizes = msg["sizes"]
        if (msg["version"] != 1 or msg["limit"] != self.limit or
                self.remote != (msg["peer"] is not None) or
                not addresses or len(addresses) != len(sizes) or
                any(type(n) is not int or n <= 0 for n in sizes)):
            raise ValueError("Incompatible PD signal registration")
        with self.lock:
            if session in self.bound:
                previous, reply = self.bound[session]
                if previous != (payload, tuple(addresses)):
                    raise ValueError("PD session reused for different buffers or QP")
                return reply
            link = None
            if self.remote:
                link = self.factory(self.device, self.gid, True)
                link.connect(msg["peer"])
            target = self.engine.register_pd_write_target(
                session, list(zip(addresses, sizes)), self.limit, link)
            self.write_targets[session] = target
            if _PROBE:
                if registration.dst_gpu_id < 0:
                    raise ValueError("Missing PD destination GPU")
                self.probe_targets[session] = registration.dst_gpu_id
            reply = json.dumps(dict(key=msg["key"], peer=link.descriptor() if link else None))
            self.bound[session] = ((payload, tuple(addresses)), reply.encode("ascii"))
            return self.bound[session][1]

    def finish(self, payload):
        msg = json.loads(payload)
        with self.lock:
            link, ready = self.pending[msg["key"]]
            if ready.is_set():
                return
            if self.remote:
                link.connect(msg["peer"])
                self.window.publisher.add(link)
            elif msg["peer"] is not None:
                raise ValueError("Unexpected RDMA control peer")
            ready.set()

    def stats(self):
        with self.lock:
            affinity = dict(device=self.device, gpu=self.gpu) if self.affinity else {}
            if self.is_p:
                data = self.engine.pd_write_stats()
                data.update(self.prefix_stats)
                data.update(prefix_mode=os.getenv("SGLANG_PD_PREFIX_MODE", "off"),
                            prefix_pages=int(os.getenv("SGLANG_PD_PREFIX_PAGES", "64")),
                            max_block_us=int(os.getenv("SGLANG_PD_MAX_BLOCK_US", "50000")),
                            cache_policy=os.getenv("SGLANG_PD_CACHE_POLICY", "off"))
                data.update(self_errors=self.errors, **affinity)
                return data
            data = dict(registered=sum(event.is_set() for _, event in self.pending.values()),
                        self_errors=self.errors, **affinity)
            if self.remote:
                data.update(self.window.publisher.stats())
                data.update(attention_sites=self.window.starts, fallbacks=self.window.fallbacks,
                            aborts=self.window.aborts)
            return data
