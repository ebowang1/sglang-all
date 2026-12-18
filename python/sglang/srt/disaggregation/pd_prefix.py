"""Opt-in early full-page prefix dispatch for direct MLA PD (PP=CP=1).

Only the scheduler touches Req. A single host notifier waits on two CUDA
fences, never on the forward stream. The last send joins enqueue, not RDMA.
"""
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace


MODE = os.getenv("SGLANG_PD_PREFIX_MODE", "off")
PAGES = int(os.getenv("SGLANG_PD_PREFIX_PAGES", "64"))
MAX_BLOCK_US = int(os.getenv("SGLANG_PD_MAX_BLOCK_US", "50000"))


def validate(args):
    if MODE == "off":
        return
    if MODE not in ("early", "selective") or not (1 <= PAGES <= 4096
                                                   and 1 <= MAX_BLOCK_US <= 1000000):
        raise ValueError("invalid PD prefix mode, quantum or pause deadline")
    if (not args.pd_write_wqe_limit or args.disaggregation_mode != "prefill"
            or not args.enable_hierarchical_cache or args.optimistic_prefill_retries
            or args.attention_backend != "dsa" or args.pp_size != 1
            or args.disaggregation_transfer_backend != "mooncake"):
        raise ValueError("early PD requires bounded/full P, DSA HiCache and finalized bootstrap")


def prefix_end(start, matched, length, page):
    """Leave the final page (including an incomplete one) to the metadata path."""
    if start < 0 or start % page or matched <= start or length <= start:
        return start
    return max(start, min(matched, length - 1) // page * page)


class RequestFlow:
    """Sender lifetime spans the notifier and every synchronous page send."""
    def __init__(self, native):
        self.native = native
        self.queue = None
        self.prefix_pages = 0
        self.first_send = 0.0
        self.prefix_done = 0.0

    @property
    def urgent(self):
        return self.native.urgent

    def promote(self):
        self.native.promote()
        if self.queue is not None:
            self.queue.refresh()

    def record_done(self, chunk):
        if self.prefix_pages and chunk.index_slice.stop == self.prefix_pages:
            self.prefix_done = time.perf_counter()


class RoomQueue:
    """Only heads of distinct rooms may change order. One synchronous worker."""

    def __init__(self):
        self.rooms = {}
        self.cv = threading.Condition()
        self.burst = 0
        self.active = None

    def _inherit(self):
        if self.active is None:
            return
        room, flow = self.active
        flow.native.set_urgent_waiter(
            not flow.urgent and any(k != room and q[0].pd_flow.urgent
                                    for k, q in self.rooms.items()))

    def refresh(self):
        with self.cv:
            self._inherit()

    def put(self, chunk):
        with self.cv:
            if isinstance(chunk.pd_flow, RequestFlow):
                chunk.pd_flow.queue = self
            self.rooms.setdefault(chunk.room, deque()).append(chunk)
            if chunk.pd_flow.urgent:
                self._inherit()
            self.cv.notify()

    def get(self):
        with self.cv:
            if self.active is not None:
                self.active[1].native.set_urgent_waiter(False)
                self.active = None
            self.cv.wait_for(lambda: bool(self.rooms))
            room = next(iter(self.rooms))
            urgent = next((key for key, q in self.rooms.items()
                           if q[0].pd_flow.urgent), None)
            if urgent is not None and self.burst < 8:
                room = urgent
                self.burst += 1
            else:
                self.burst = 0
            q = self.rooms.pop(room)
            chunk = q.popleft()
            if q:
                self.rooms[room] = q
            if isinstance(chunk.pd_flow, RequestFlow):
                self.active = (room, chunk.pd_flow)
                self._inherit()
            return chunk


def enqueue(queue, chunk, flow, pages=PAGES):
    if flow is None:
        queue.put(chunk)
        return
    # Split only non-final transfers. DSA indices, aux, and terminal status
    # stay on the final item. Keep index_slice relative to D's registered span.
    count = len(chunk.prefill_kv_indices)
    stride = max(1, count) if chunk.is_last_chunk else pages
    for i in range(0, max(1, count), stride):
        end = min(count, i + stride)
        base = chunk.index_slice.start
        item = replace(chunk, prefill_kv_indices=chunk.prefill_kv_indices[i:end],
                       index_slice=slice(base+i, base+end))
        item.pd_flow = flow
        queue.put(item)


@contextmanager
def admission(links, session, chunk):
    # Existing session sharding allows only one synchronous send per peer.
    # Publish the same request handle to all endpoint workers for this quantum.
    flow = getattr(chunk, "pd_flow", None)
    if flow is None or MODE != "selective":
        yield
        return
    target = links.write_targets[session]
    target.begin(flow.native, MAX_BLOCK_US)
    try:
        yield
    finally:
        target.finish(flow.native)


def dispatch(sender, snapshot, indices_ready, load_ready):
    indices_ready.synchronize()
    load_ready.synchronize()
    ready = time.perf_counter()
    if sender.pd_flow.urgent:
        return ready, 0.0
    pages = snapshot.numpy()
    if not sender.should_send_kv_chunk(len(pages), False):
        return ready, 0.0
    sender.pd_flow.prefix_pages = len(pages)
    submitted = time.perf_counter()
    sender.send(pages)
    return ready, submitted


def prepare(scheduler, batch):
    if MODE == "off" or not batch.reqs:
        return
    import torch

    page = scheduler.token_to_kv_pool_allocator.page_size
    for req in batch.reqs:
        sender = req.disagg_kv_sender
        if (getattr(sender, "pd_flow", None) is None or req.pending_bootstrap
                or req.inflight_middle_chunks or req.fill_len != len(req.origin_input_ids)
                or sender.curr_idx or getattr(sender, "prefix_job", None) is not None):
            continue
        start = req.start_send_idx
        end = prefix_end(start, len(req.prefix_indices), len(req.origin_input_ids), page)
        if end <= start or (end-start)//page >= sender.num_kv_indices:
            continue
        if os.getenv("SGLANG_PD_STEP_DIR"):
            from sglang.srt.disaggregation import pd_probe, pd_signal

            pd_probe.arm(req, pd_signal._runtime)
        # Snapshot only page IDs from the locked prefix. No device-wide sync
        # and no read of a recycled scheduler row by the notifier.
        indices = req.prefix_indices[start:end:page] // page
        snapshot = torch.empty_like(indices, device="cpu", pin_memory=True)
        snapshot.copy_(indices, non_blocking=True)
        indices_ready = torch.cuda.Event()
        indices_ready.record()
        # All layers must be resident for the current all-layer MLA sender.
        # Use a private fence rather than retaining a rotating consumer slot.
        load_ready = torch.cuda.Event()
        load_ready.record(scheduler.tree_cache.cache_controller.load_stream)
        if not hasattr(scheduler, "_pd_prefix_notifier"):
            scheduler._pd_prefix_notifier = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="pd-prefix")
        future = scheduler._pd_prefix_notifier.submit(
            dispatch, sender, snapshot, indices_ready, load_ready)
        sender.prefix_job = (start, end, future)


def finish(req):
    """Promote queued AND active work before making final metadata visible."""
    sender = req.disagg_kv_sender
    flow = getattr(sender, "pd_flow", None)
    if flow is None:
        return
    flow.promote()
    links = sender.kv_mgr.pd_links
    links.prefix_stats["promotions"] += 1
    job = getattr(sender, "prefix_job", None)
    if job is None:
        return
    start, end, future = job
    ready, submitted = future.result()
    sender.prefix_job = None
    req.time_stats.pd_prefix_ready = ready
    if not submitted:
        links.prefix_stats["prefix_late"] += 1
        return
    if start != req.start_send_idx:
        raise RuntimeError("PD prefix cursor changed during early dispatch")
    req.start_send_idx = end
    req.time_stats.pd_first_chunk = submitted
    req.time_stats.pd_prefix_tokens = end - start
    links.prefix_stats["prefix_requests"] += 1
    links.prefix_stats["prefix_tokens"] += end - start


def collect(req):
    flow = getattr(req.disagg_kv_sender, "pd_flow", None)
    if flow is not None:
        req.time_stats.pd_first_send = flow.first_send
        req.time_stats.pd_prefix_done = flow.prefix_done
