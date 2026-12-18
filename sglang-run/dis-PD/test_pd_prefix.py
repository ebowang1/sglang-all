"""CPU-only checks of PD prefix, admission, queue and cache scheduling."""
import ast
import importlib.util
import os
import sys
import unittest
import dataclasses
from functools import partial
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pd_config as c
import pd_ctl
import pd_step_test

ROOT = c.REPO / "python/sglang/srt"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


pd = module("pd_prefix", "disaggregation/pd_prefix.py")
cache = module("pd_prefetch", "mem_cache/pd_prefetch.py")


def method(file, cls, name, **scope):
    # Test the production methods without importing CUDA, verbs or torch.
    tree = ast.parse((ROOT / file).read_text(encoding="utf8"))
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    fn = next(n for n in owner.body if getattr(n, "name", None) == name)
    fn.decorator_list = []
    exec("from __future__ import annotations\n" + ast.unparse(fn), scope)
    return scope[name]


class Flow:
    urgent = False

    def set_urgent_waiter(self, value):
        self.inherited = value

    def promote(self):
        self.urgent = True


@dataclass
class Chunk:
    room: int
    prefill_kv_indices: list
    index_slice: slice
    is_last_chunk: bool
    state_indices: object = None


class PageList(list):
    def __getitem__(self, key):
        data = super().__getitem__(key)
        return PageList(data) if isinstance(key, slice) else data

    def __floordiv__(self, page):
        return PageList(x // page for x in self)

    def copy_(self, data, non_blocking):
        assert non_blocking
        self.extend(data)

    def numpy(self):
        return self


class BootstrapReads(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.queue = cache.PrefetchQueue(self.calls.append)
        self.ops = {}
        self.tree = NS(cache_controller=NS(pd_prefetch=self.queue),
                       ongoing_prefetch=self.ops)
        self.bootstrap = []
        self.s = NS(tree_cache=self.tree, waiting_queue=[],
                    disagg_prefill_bootstrap_queue=NS(queue=self.bootstrap))
        self.trace = NS()
        self.choose = partial(method(
            "disaggregation/prefill.py", "SchedulerDisaggregationPrefillMixin",
            "_select_pd_read", is_aborted=lambda req: req.aborted,
        ), self.s)

    def enqueue(self, rid, waiting=False):
        (self.s.waiting_queue if waiting else self.bootstrap).append(
            NS(rid=rid, aborted=False))
        op = NS(request_id=rid, host_indices=object(), is_terminated=lambda:False,
                completed_tokens=0, storage_hit_length=64256)
        self.ops[rid] = (None, None, None, op)
        return op

    def test_empty_waiting_before_idle_sync(self):
        self.enqueue("B3")
        synced = []
        idle = NS(reqs=[])
        def sync(batch):
            synced.append((batch, self.queue.wanted))
            return idle
        self.s.running_batch = NS()
        self.s.process_prefill_chunk = lambda: None
        self.s.get_new_batch_prefill = lambda: None
        self.s._select_pd_read = self.choose
        self.s.dp_attn_adapter = NS(maybe_prepare_mlp_sync_batch=sync)
        schedule = method(
            "disaggregation/prefill.py", "SchedulerDisaggregationPrefillMixin",
            "get_next_disagg_prefill_batch_to_run", pd_prefill_trace=NS(current=None),
            pd_prefix=NS(prepare=lambda *args:None), set_schedule_time_batch=lambda b:None,
        )
        self.assertIs(schedule(self.s), idle)
        self.assertEqual(synced, [(None, "B3")])

    def test_active_read_transition_and_withdrawal(self):
        op = self.enqueue("boot")
        with self.queue.serving(op):
            self.choose(None, self.trace)
            self.assertEqual(self.trace.pending_read_source, "bootstrap")
            self.assertEqual(self.trace.promoted_read, "boot")
            self.s.waiting_queue.append(self.bootstrap.pop())
            self.choose(None, self.trace)
            self.assertEqual(self.trace.pending_read_source, "waiting")
            self.assertEqual(self.calls, [False, True])
            self.choose(NS(), self.trace)
            self.assertIsNone(self.trace.promoted_read)
            self.assertEqual(self.calls[-1], False)

    def test_waiting_first_then_bootstrap_fifo(self):
        self.enqueue("first")
        self.enqueue("second")
        waiting = self.enqueue("ready-to-read", waiting=True)
        self.choose(None, None)
        self.assertEqual(self.queue.wanted, "ready-to-read")
        waiting.completed_tokens = 64256
        self.choose(None, None)
        self.assertEqual(self.queue.wanted, "first")
        self.bootstrap[0].aborted = True
        self.choose(None, None)
        self.assertEqual(self.queue.wanted, "second")
        self.bootstrap.clear()
        self.choose(None, None)
        self.assertIsNone(self.queue.wanted)

    def test_skip_invalid_and_wait_for_indexer(self):
        del_op = self.enqueue("gone")
        self.ops.pop(del_op.request_id)
        self.enqueue("empty").host_indices = None
        self.enqueue("miss").storage_hit_length = 0
        self.enqueue("cancelled").is_terminated = lambda: True
        op = self.enqueue("indexer")
        op.completed_tokens = 64256
        op.pool_transfers_done = False
        self.choose(None, self.trace)
        self.assertEqual(self.queue.wanted, "indexer")
        op.pool_transfers_done = True
        self.choose(None, self.trace)
        self.assertIsNone(self.queue.wanted)
        self.assertIsNone(self.trace.pending_read_source)

    def test_baseline_traces_without_publication(self):
        self.tree.cache_controller.pd_prefetch = None
        self.enqueue("lookup").storage_hit_length = None
        self.choose(None, self.trace)
        self.assertEqual(self.trace.pending_read, "lookup")
        self.assertEqual(self.trace.pending_read_source, "bootstrap")
        self.assertIsNone(self.trace.promoted_read)
        self.assertEqual(self.calls, [])


class TestPrefix(unittest.TestCase):
    def test_enqueue_is_not_completion(self):
        p = dict(pd_prefix_tokens=64, pd_prefix_ready=1, pd_first_chunk=2,
                 pd_first_send=3, pd_prefix_done=5, prefill_finished_time=4,
                 prefill_kv_transfer_finish_time=6)
        row = dict(prefill_timing=p, expected_prefix=64, input_len=128)
        evidence = pd_step_test.prefix_evidence([row])
        self.assertEqual(evidence["worker_before_finish"], 1)
        self.assertEqual(evidence["completed_before_finish"], 0)
        p["pd_prefix_done"] = 2
        with self.assertRaises(ValueError):
            pd_step_test.prefix_evidence([row])

    def test_real_sender_and_chunk_cursor(self):
        # Exercise the actual sender and bootstrap-relative slicing as well as
        # the new queue. One D page already belongs to the receiver.
        path = "disaggregation/mooncake/conn.py"
        mode, polls = NS(PREFILL="P"), NS(Failed="failed")
        item = dataclasses.make_dataclass("Item", [
            "room", "prefill_kv_indices", "index_slice", "is_last_chunk",
            "prefill_aux_index", "state_indices", "trace_ctx"])
        add = method(path, "MooncakeKVManager", "add_transfer_request",
                     pd_prefix=pd, DisaggregationMode=mode, KVPoll=polls,
                     TransferKVChunk=item)
        send = method(path, "MooncakeKVSender", "send")
        prep = method("disaggregation/common/conn.py", "CommonKVSender",
                      "_prepare_send_indices")
        q = pd.RoomQueue()
        mgr = NS(disaggregation_mode="P", request_status={19:1}, transfer_queues=[q],
                 transfer_infos={19:{"peer:42":1}}, check_status=lambda room:1,
                 is_dummy_cp_rank=False, enable_all_cp_ranks_for_transfer=False)
        mgr.add_transfer_request = partial(add, mgr)
        sender = NS(kv_mgr=mgr, bootstrap_room=19, curr_idx=0, num_kv_indices=1005,
                    aux_index=7, pd_flow=pd.RequestFlow(Flow()),
                    trace_ctx=NS(copy_for_thread=lambda: True),
                    _record_transfer_indices=lambda *args:None)
        sender._prepare_send_indices = partial(prep, sender)
        sender.pd_flow.prefix_pages = 1004
        send(sender, list(range(1004)))
        sender.pd_flow.promote()
        send(sender, [1004], ["DSA"])
        pages = []
        while len(pages) < 1005:
            x = q.get()
            self.assertEqual(x.index_slice.start, len(pages))
            pages.extend(x.prefill_kv_indices)
            self.assertEqual(x.index_slice.stop, len(pages))
            self.assertIs(x.pd_flow, sender.pd_flow)
            self.assertTrue(x.pd_flow.urgent)
            x.pd_flow.record_done(x)
            if not x.is_last_chunk:
                self.assertIsNone(x.prefill_aux_index)
                self.assertIsNone(x.state_indices)
        self.assertEqual(pages, list(range(1005)))
        self.assertTrue(x.is_last_chunk)
        self.assertEqual((x.prefill_aux_index, x.state_indices), (7, ["DSA"]))
        self.assertGreater(sender.pd_flow.prefix_done, 0)
        self.assertEqual(sender.curr_idx, 1005)

    def test_full_page_limits(self):
        self.assertEqual(pd.prefix_end(0, 64256, 65536, 64), 64256)
        self.assertEqual(pd.prefix_end(64, 190, 300, 64), 128)
        self.assertEqual(pd.prefix_end(64, 128, 128, 64), 64)
        self.assertEqual(pd.prefix_end(0, 120, 129, 64), 64)
        self.assertEqual(pd.prefix_end(0, 192, 193, 64), 192)
        self.assertEqual(pd.prefix_end(1, 192, 193, 64), 1)

    def test_early_dispatch_and_finish(self):
        log = []

        class Event:
            def record(self, stream="indices"):
                self.stream = stream

            def synchronize(self):
                log.append(self.stream)

        torch = NS(cuda=NS(Event=Event), empty_like=lambda *a, **k: PageList())
        sender = NS(curr_idx=0, num_kv_indices=4, pd_flow=Flow(),
                    kv_mgr=NS(pd_links=NS(prefix_stats=dict(promotions=0, prefix_requests=0,
                                                            prefix_tokens=0, prefix_late=0))),
                    should_send_kv_chunk=lambda n, last:n == 3 and not last,
                    send=lambda pages: log.append(list(pages)))
        req = NS(disagg_kv_sender=sender, start_send_idx=64, pending_bootstrap=False,
                 inflight_middle_chunks=0, fill_len=320, origin_input_ids=range(320),
                 prefix_indices=PageList(range(256)), time_stats=NS())
        scheduler = NS(token_to_kv_pool_allocator=NS(page_size=64),
                       tree_cache=NS(cache_controller=NS(load_stream="H2D")))
        with patch.dict(sys.modules, torch=torch), patch.object(pd, "MODE", "selective"):
            for attr, bad in (("pending_bootstrap", True), ("inflight_middle_chunks", 1),
                              ("fill_len", 128)):
                with patch.object(req, attr, bad):
                    pd.prepare(scheduler, NS(reqs=[req]))
                    self.assertFalse(hasattr(sender, "prefix_job"))
            pd.prepare(scheduler, NS(reqs=[req]))
            scheduler._pd_prefix_notifier.shutdown()
            pd.finish(req)
        self.assertEqual(log, ["indices", "H2D", [1, 2, 3]])
        self.assertTrue(sender.pd_flow.urgent)
        self.assertEqual(req.start_send_idx, 256)
        self.assertEqual(req.time_stats.pd_prefix_tokens, 192)

    def test_late_or_not_ready(self):
        flow = Flow()
        flow.promote()
        done = NS(synchronize=lambda: None)
        self.assertEqual(pd.dispatch(NS(pd_flow=flow), None, done, done)[1], 0)
        def failed():
            raise RuntimeError("CUDA error")
        with self.assertRaises(RuntimeError):
            pd.dispatch(NS(pd_flow=Flow()), None, done, NS(synchronize=failed))

    def test_order_and_reprioritization(self):
        q, f, g = pd.RoomQueue(), Flow(), Flow()
        for room, flow in [(1, f), (2, g)]:
            pd.enqueue(q, Chunk(room, list(range(5)), slice(4, 9), False), flow, 2)
            pd.enqueue(q, Chunk(room, [5], slice(9, 10), True, "DSA"), flow)
        g.promote()
        for room in [2, 1]:
            chunks = [q.get() for _ in range(4)]
            self.assertTrue(all(x.room == room for x in chunks))
            self.assertEqual([x.index_slice for x in chunks],
                             [slice(4, 6), slice(6, 8), slice(8, 9), slice(9, 10)])
            self.assertEqual([x.state_indices for x in chunks], [None]*3 + ["DSA"])
            self.assertEqual(sum([x.prefill_kv_indices for x in chunks], []), list(range(6)))

    def test_fairness(self):
        q, slow, fast = pd.RoomQueue(), Flow(), Flow()
        fast.promote()
        pd.enqueue(q, Chunk(1, [1], slice(0, 1), False), slow)
        pd.enqueue(q, Chunk(2, list(range(20)), slice(0, 20), False), fast, 1)
        self.assertIn(1, [q.get().room for _ in range(9)])

    def test_release_on_failure(self):
        flow, calls = Flow(), []
        target = NS(begin=lambda f, us:calls.append(("begin", f)),
                    finish=lambda f:calls.append(("end", f)))
        links = NS(write_targets={"abc":target})
        handle = pd.RequestFlow(flow)
        with patch.object(pd, "MODE", "selective"):
            with self.assertRaises(ValueError):
                with pd.admission(links, "abc", NS(pd_flow=handle)):
                    raise ValueError("send failed")
        self.assertEqual(calls, [("begin", flow), ("end", flow)])
        with patch.object(pd, "MODE", "early"):
            with pd.admission(None, "abc", NS(pd_flow=flow)):
                pass

    def test_l3_urgent_selection(self):
        calls = []
        q = cache.PrefetchQueue(calls.append)
        q.put(NS(request_id="a"))
        q.put(NS(request_id="b"))
        q.select("b")
        item = q.get()
        self.assertEqual(item.request_id, "b")
        with q.serving(item):
            q.select(None)
            q.select("b")
        self.assertEqual(calls, [True, False, True, False])
        self.assertEqual(q.get().request_id, "a")

    def test_l3_batch_continuation(self):
        tree = ast.parse((ROOT / "managers/cache_controller.py").read_text(encoding="utf8"))
        owner = next(n.name for n in tree.body if isinstance(n, ast.ClassDef)
                     and any(getattr(f, "name", "") == "_page_transfer" for f in n.body))
        fn = method("managers/cache_controller.py", owner, "_page_transfer",
                    STORAGE_BATCH_SIZE=128, os=os, nullcontext=nullcontext,
                    HiCacheStorageExtraInfo=NS)
        keys = []
        def get(op, hashes, host, extra):
            keys.extend(hashes)
            self.assertEqual(host[0], op.completed_tokens)
            op.completed_tokens += len(hashes)*64
        op = NS(completed_tokens=0, prefix_keys=[], hash_value=list(range(260)),
                host_indices=range(260*64))
        ctrl = NS(pd_prefetch=object(), page_size=64, page_get_func=get, has_draft=False)
        self.assertTrue(fn(ctrl, op))
        self.assertEqual(op.completed_tokens, 8192)
        self.assertTrue(fn(ctrl, op))
        self.assertFalse(fn(ctrl, op))
        self.assertEqual(keys, op.hash_value)

    def test_h2d_consumer_before_wait(self):
        wait = method("managers/cache_controller.py", "LayerDoneCounter", "wait_until")
        calls = []
        counter = NS(consumer_index=0, pd_progress=[["slot", 0]],
                     events=[NS(wait=lambda layer:calls.append(("wait", layer)))],
                     pd_signal=NS(mark_demand=lambda *a:calls.append(a)))
        wait(counter, 3)
        wait(counter, 3)
        self.assertEqual(calls, [("slot", 5), ("wait", 3), ("wait", 3)])

    def test_launch_scope(self):
        with patch.multiple(c, PREFIX="selective", BOUNDED=True, FULL=True,
                            CACHE_POLICY="both"), patch.object(c, "store_agents", return_value=[]):
            penv, _ = pd_ctl.plan("238", "prefill", "test")
            denv, _ = pd_ctl.plan("16", "decode", "test")
            self.assertEqual(penv["SGLANG_PD_PREFIX_MODE"], "selective")
            self.assertEqual(penv["SGLANG_PD_CACHE_POLICY"], "both")
            self.assertNotIn("SGLANG_PD_PREFIX_MODE", denv)
            with patch.object(c, "FULL", False):
                env, _ = pd_ctl.plan("238", "prefill", "test")
                self.assertEqual(env["SGLANG_PD_CACHE_POLICY"], "off")


if __name__ == "__main__":
    unittest.main()
