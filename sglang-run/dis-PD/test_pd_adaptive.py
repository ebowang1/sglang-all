"""CPU-only Hybrid DSA, scheduling and Prefill telemetry regression tests."""
import ast
import csv
import json
import os
import tempfile
import threading
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pd_prefill_collect as collect
from test_pd_prefix import Flow, ROOT, Chunk, method, module, pd

trace = module("pd_prefill_trace", "disaggregation/pd_prefill_trace.py")
BASE = "managers/cache_controller.py"
HYBRID = "mem_cache/hybrid_cache/hybrid_cache_controller.py"


def definition(path, name, methods=None):
    tree = ast.parse((ROOT / path).read_text(encoding="utf8"))
    obj = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == name)
    if methods:
        obj.body = [n for n in obj.body if getattr(n, "name", "") in methods]
    return ast.unparse(obj)


def classes():
    # Preserve super() dispatch; extracting only the base method misses the
    # original Hybrid bug. Only hardware and storage I/O are simulated.
    src = "\n".join([
        "from __future__ import annotations",
        definition(BASE, "StorageOperation"), "BaseStorageOperation=StorageOperation",
        definition(HYBRID, "StorageOperation"), definition(HYBRID, "PrefetchOperation"),
        definition(BASE, "HiCacheController", {"_page_transfer", "_page_get_zero_copy",
                                             "_launch_load_layers", "terminate_prefetch"}),
        "BaseHiCacheController=HiCacheController",
        definition(HYBRID, "HybridCacheController",
                   {"_page_transfer", "_resolve_sidecar_derived_pool_transfers",
                    "_sync_trailing_keys", "start_loading"}),
    ])
    symbols = dict(threading=threading, os=os, time=time, nullcontext=nullcontext,
                   PoolName=NS(INDEXER="idx", KV="kv"), STORAGE_BATCH_SIZE=128,
                   PoolHitPolicy=NS(TRAILING_PAGES="tail"),
                   PoolTransferResult=NS(empty=lambda:NS(update_extra_pool_hit_pages=lambda r:None)),
                   HiCacheStorageExtraInfo=NS, pd_prefill_trace=trace,
                   device_module=NS(stream=lambda s:nullcontext()),
                   CacheOperation=NS(merge_ops=lambda ops:ops[0]),
                   HiCacheAck=lambda *args: args)
    exec(src, symbols)
    return symbols


class Hybrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = classes()

    def setUp(self):
        self.c = c = self.ns["HybridCacheController"]()
        c.has_draft = False
        c.pd_prefetch = object()
        c.page_size = 64
        c.page_get_func = c._page_get_zero_copy
        self.keys = []
        self.sidecars = []

        def read(keys, indices, extra):
            self.assertEqual(indices[0], len(self.keys)*64)
            self.keys.extend(keys)
            return [True]*len(keys)

        def index(transfers):
            self.assertEqual(len(self.keys), 1004)
            self.assertEqual(list(transfers[0].keys), self.keys)
            self.sidecars.append(len(transfers[0].host_indices))
            return {"idx":[True]*len(self.keys)}

        c.storage_backend = NS(batch_get_v1=read, batch_get_v2=index)
        transfer = NS(name="idx", indices_from_pool="kv", keys=None, hit_policy="all")
        with patch.dict(os.environ, SGLANG_PD_MAIN="1"):
            self.op = self.ns["PrefetchOperation"]("id",range(64256),[],
                                                   pool_transfers=[transfer])
        self.op.hash_value = list(range(1004))
        self.op.prefetch_diag = {}

    def test_full_hybrid_continuation_and_timing(self):
        for i in range(1,8):
            self.assertTrue(self.c._page_transfer(self.op))
            self.assertEqual(self.op.completed_tokens, 8192*i)
            self.assertFalse(self.op.pool_transfers_done)
            self.assertEqual(self.sidecars, [])
        self.assertFalse(self.c._page_transfer(self.op))
        self.assertEqual(self.keys, list(range(1004)))
        self.assertEqual(self.sidecars,[64256])
        self.assertTrue(self.op.pool_transfers_done)
        self.assertEqual(self.c.terminate_prefetch(self.op)[0],64256)
        self.op.pd_ready_seen=time.monotonic()
        diag = method("mem_cache/hiradix_cache.py", "HiRadixCache",
                      "_finish_prefetch_diag", os=os, time=time)
        with patch.dict(os.environ, SGLANG_PD_MAIN="1", SGLANG_PD_PREFILL_TRACE="0"):
            diag(self.op,"completed",64256)
        row = self.op.prefetch_diag
        self.assertEqual(row["get_count"],8)
        self.assertLessEqual(row["kv_get_end_s"], row["get_end_s"])
        self.assertGreaterEqual(row["get_to_seen_ms"],0)
        self.assertAlmostEqual(row["get_to_confirm_ms"],
                               row["get_to_seen_ms"]+row["seen_to_confirm_ms"])

    def test_policy_off(self):
        self.c.pd_prefetch = None
        self.assertFalse(self.c._page_transfer(self.op))
        self.assertEqual(self.sidecars,[64256])

    def test_cancel_before_indexer(self):
        self.assertTrue(self.c._page_transfer(self.op))
        self.assertEqual(self.c.terminate_prefetch(self.op)[0],0)
        self.assertFalse(self.op.pool_transfers_done)

    def test_indexer_failure(self):
        self.c.storage_backend.batch_get_v2 = lambda _:{"idx":[True]*1003+[False]}
        while self.c._page_transfer(self.op):
            pass
        self.assertTrue(self.op.is_terminated())
        self.assertFalse(self.op.pool_transfers_done)
        self.assertEqual(self.op.completed_tokens,0)

    def test_kv_failure(self):
        self.c.storage_backend.batch_get_v1 = lambda *args: [True]*127+[False]
        with patch.dict(self.ns, logger=NS(warning=lambda *a:None)):
            self.assertFalse(self.c._page_transfer(self.op))
        self.assertTrue(self.op.is_terminated())
        self.assertEqual(self.op.completed_tokens,0)
        self.assertEqual(self.sidecars,[])

    def test_hybrid_layer_progress(self):
        c = self.c
        calls = []
        word = NS(data_ptr=lambda: 1234, record_stream=lambda s: calls.append("held"))
        signal = NS()
        event = NS(start_event=NS(record=lambda:None,wait=lambda s:None),
                   finish_event=None, complete=lambda i:calls.append(("done",i)))
        c.layer_done_counter = NS(events=[event],update_producer=lambda:0,
                                 pd_signal=signal,pd_progress=[None])
        c.layer_num, c.device, c.io_backend = 3,"cuda","kernel"
        c.load_stream, c.ack_load_queue, c.mem_pool_device = object(), [], object()
        c.load_queue=[NS(node_ids=[9])]
        idx = NS(is_cuda=False)
        transfer = NS(host_indices=idx,device_indices=idx)
        c.move_hybrid_indices = lambda op:(idx,idx,[transfer])

        def copy(*args, pool_transfers):
            self.assertEqual(pool_transfers,[transfer])
            calls.append(signal.pd_demand)
        c.mem_pool_host = NS(load_to_device_per_layer=copy)
        with patch.dict(self.ns, torch=NS(full=lambda *a,**kw:word,int32=int)):
            self.assertEqual(c.start_loading(),0)
            self.assertEqual(calls,["held",(1234,1),("done",0),(1234,2),("done",1),
                                    (1234,3),("done",2)])
            self.assertEqual(signal.pd_demand,(0,0))
            c.mem_pool_host.load_to_device_per_layer = lambda *a,**k:1/0
            c.load_queue=[NS(node_ids=[10])]
            with self.assertRaises(ZeroDivisionError):
                c.start_loading()
            self.assertEqual(signal.pd_demand,(0,0))


class Scheduling(unittest.TestCase):
    def test_export_measurement_and_idle_rows(self):
        report = dict(batch="b",requests=[dict(request_id="r",dp_rank=1,phase="measure",
                       prefill_timing={},decode_timing={})],
                      prefetch_diagnostics={"1":[dict(request_id="r",get_calls_ms=2.1)]})
        def row(tp):
            dp = tp//4
            return dict(seq=4,tp=tp,dp=dp,tokens=[0,1280,0,0],
                        requests=["r"] if dp==1 else [],extend=[1280] if dp==1 else [],
                        mode="EXTEND" if dp==1 else "IDLE",gpu_ms={"forward":4},
                        pending_read=None,promoted_read=None,select_ns=1,sync_ns=2,
                        selected_ns=3,launch_ns=4,submitted_ns=5,collect_ns=6,
                        collected_ns=8,copy_done_ns=7,clock_uncertainty_us=2,
                        collect_after_gpu_ms=.01,layers={"0":[["attention",0.,1.]]})
        report["prefill_batches"] = {str(dp):[row(dp*4)] for dp in range(4)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dirs = [root/"238",root/"88"]
            for d in dirs:
                d.mkdir()
            for i in range(16):
                (dirs[i//8]/f"prefill-gpu-{i%8}.json").write_text(json.dumps(
                    dict(batch="b",batches=[row(i)])))
            collect.flatten(report,root/"all",dirs)
            collect.flatten(report,root/"short",None)
            for d,n in [("all",16),("short",4)]:
                with (root/d/"p-stages.csv").open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))),n)
            with (root/"all"/"p-layers.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),16)
            report["batch"]="foreign"
            with self.assertRaises(ValueError):
                collect.flatten(report,root/"mixed",dirs)

    def test_waiter_promotes_only_active_quantum(self):
        q = pd.RoomQueue()
        a,b = pd.RequestFlow(Flow()),pd.RequestFlow(Flow())
        pd.enqueue(q,Chunk(1,[1,2],slice(0,2),False),a,1)
        pd.enqueue(q,Chunk(2,[1],slice(0,1),False),b,1)
        self.assertEqual(q.get().room,1)
        self.assertFalse(a.native.inherited)
        b.promote()
        self.assertTrue(a.native.inherited)
        self.assertFalse(a.urgent)
        self.assertEqual(q.get().room,2)
        self.assertFalse(a.native.inherited)
        self.assertEqual(q.get().room,1)
        self.assertFalse(a.native.inherited)

    def test_urgent_arrival_during_send(self):
        q = pd.RoomQueue()
        a,b = pd.RequestFlow(Flow()),pd.RequestFlow(Flow())
        pd.enqueue(q,Chunk(1,[1],slice(0,1),False),a)
        q.get()
        b.promote()
        pd.enqueue(q,Chunk(2,[2],slice(0,1),True),b)
        self.assertTrue(a.native.inherited)
        q.get()
        self.assertFalse(a.native.inherited)

    def test_interleaved_gpu_streams(self):
        tags = ["load_start","forward_start","attention_start","wait_start",
                "load_end","wait_end","attention_end","dispatch_start","dispatch_end",
                "combine_start","combine_end","forward_end"]
        samples = [[i*1000000,(7<<24)|(1<<8)|trace._CODES[name]]
                   for i,name in enumerate(tags)]
        events = trace.unpack(samples[::-1])[7]
        row=trace.summarize(events,200)
        self.assertEqual(row["gpu_ms"], dict(load=4,forward=10,wait=2,attention=4,
                                             dispatch=1,expert=1,combine=1))
        self.assertEqual(row["gpu_end_host_ns"],11000200)
        with self.assertRaises(ValueError):
            trace.summarize(events[1:],0)

    def test_global_batch_and_idle_ranks(self):
        report = dict(requests=[dict(request_id="r",dp_rank=1,phase="measure")])
        dp = {str(i):[dict(seq=5,dp=i,tp=i*4,tokens=[0,1280,0,0],
                            requests=["r"] if i==1 else [], extend=[1280] if i==1 else [],
                            mode="EXTEND" if i==1 else "IDLE",gpu_ms={"forward":3})]
              for i in range(4)}
        batches, ids = collect.join_batches(report,dp)
        self.assertEqual(ids,{"r":[5]})
        self.assertEqual(batches[0]["tokens"],[0,1280,0,0])
        dp["0"][0]["tokens"]=[1280]
        with self.assertRaises(ValueError):
            collect.join_batches(report,dp)


if __name__ == "__main__":
    unittest.main()
