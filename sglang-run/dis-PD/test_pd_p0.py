"""Offline contracts and real loopback HTTP, no model, GPU or cluster access."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import pd_config as c
import pd_ctl as ctl
import pd_preflight as pre
import pd_qos_pilot as pilot
import pd_router as router
import pd_workload as w


class FakeCluster:
    batch = "test-only"

    def __init__(self):
        self.flushes = []
        self.events = [[] for _ in range(4)]
        self.pairs = {}
        self.puts = 0
        self.evict = 0
        self.host = self.truncate = self.busy = self.bad_d = False

    def info(self, role):
        p = role == "prefill"
        labels = dict(pd_batch=self.batch, pd_config=c.CONFIG_ID, pd_scripts=c.SCRIPT_ID,
                      qos_build="a"*64, pd_model="b"*64)
        raw = dict(disaggregation_mode=role, model_path=c.MODEL, dp_size=4, tp_size=16,
                   ep_size=16, nnodes=2, page_size=64, enable_dp_attention=True,
                   enable_cache_report=True, moe_a2a_backend="deepep", kv_cache_dtype=c.KV,
                   disaggregation_transfer_backend="mooncake", disaggregation_bootstrap_port=c.BOOT,
                   enable_hierarchical_cache=p, enable_hisparse=False,
                   disaggregation_decode_enable_radix_cache=False,
                   disaggregation_decode_enable_offload_kvcache=False, enable_prefill_ep_qos=False,
                   hicache_nic_h2d=False, enable_hicache_l3_rdma_qos=False, enable_pd_rdma_qos=False,
                   enable_pd_rdma_credit=False, mem_fraction_static=c.MEM[role],
                   hicache_storage_backend="mooncake" if p else None,
                   hicache_ratio=c.RATIO, hicache_io_backend="kernel", hicache_mem_layout="page_first",
                   hicache_storage_prefetch_policy="wait_complete", hicache_write_policy="write_through",
                   cuda_graph_config={"prefill": {"backend": "disabled"}},
                   hicache_storage_backend_extra_config=json.dumps(c.L3),
                   extra_metric_labels=labels, version="test", max_req_input_len=202746)
        states = []
        for dp in range(4):
            st = dict(raw, memory_usage={"token_capacity": 205440})
            if p:
                st["hicache_l2"] = dict(dp_rank=dp, host_token_capacity=410944, write_drained=True,
                    flush_epoch=len(self.flushes), host_free_tokens=410944, l1_free_tokens=205440,
                    prefetch_tokens_occupied=0, prefetch_capacity_limit=164403,
                    prefetch_diagnostics=self.events[dp])
                st["hicache_storage"] = {"enabled": True, "idle": True}
            states.append(st)
        return dict(raw, internal_states=states)

    def metrics(self):
        metrics = dict.fromkeys(w.MASTER_VALUE_KEYS, 0)
        metrics.update(master_total_capacity_bytes=c.STORE_BYTES*2,
                       master_evicted_key_count=self.evict, master_allocated_bytes=self.puts*128,
                       master_key_count=self.puts)
        for kind in ("start", "end"):
            for suffix in ("requests", "items"):
                metrics[f"master_batch_put_{kind}_{suffix}_total"] = self.puts
        lines = [f"{k} {v}" for k, v in metrics.items()]
        for node in c.STORES:
            for key, value in (("total_capacity", c.STORE_BYTES), ("allocated", self.puts*64)):
                lines.append(f'segment_{key}_bytes{{segment="{c.IP[node]}:{c.SEG_PORT}"}} {value}')
        return "\n".join(lines).encode()

    def respond(self, role, path, req):
        if path == "/server_info":
            return self.info(role)
        if path == "/model_info":
            return dict(model_path=c.MODEL, architectures=[c.ARCH], is_generation=True)
        if path == "/detokenize":
            return {"text": list(map(chr, range(33, 97)))}
        if path == "/tokenize":
            return {"tokens": [[n] for n in range(16, 80)]}
        if path.startswith("/v1/loads"):
            return {"loads": [dict(dp_rank=i, num_running_reqs=0, num_waiting_reqs=0,
                    disaggregation=dict(mode=role, prefill_bootstrap_queue_reqs=0,
                    prefill_inflight_queue_reqs=0, decode_retracted_queue_reqs=0,
                    decode_prealloc_queue_reqs=0, decode_transfer_queue_reqs=int(self.busy)))
                    for i in range(4)]}
        if path == "/metrics":
            return self.metrics()
        if path == "/flush_cache":
            self.flushes.append(role)
            return b"Cache flushed.\n"
        assert path == "/generate"
        rid, dp, room = req["rid"], req["routed_dp_rank"], req["bootstrap_room"]
        self.pairs.setdefault(rid, {})[role] = (dp, room)
        out = req["sampling_params"]["max_new_tokens"]
        size = len(req["input_ids"])
        prefix = 0 if out == 1 else ((size*98 + 6399)//6400)*64
        meta = dict(id=rid, dp_rank=dp, cached_tokens=prefix, prompt_tokens=size,
                    completion_tokens=out, finish_reason={"type": "length"})
        if prefix:
            meta["cached_tokens_details"] = dict(device=0, host=prefix if self.host else 0,
                                                  storage=0 if self.host else prefix)
        if role == "prefill":
            if prefix:
                self.events[dp].append(dict(request_id=rid, state="completed",
                    truncated=self.truncate, requested_prefetch_length=size,
                    allocated_prefetch_length=size, storage_hit_length=prefix,
                    completed_prefetch_tokens=prefix))
            else:
                self.puts += 1
            return {"meta_info": meta}
        assert req["disagg_prefill_dp_rank"] == dp
        if self.bad_d:
            meta["dp_rank"] = (dp+1) % 4
        return (b"data: "+w.encoded({"meta_info": dict(meta, completion_tokens=1)})+
                b"\n\ndata: "+w.encoded({"meta_info": meta})+b"\n\ndata: [DONE]\n\n")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length)) if length else None
        response = self.server.fixture.respond(self.server.role, self.path, data)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(response if isinstance(response, bytes) else w.encoded(response))

    do_POST = do_GET


class QuietRouter(router.Router):
    def log_message(self, *args):
        pass


class Offline(unittest.TestCase):
    def setUp(self):
        self.f = FakeCluster()
        self.a = pilot.options([])
        self.a.batch = self.f.batch

    def test_layout(self):
        for node, (role, rank) in c.WORKERS.items():
            env, args = ctl.plan(node, role, self.a.batch)
            self.assertEqual(str(rank), args[args.index("--node-rank")+1])
            self.assertEqual(role == "prefill", "--hicache-storage-backend" in args)
            self.assertEqual(node in ("16", "143"), "store" in ctl.components(node))
            self.assertFalse(any("qos" in arg for arg in args if arg.startswith("--")))
        self.assertEqual(c.MASTER, "29.209.104.16:51051")
        with self.assertRaises(ValueError):
            ctl.plan("88", "store", self.a.batch)

    def test_unowned_stop(self):
        with patch.object(ctl, "identity", return_value={}), patch.object(ctl.os, "killpg",
                create=True) as kill:
            with self.assertRaises(ValueError):
                ctl.owned(dict(pid=20, pgid=20, started="1"), self.a.batch, "store")
            kill.assert_not_called()
        with self.assertRaises(ValueError):
            c.batch_id("../loc-PD")

    def test_bad_roles(self):
        for key, bad in (("disaggregation_mode", "null"), ("enable_pd_rdma_credit", True),
                         ("extra_metric_labels", {}), ("hicache_storage_backend", None)):
            raw = self.f.info("prefill")
            raw[key] = bad
            with self.assertRaises(ValueError):
                pre.inspect_role(raw, "prefill", self.a.batch, self.a)

    def test_capacity(self):
        raw = self.f.info("prefill")
        self.a.max_inflight = 2
        raw["internal_states"][3]["hicache_l2"]["prefetch_capacity_limit"] = 131072
        with self.assertRaises(pre.CapacityError):
            pre.inspect_role(raw, "prefill", self.a.batch, self.a)
        raw = self.f.info("decode")
        raw["internal_states"][1]["memory_usage"]["token_capacity"] = 131072
        with self.assertRaises(pre.CapacityError):
            pre.inspect_role(raw, "decode", self.a.batch, self.a)

    def test_counters(self):
        for raw in (self.f.metrics().replace(c.IP["16"].encode(), b"127.0.0.1"),
                    self.f.metrics().replace(b"evicted_key_count 0", b"evicted_key_count 1")):
            with patch.object(c, "request", return_value=io.BytesIO(raw)), self.assertRaises(ValueError):
                pre.master("test")

    def test_no_network_by_default(self):
        with patch.object(c, "request", side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pilot.main([]), 0)

    def test_no_stop_with_foreign_environment(self):
        state = dict(pid=98765, pgid=98765, started="9", boot="mock")
        with patch.object(ctl, "identity", return_value=state), \
                patch.object(Path, "read_text", return_value=json.dumps(state)), \
                patch.object(Path, "read_bytes", return_value=b"PD_BATCH=other\\0"), \
                patch.object(ctl.os, "killpg", create=True) as kill:
            with self.assertRaisesRegex(ValueError, "does not belong"):
                ctl.stop(self.a.batch, "prefill", Path("mock.pid"))
            kill.assert_not_called()

    def test_port_conflict(self):
        import socket
        with patch.object(socket, "socket"), patch.object(ctl, "output",
                return_value="LISTEN 0 100 0.0.0.0:30000 0.0.0.0:*"), \
                patch.dict("sys.modules", resource=object()):
            with self.assertRaisesRegex(ValueError, "occupied ports"):
                ctl.local_check("238", "prefill")

    def test_workload(self):
        for k, p in [(64,64256), (80,80320), (96,96384), (112,112448), (128,128512), (160,160576)]:
            self.a.input_len = 1024*k
            waves, spec = w.workload(self.a)
            self.assertEqual(p, spec["P"])
            self.assertEqual(waves[0][0][2][:p], waves[1][0][2][:p])
            self.assertNotEqual(waves[0][0][2][p], waves[1][0][2][p])


class Loopback(unittest.TestCase):
    def setUp(self):
        self.f = FakeCluster()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)

        def launch(role, cls=Handler):
            server = ThreadingHTTPServer(("127.0.0.1", 0), cls)
            server.request_queue_size = 32
            server.fixture, server.role, server.batch = self.f, role, self.f.batch
            thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            stack.callback(server.server_close)
            stack.callback(server.shutdown)
            return "http://127.0.0.1:"+str(server.server_port)

        api = {role:launch(role) for role in ("prefill", "decode")}
        output = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(patch.multiple(c, API=api, METRICS=launch("master")+"/metrics",
                                           ROUTER=launch("router", QuietRouter), ROOT=Path(output)))
        stack.enter_context(patch.dict(os.environ, PD_BATCH=self.f.batch))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        # Exercise the actual client, router, SSE and diagnostics without waiting for real arrivals.
        stack.enter_context(patch.object(pilot, "poisson_arrivals",
            side_effect=lambda a, r, count, first: [(first, 0.0)]*count))

    def execute(self, *args):
        pilot.main(["--run", "--input-len", "65536", *args])
        return json.loads((c.ROOT/c.batch_id()/"238/default.json").read_text(encoding="utf-8"))

    def test_success(self):
        result = self.execute("--requests-per-dp", "4", "--max-inflight", "2",
                              "--max-new-tokens", "376")
        self.assertEqual(result["status"], "passed", result.get("failure_reason"))
        self.assertEqual(result["strict_hits"], 16)
        self.assertEqual(self.f.flushes, ["prefill"])
        self.assertEqual(len(self.f.pairs), 32)
        for pair in self.f.pairs.values():
            self.assertEqual(pair["prefill"], pair["decode"])
        with self.assertRaises(FileExistsError):
            self.execute()

    def test_wrong_batch_before_fill(self):
        self.f.batch = "another"
        self.assertEqual(self.execute()["status"], "config_blocked")
        self.assertFalse(self.f.pairs)
        self.assertFalse(self.f.flushes)

    def test_bad_decode_dp(self):
        self.f.bad_d = True
        self.assertEqual(self.execute()["status"], "failed")
        self.assertFalse(self.f.flushes)

    def test_strict_host_hit(self):
        self.f.host = True
        r = self.execute()
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["strict_hits"], 0)

    def test_diagnostic_only(self):
        self.f.host = True
        r = self.execute("--verify-prefetch")
        self.assertEqual(r["status"], "diagnostic_only", r.get("failure_reason"))
        self.assertEqual(r["reported_l3_ratio"], 0)
        self.assertGreater(r["verified_prefetch_ratio"], .98)

    def test_incomplete(self):
        self.f.truncate = True
        self.assertEqual(self.execute("--verify-prefetch")["status"], "failed")

    def test_busy_decode(self):
        self.f.busy = True
        self.assertEqual(self.execute("--barrier-timeout", "1")["status"], "config_blocked")
        self.assertFalse(self.f.flushes)

    def test_incomplete_reset(self):
        original = self.f.info
        def stale(role):
            raw = original(role)
            if role == "prefill":
                raw["internal_states"][2]["hicache_l2"]["flush_epoch"] = 0
            return raw
        self.f.info = stale
        r = self.execute()
        self.assertIn("incomplete local reset", r["failure_reason"])
        self.assertTrue(all(q["status"] == "not_sent" for q in r["requests"][4:]))

    def test_read_only_check(self):
        self.assertEqual(pilot.main(["--check"]), 0)
        self.assertFalse(self.f.pairs)
        self.assertFalse(self.f.flushes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
