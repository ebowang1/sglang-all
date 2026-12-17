"""CPU-only main experiment. HTTP loopback uses the production router and SSE client."""
import csv
import importlib.util
import io
import json
import os
import pickle
import sqlite3
import sys
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import pd_collect as collect
import pd_collect_trace as trace
import pd_config as c
import pd_ctl as ctl
import pd_mixed as mixed
import pd_qos_pilot as pilot
import pd_workload as w
import test_pd_p0 as fixtures


class MainPair(unittest.TestCase):
    setUp = fixtures.Loopback.setUp

    def run_arm(self, arm, ref=None):
        live = threading.Event()
        full = arm == "full"
        limit = 16 if full else 0
        original = fixtures.Handler.do_POST

        def serve(handler):
            if handler.server.role != "decode" or handler.path != "/generate":
                return original(handler)
            req = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
            response = self.f.respond("decode", "/generate", req)
            handler.send_response(200)
            handler.end_headers()
            out = req["sampling_params"]["max_new_tokens"]
            if out != 376:
                if out == 8:
                    live.set()
                handler.wfile.write(response)
                return
            meta = json.loads(response.splitlines()[2][6:])["meta_info"]
            for n in [1, 1, *range(2, 377)]:
                sample = dict(meta, completion_tokens=n, pd_emit_s=time.perf_counter())
                handler.wfile.write(b"data: " + w.encoded({"meta_info": sample}) + b"\n\n")
                if n == 8:
                    live.wait(8)
            handler.wfile.write(b"data: [DONE]\n\n")

        def info(role):
            raw = fixtures.FakeCluster.info(self.f, role)
            p = role == "prefill"
            for st in [raw] + raw["internal_states"]:
                st["extra_metric_labels"]["pd_native"] = "7" * 64
                st.update(enable_pd_remote_signal=full, pd_write_wqe_limit=limit,
                          stream_interval=1, effective_max_running_requests_per_dp=32,
                          deepep_mode="auto" if p else "low_latency",
                          enable_prefill_ep_qos=p and full, enable_pd_rdma_qos=p and full,
                          enable_hicache_l3_rdma_qos=p and full)
                n = len(self.f.events[0])
                if p:
                    st.update(hicache_storage_backend_extra_config=c.storage_config(),
                        pd_read_group=[dict(peak_reserved=16, max_outstanding_wqe=16,
                                            watchdog_timeouts=0, watcher_errors=0)],
                        pd_watcher_errors=0, pd_signal=dict(limit=16, peak=16, posted=n+1,
                            outstanding=0, sessions=1, signaled=1, observations=n,
                            local_blocks=n, remote_blocks=n, self_errors=0, timeouts=0))
                else:
                    st["pd_signal"] = dict(targets=1, registered=1, marker=n*4, attention_sites=1,
                                           sent=n, errors=0, skipped=0, aborts=0, self_errors=0)
            return raw

        self.f.info = info
        def respond(role, path, req):
            response = fixtures.FakeCluster.respond(self.f, role, path, req)
            if role == "prefill" and path == "/generate":
                response["meta_info"]["pd_timing"] = {
                    "pd_first_chunk": 1.0, "prefill_kv_transfer_finish_time": 1.012}
            return response

        self.f.respond = respond
        self.f.events = [[] for _ in range(4)]
        self.f.puts = 0
        settings = dict(c.SETTINGS, experiment="glm64k-burst/v1", trace=False,
                        stream_interval=1, read_limit=limit, write_limit=limit)
        with patch.dict(os.environ, PD_STORE_AGENTS="29.209.104.16:16888,29.209.105.143:16999"), \
                patch.object(fixtures.Handler, "do_POST", serve), \
                patch.multiple(c, ARM=arm, FULL=full, MAIN=True, TRACE=False, SETTINGS=settings,
                               BOUNDED=full, READ_LIMIT=limit, WRITE_LIMIT=limit):
            rc = pilot.main(["--run"] + (["--paired-default", str(ref)] if ref else []))
            path = c.ROOT / c.batch_id() / "238" / (arm+".json")
            d = json.loads(path.read_text(encoding="utf8"))
            self.assertEqual(rc, 0, (d.get("failure_reason"),
                             [r.get("error") for r in d.get("requests", []) if "error" in r]))
            return d

    def test_pair(self):
        base = self.run_arm("default")
        base["batch"] = "cold-first"
        ref = c.ROOT / "ref.json"
        c.save(ref, base)
        full = self.run_arm("full", ref)
        out = c.ROOT / "analysis"
        d = collect.collect(base, full, out, [100000, 100000], 40)
        for arm in ("default", "full"):
            s = d[arm]
            self.assertEqual(s["groups"]["A"]["itl_ms"]["n"], 1500)
            self.assertEqual(s["groups"]["B"]["itl_ms"]["n"], 0)
            self.assertEqual(s["groups"]["all"]["intervals_expected"], 1584)
            self.assertEqual(s["strict_hits"], 16)
            self.assertAlmostEqual(s["groups"]["all"]["pd_transfer_ms"]["p50"], 12)
            self.assertEqual(s["groups"]["A"]["emit_itl_ms"]["n"], 1500)
            self.assertGreater(s["b_start_with_A"], 0)
            self.assertAlmostEqual(s["output_tok_s"] * s["window_s"], 1600)
        with (out / "paired.csv").open(encoding="utf8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 16)
        self.assertEqual(self.f.flushes, ["prefill", "prefill"])
        with self.assertRaises(FileExistsError):
            collect.collect(base, full, out)
        for obj, key, bad in [(base, "arm", "bounded"), (full, "pair_fingerprint", "x"),
                              (base["requests"][17], "scheduled_start_monotonic_s", 0),
                              (full["requests"][20], "cache_pass", False),
                              (base["settings"], "read_limit", 16)]:
            with patch.dict(obj, {key: bad}), self.assertRaises(ValueError):
                mixed.validate_pair(base, full)

    def test_abort(self):
        rows = [{"status": "not_sent"} for _ in range(16)]
        def fail(a, job, r, barrier, trigger):
            barrier.wait(timeout=3)
            r["status"] = "failed"

        with self.assertRaisesRegex(ValueError, "burst aborted"):
            mixed.burst(None, range(16), rows, {}, fail)
        self.assertEqual(sum(r["status"] == "not_sent" for r in rows), 12)

    def test_trigger(self):
        trigger = mixed.Trigger({})
        for dp, t in enumerate([4, 7, 1, 3]):
            r = dict(cohort="A", routed_dp_rank=dp)
            trigger.advance(r, 7, t-1)
            self.assertFalse(trigger.ready.is_set())
            trigger.advance(r, 9, t)
            trigger.advance(r, 10, t+3)
        self.assertEqual(trigger.state["trigger_s"], 7)


class Trace(unittest.TestCase):
    def test_cold_pool_lazy_segment_metrics(self):
        cluster = fixtures.FakeCluster()
        def metrics():
            return "\n".join(line for line in cluster.metrics().decode().splitlines()
                             if not line.startswith("segment_allocated_bytes"))
        _, segments = w.parse_master_metrics(metrics())
        self.assertEqual(len(segments), 2)
        self.assertTrue(all(v["segment_allocated_bytes"] == 0 for v in segments.values()))
        cluster.puts = 1
        with self.assertRaises(ValueError):
            w.parse_master_metrics(metrics())

    def test_scheduler_timestamps_through_detokenizer(self):
        # Load production time stats without the GPU runtime and its collectors.
        path = c.REPO / "python/sglang/srt/observability/req_time_stats.py"
        spec = importlib.util.spec_from_file_location("pd_test_stats", path)
        stats = importlib.util.module_from_spec(spec)
        modules = {
            "sglang.srt.disaggregation.utils": NS(DisaggregationMode=NS(NULL=None)),
            "sglang.srt.model_executor.forward_batch_info": NS(ForwardMode=object),
            "sglang.srt.observability.metrics_collector": NS(
                SchedulerMetricsCollector=object, TokenizerMetricsCollector=object),
            "sglang.srt.observability.trace": NS(
                SpanAttributes=object, TraceNullContext=object, TraceReqContext=object,
                TraceSliceContext=object, get_global_tracing_enabled=lambda: False),
            "sglang.srt.utils": NS(get_bool_env_var=lambda key: False),
            "typing_extensions": NS(Self=object),
            spec.name: stats,
        }
        with patch.dict(sys.modules, modules), patch.dict(os.environ, SGLANG_PD_MAIN="1"):
            spec.loader.exec_module(stats)
            stamp = stats.SchedulerReqTimeStats(enable_metrics=True, pd_first_chunk=1.0,
                                               prefill_kv_transfer_finish_time=1.25)
            batch = NS(reqs=[NS(time_stats=stamp)], forward_mode=NS(is_decode=lambda: True))
            stats.set_schedule_time_batch(batch)
            start = stamp.pd_first_decode_start
            stats.set_schedule_time_batch(batch)
            first = pickle.loads(pickle.dumps(stamp))
            second = pickle.loads(pickle.dumps(first))
            meta = second.convert_to_output_meta_info()
            self.assertGreater(start, 0)
            self.assertEqual(meta["pd_timing"]["pd_first_decode_start"], start)
            self.assertEqual(meta["pd_emit_s"], first.convert_to_output_meta_info()["pd_emit_s"])
            self.assertEqual(collect.elapsed(meta["pd_timing"], "pd_first_chunk",
                                            "prefill_kv_transfer_finish_time"), 250)
            stats._PD_MAIN = False
            self.assertNotIn("_pd_payload", stamp.__getstate__())

    def test_partial_start_closes_prefill(self):
        report = {"batch":"test"}
        with patch.object(c, "TRACE", True), patch.object(c, "request",
                side_effect=[io.BytesIO(), ValueError("bad D"), io.BytesIO()]) as request:
            with self.assertRaisesRegex(ValueError, "bad D"), mixed.profile(report):
                self.fail("unexpected measurement")
            self.assertEqual(request.call_args_list[-1].args[0], c.API["prefill"]+"/stop_profile")
            self.assertTrue(report["profile"]["prefill"]["stopped"])

    def test_launch(self):
        with patch.multiple(c, MAIN=True, TRACE=True, BOUNDED=False, FULL=False):
            for node, (role, _) in c.WORKERS.items():
                env, args = ctl.plan(node, role, "test")
                self.assertEqual(args[0], "nsys")
                self.assertEqual(env["SGLANG_PD_TIMELINE"], "1")
                self.assertEqual(env["NCCL_SOCKET_IFNAME"], "=bond1")
                self.assertEqual(env["NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME"], "bond1")
                self.assertNotIn("--pd-write-wqe-limit", args)
                self.assertIn("--stream-interval", args)
                if role == "decode":
                    self.assertIn("low_latency", args)

    def test_sqlite(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE StringIds(id INTEGER, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(deviceId,globalPid,start,end,demangledName);
            CREATE TABLE NVTX_EVENTS(globalTid,start,end,text,textId);
            INSERT INTO StringIds VALUES (1,'void deep_ep::internode::dispatch<8>()'),
              (2,'void deep_ep::internode::notify_dispatch<8>()'),
              (3,'hicache_qos::transfer<4, 1, (bool)0>()'), (4,'PD_MAIN:PD:321:65536'),
              (5,'hicache_qos::mark_pd(uint64_t*, uint64_t*, bool)'),
              (6,'deep_ep::internode_ll::dispatch<8>()');
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
              (0,1<<24,10,110,1),(0,1<<24,1,200,2),(0,1<<24,100,120,3),
              (1,2<<24,1,2,5),(1,2<<24,5,7,6),(1,2<<24,7,8,5);
            INSERT INTO NVTX_EVENTS VALUES (1<<24,50,102,NULL,4),(1<<24,80,200,NULL,4),
              (9<<24,80,99,'PD_MAIN:GET:rid',NULL);
        """)
        data, calls = trace.analyze(db, "238", "default")
        self.assertFalse(data["complete_ep"])
        self.assertEqual(data["unmapped_ranges"], 1)
        self.assertEqual(calls[0]["room"], "321")
        rate = data["gpus"]["0"]["overlap"]["dispatch"]
        self.assertEqual(rate["H2D"]["fraction"], .1)
        self.assertEqual(rate["PD"]["fraction"], .6)
        self.assertIsNone(rate["GET"])
        data, _ = trace.analyze(db, "16", "full")
        g = data["gpus"]["1"]
        self.assertEqual(g["overlap"]["dispatch"]["marker_window"]["fraction"], 1)
        db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start=7")
        data, _ = trace.analyze(db, "16", "full")
        self.assertFalse(data["gpus"]["1"]["paired_markers"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
