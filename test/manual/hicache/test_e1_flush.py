"""CPU-only tests using fake cache pools, four scheduler states and SQLite traces."""

import ast
import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "sglang-run/loc-PD"))
import e1_collect as collect
import prefill_ep_qos_pilot as pilot

sys.path.pop(0)


def server(epoch, diag):
    args = dict(pilot.FIXED)
    args.update({k: None for k in pilot.PAIR_KEYS})
    args.update(
        model_path=pilot.BASE_MODEL, version="test", max_req_input_len=10000,
        enable_prefill_ep_qos=False, hicache_nic_h2d=False,
        enable_hicache_l3_rdma_qos=False, hicache_storage_backend="mooncake",
        cuda_graph_config={"prefill": {"backend": "disabled"}}, deepep_mode="auto",
        hicache_mem_layout="layer_first", hicache_ratio=1,
        extra_metric_labels={"qos_build": "1" * 64},
        hicache_storage_backend_extra_config={
            "master_server_address": "test:50051", "master_metrics_port": 9003,
        },
    )
    states = []
    for dp in range(4):
        states.append(dict(
            args, memory_usage=dict(token_capacity=4096), hicache_storage=dict(enabled=True, idle=True),
            hicache_l2=dict(dp_rank=dp, host_token_capacity=4160, write_drained=True,
                            l1_free_tokens=4096, host_free_tokens=4160, flush_epoch=epoch,
                            prefetch_tokens_occupied=0, prefetch_diagnostics=diag[dp]),
        ))
    return dict(args, internal_states=states)


class Pipeline(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.path = self.root / "default.json"
        self.args = NS(report=self.path, point="Q01", out=self.root / "report",
                       baseline=None, ep=None, slo_ms=[10, 2])
        self.calls = []
        self.diag = [[] for _ in range(4)]
        self.epoch = 0
        self.filled = False
        self.fault = None

    def fake_json(self, a, path, obj=None, timeout=None):
        if path == "/server_info":
            raw = server(self.epoch, self.diag)
            if self.epoch and self.fault in ("flush_epoch", "host_free_tokens", "l1_free_tokens"):
                raw["internal_states"][2]["hicache_l2"][self.fault] -= 1
            return raw
        if path == "/get_load":
            return [dict(dp_rank=i, num_reqs=0) for i in range(4)]
        if path == "/model_info":
            return dict(model_path=a.model, is_generation=True, architectures=[a.model_arch],
                        model_type="glm", tokenizer_path="glm", weight_version=None)
        if path == "/detokenize":
            return {"text": [chr(i + 33) for i in range(64)]}
        if path == "/tokenize":
            return {"tokens": [[a.token_base + i] for i in range(64)]}
        raise AssertionError(path)

    def post(self, a, path, obj, timeout=None):
        self.calls.append(path)
        self.assertEqual(path, "/flush_cache")
        self.assertTrue(self.filled)
        self.epoch += 1
        return "rejected" if self.fault == "ack" else "Cache flushed.\nCheck logs"

    def master(self, *args, **kwargs):
        m = dict.fromkeys(pilot.MASTER_VALUE_KEYS, 0)
        # Server warm-up can leave tiny keys even on a clean Master.
        m.update(master_key_count=16, master_total_capacity_bytes=100000,
                 master_allocated_bytes=64)
        if self.filled:
            m.update(master_key_count=128, master_allocated_bytes=4096)
            for k in ("start", "end"):
                m[f"master_batch_put_{k}_items_total"] = 32
                m[f"master_batch_put_{k}_requests_total"] = 4
            if self.fault == "drain":
                m["master_batch_put_end_items_total"] = 0
        if self.epoch and self.fault == "keys":
            m["master_key_count"] -= 1
        if "measure" in self.calls and self.fault == "eviction":
            m["master_evicted_key_count"] = 1
        body = "".join(f"{k} {v}\n" for k, v in m.items())
        body += 'segment_allocated_bytes{segment="s"} 10\nsegment_total_capacity_bytes{segment="s"} 100000\n'
        return io.BytesIO(body.encode())

    def send(self, a, spec, job, row, gate):
        phase, dp, _ = job
        self.calls.append(phase)
        self.filled = True
        row.update(status="passed", cache_pass=True, error=None)
        if phase == "measure":
            rid = f"r{dp}"
            start = row["scheduled_start_monotonic_s"]
            row.update(request_id=rid, dp_rank=dp, prompt_tokens=spec["input_len"],
                       completion_tokens=a.max_new_tokens, ttft_ms=dp+9, tpot_ms=1.0,
                       start_monotonic_s=start, end_monotonic_s=start+1,
                       cache=dict(storage=spec["P"], device=0, host=0))
            if self.fault != "missing":
                self.diag[dp].append(dict(request_id=rid, state="completed"))

    def execute(self, mode="flush", fail=False):
        argv = [
            "--run", "--base-url", "http://test", "--output", str(self.path),
            "--arm", "default", "--seed", "1", "--cache-source", "storage",
            "--cache-reset-mode", mode, "--evict-count", "1", "--evict-len", "8320",
            "--input-len", "4096", "--hit-ratio", "0.98", "--max-new-tokens", "8",
            "--poisson-rate", "2", "--max-inflight", "1", "--require-prefetch-diag",
            "--run-tag", "run",
        ]
        with patch.object(pilot, "get_json", self.fake_json), patch.object(pilot, "post_text", self.post), \
             patch.object(pilot, "send_one", self.send), patch.object(pilot, "urlopen", self.master), \
             patch.object(pilot.time, "sleep"), contextlib.redirect_stderr(io.StringIO()):
            rc = pilot.main(argv)
        data = json.loads(self.path.read_text())
        self.assertEqual(rc, int(fail), data.get("failure_reason"))
        return data

    def test_flush_and_ab(self):
        d = self.execute()
        self.assertEqual(self.calls, ["fill"]*4 + ["/flush_cache"] + ["measure"]*4)
        self.assertTrue(d["flush"]["passed"])
        self.assertEqual(len(d["prefetch_diagnostics"]), 4)
        with contextlib.redirect_stdout(io.StringIO()):
            collect.collect(self.args)
        s = json.loads((self.args.out/"summary.json").read_text())
        self.assertAlmostEqual(s["goodput"], 2/s["window_s"])
        self.assertEqual(s["ttft_ms"][0], 10.5)
        self.assertTrue(s["preliminary"])
        self.assertIsNone(s["ep"])
        self.assertEqual(len((self.args.out/"cdf.csv").read_text().splitlines()), 5)

    def test_prefetch_proof_does_not_relabel_host(self):
        d = self.execute()
        w = d["workload"]
        d["collection"]["cache_validation"] = "prefetch"
        d["prefetch_verified"] = True
        for r in d["requests"]:
            if r["phase"] == "measure":
                r.update(cache_pass=False, cache=dict(host=w["P"], device=0, storage=0, total=w["P"]))
                event = d["prefetch_diagnostics"][str(r["dp_rank"])][0]
                event.update(truncated=False, requested_prefetch_length=w["input_len"],
                             allocated_prefetch_length=w["input_len"], storage_hit_length=w["P"],
                             completed_prefetch_tokens=w["P"])
        self.assertEqual(collect.validate(d)[0]["cache"]["storage"], 0)
        event["truncated"] = True
        with self.assertRaises(ValueError):
            collect.validate(d)

    def test_eviction(self):
        d = self.execute("eviction")
        self.assertEqual(self.calls, ["fill"]*4 + ["evict_0"]*4 + ["measure"]*4)
        self.assertEqual(len(collect.validate(d)), 4)

    def test_flush_failure_prevents_measure(self):
        for self.fault in ("keys", "drain", "ack", "flush_epoch", "l1_free_tokens", "host_free_tokens"):
            with self.subTest(fault=self.fault):
                self.epoch, self.calls, self.filled = 0, [], False
                self.path = self.root/(self.fault+".json")
                d = self.execute(fail=True)
                self.assertNotIn("measure", self.calls)
                self.assertFalse(d.get("flush", {}).get("passed"))
                if self.fault == "drain":
                    self.assertNotIn("/flush_cache", self.calls)

    def test_late_eviction_retains_evidence(self):
        self.fault = "eviction"
        d = self.execute(fail=True)
        self.assertIn("eviction", d["failure_reason"])
        self.assertEqual(d["storage_master"]["snapshots"][-1]["phase"], "measure")

    def test_missing_diagnostics(self):
        self.fault = "missing"
        self.assertIn("missing prefetch", self.execute(fail=True)["failure_reason"])

    def test_host_rejected(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            pilot.main(["--cache-reset-mode", "flush", "--cache-source", "host"])

    def test_pair_identity(self):
        def plan(mode, arm, count):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                pilot.main(["--arm", arm, "--cache-source", "storage", "--cache-reset-mode", mode,
                            "--evict-count", str(count)])
            return json.loads(out.getvalue())["workload_sha256"]
        d = plan("flush", "default", 0)
        self.assertEqual(d, plan("flush", "both", 27))
        self.assertNotEqual(d, plan("eviction", "default", 1))

    def test_per_dp_batch_cap_and_window_are_paired(self):
        a = NS(arm="default", model=pilot.BASE_MODEL, cache_source="storage")
        raw = server(0, self.diag)
        raw["extra_metric_labels"]["qos_ep_window"] = "early_read"
        raw["prefill_max_requests"] = 1
        cfg = pilot.settings(raw, a)
        self.assertEqual(cfg["prefill_max_requests"], 1)
        self.assertEqual(cfg["qos_ep_window"], "early_read")
        with self.assertRaisesRegex(Exception, "prefill_max_requests"):
            pilot.inspect_server(raw, a)
        raw["prefill_max_requests"] = None
        self.assertNotEqual(cfg, pilot.settings(raw, a))
        raw["prefill_max_requests"] = 1
        raw["extra_metric_labels"]["qos_ep_window"] = "data"
        self.assertNotEqual(cfg, pilot.settings(raw, a))

    def test_rank_local_and_node_wide_controls_are_distinct(self):
        raw = server(0, self.diag)
        extra = raw["hicache_storage_backend_extra_config"]
        extra.update(l3_read_wqe_limit=16, l3_read_pause_slots=1)
        a = NS(arm="default", model=pilot.BASE_MODEL, cache_source="storage")
        first = pilot.settings(raw, a)
        self.assertEqual(first["l3_read_pause_slots"], 1)
        extra["l3_read_pause_slots"] = 8
        self.assertNotEqual(first, pilot.settings(raw, a))
        extra["l3_read_pause_slots"] = 0
        with self.assertRaisesRegex(Exception, "pause slots"):
            pilot.settings(raw, a)

    def test_read_budget_mismatch_between_dps(self):
        raw = server(0, self.diag)
        raw["hicache_storage_backend_extra_config"]["l3_read_wqe_limit"] = 16
        state = raw["internal_states"][0]
        state["hicache_storage_backend_extra_config"] = json.dumps({"l3_read_wqe_limit": 24})
        a = NS(arm="default", model=pilot.BASE_MODEL, cache_source="storage")
        with self.assertRaisesRegex(Exception, "l3_read_wqe_limit"):
            pilot.inspect_server(raw, a)

    def test_common_read_budget_in_pair_identity(self):
        raw = server(0, self.diag)
        extra = raw["hicache_storage_backend_extra_config"]
        a = NS(arm="default", model=pilot.BASE_MODEL, cache_source="storage")
        extra["l3_read_wqe_limit"] = 16
        extra["rdma_qos_targets"] = ["host:1234"]
        cfg = pilot.settings(raw, a)
        self.assertEqual(cfg["l3_read_wqe_limit"], 16)
        extra["rdma_qos_targets"] = ["host:4567"]
        self.assertEqual(cfg, pilot.settings(raw, a))
        extra["l3_read_wqe_limit"] = 24
        self.assertNotEqual(cfg, pilot.settings(raw, a))
        extra["l3_read_wqe_limit"] = 0
        with self.assertRaisesRegex(Exception, "invalid L3 READ WQE limit"):
            pilot.settings(raw, a)

    def test_cross_mode_pair_rejected(self):
        d = self.execute()
        self.args.baseline = self.path
        self.args.report = self.root/"both.json"
        d["arm"] = "both"
        d["collection"]["read_diag"] = "foreign"
        self.args.report.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError, "Default mismatch"):
            collect.collect(self.args)

    def make_trace(self, rank, bad=False):
        path = self.root/str(rank)
        path.mkdir()
        t = 1700000000000000000
        db = sqlite3.connect(path/"trace.sqlite")
        db.executescript("CREATE TABLE StringIds(id,value);"
                         "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(deviceId,start,end,demangledName);")
        for i, op in enumerate(collect.OPS):
            db.execute("INSERT INTO StringIds VALUES (?,?)", (i, "deep_ep::internode::"+op+"()"))
            for gpu in range(8):
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?)",
                           (gpu, t+100*i, t+100*i+50, i))
        db.commit()
        db.close()
        with (path/"tasks.tsv").open("w") as tasks, (path/"service.log").open("w") as log:
            for dp in (0, 1):
                print(dp, dp, 2*rank+dp, file=tasks)
                for delay in (1, 2):
                    for kind, file in [("post","rdma_endpoint"), ("cqe","worker_pool")]:
                        if kind == "cqe" and bad:
                            continue
                        print(f"I {dp} {file}.cpp:1] [RDMA-READ] event={kind} peer=a:1@nic "
                              f"post_ns={t+delay} cqe_ns={t+100 if kind=='cqe' else 0} "
                              "bytes=64 memory_type=1 endpoint_present=1", file=log)
        part = collect.extract_rank(path, rank, "run", "a:1,b:2")
        output = path/"ep.json"
        collect.emit(output, part)
        return output

    def test_ep_union_and_boundary(self):
        files = [self.make_trace(i) for i in (0, 1)]
        ep = collect.ep_stats(files, "run")
        self.assertEqual(ep["dispatch"]["count"], 16)
        self.assertEqual(ep["dispatch"]["ms"][0], 50/1e6)
        self.assertEqual(ep["combine"]["count"], 0)
        with self.assertRaises(ValueError):
            collect.ep_stats(files, "other")
        with self.assertRaises(ValueError):
            collect.ep_stats(files[::-1], "run")

    def test_complete_abc(self):
        d = self.execute()
        d.update(collection=dict(nsys=True, read_diag="1"), profile=dict(started=True, stopped=True))
        self.path.write_text(json.dumps(d))
        self.args.ep = [self.make_trace(i) for i in (0, 1)]
        with contextlib.redirect_stdout(io.StringIO()):
            collect.collect(self.args)
        records = (self.args.out/"rows.md").read_text(encoding="utf-8").splitlines()
        self.assertEqual([r.count("|") for r in records], [14, 9, 11])
        self.assertIn("| 16 |", records[-1])

    def test_invalid_ep_keeps_ab(self):
        self.execute()
        self.args.ep = ["unused"]
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "C rejected"):
            collect.collect(self.args)
        summary = json.loads((self.args.out/"summary.json").read_text())
        self.assertIsNone(summary["ep"])
        self.assertTrue(summary["ep_error"])
        self.assertTrue((self.args.out/"cdf.csv").exists())

    def test_simultaneous_reads_across_workers(self):
        # Four posts at the same timestamp, including two on one worker.
        (self.root / "tasks.tsv").write_text("1 11 0\n1 12 0\n2 21 0\n2 22 0\n3 31 0\n")
        def record(tid, event, end):
            f = "rdma_endpoint" if event == "post" else "worker_pool"
            return (f"I {tid} {f}.cpp:1] [RDMA-READ] event={event} peer=a:1@nic "
                    f"post_ns=10 cqe_ns={end} bytes=64 memory_type=1 endpoint_present=1\n")
        log = self.root / "service.log"
        text = "".join(record(t, "post", 0) for t in (11, 11, 21, 31))
        text += "".join(record(t, "cqe", i) for i, t in enumerate((22, 12, 31, 12), 13))
        log.write_text(text)
        def intervals():
            return list(collect.read_intervals(self.root, ["a:1"], [0], 0, 100))
        self.assertEqual(intervals(), [(0, 10, i) for i in range(13, 17)])
        log.write_text(text.replace("I 31 worker_pool", "I 22 worker_pool"))
        with self.assertRaisesRegex(ValueError, "unmatched CQE"):
            intervals()

    def test_incomplete_read(self):
        with self.assertRaisesRegex(ValueError, "incomplete READ"):
            self.make_trace(0, bad=True)


class DiagnosticRouting(unittest.TestCase):
    """Run the actual HiRadix methods with CPU pools, without importing CUDA."""
    def setUp(self):
        source = ROOT/"python/sglang/srt/mem_cache/hiradix_cache.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        names = {"_begin_prefetch_diag", "_finish_prefetch_diag", "prefetch_from_storage"}
        methods = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
        cls = ast.parse("class Cache: pass").body[0]
        cls.body = methods

        class Key(list):
            def page_aligned(self, size):
                return self[:len(self) // size * size]

        ns = {"RadixKey": lambda tokens, **kw: Key(tokens)}
        mod = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], cls], type_ignores=[])
        exec(compile(mod, str(source), "exec"), ns)
        self.cache = ns["Cache"]()
        self.pool = Mock()
        self.pool.available_size.return_value = 704
        self.ctrl = NS(mem_pool_host=self.pool, prefetch_capacity_limit=51,
                       prefetch_tokens_occupied=0, prefetch=Mock(return_value=NS()))
        self.ctrl.prefetch_rate_limited = lambda: self.ctrl.prefetch_tokens_occupied >= 51
        self.cache.__dict__.update(cache_controller=self.ctrl, evict_host=Mock(),
                                   enable_storage=True, prefetch_threshold=256, page_size=64,
                                   is_eagle=False, prefetch_diagnostics=[], ongoing_prefetch={},
                                   _get_extra_pools=lambda: {})
        self.node = Mock()

    def send(self):
        self.cache.prefetch_from_storage("rid", self.node, range(131072))

    def test_51_is_not_a_transfer_limit(self):
        self.pool.alloc.return_value = object()
        self.send()
        self.assertEqual(self.ctrl.prefetch_tokens_occupied, 131072)
        self.send()
        self.assertEqual(self.cache.prefetch_diagnostics[-1]["prefetch_skip_reason"], "rate_limited")

    def test_truncation_and_complete(self):
        self.pool.alloc.side_effect = [None, None, object()]
        self.send()
        row = self.cache.prefetch_diagnostics[0]
        self.assertEqual(row["allocated_prefetch_length"], 704)
        self.assertTrue(row["truncated"])
        op = self.ctrl.prefetch.return_value
        op.storage_hit_length = 640
        self.cache._finish_prefetch_diag(op, "completed", 576)
        self.assertEqual((row["storage_hit_length"], row["completed_prefetch_tokens"]), (640, 576))

    def test_too_little_host_memory(self):
        self.pool.alloc.return_value = None
        self.pool.available_size.return_value = 128
        self.send()
        self.node.release_host.assert_called_once()
        self.assertEqual(self.cache.prefetch_diagnostics[0]["prefetch_skip_reason"], "host_space_below_threshold")
        self.ctrl.prefetch.assert_not_called()

    def test_disabled_does_not_query_pool(self):
        self.cache.prefetch_diagnostics = None
        self.send()
        self.pool.available_size.assert_not_called()


class TestDeferredStorageHit(unittest.TestCase):
    def test_pop_only_after_admission(self):
        # Exercise the scheduler's actual waiting-queue loop without torch.
        path = ROOT / "python/sglang/srt/managers/scheduler.py"
        tree = ast.parse(path.read_text(encoding="utf8"))
        method = next(x for x in ast.walk(tree)
                      if isinstance(x, ast.FunctionDef) and x.name == "_get_new_batch_prefill_raw")
        loop = next(x for x in ast.walk(method)
                    if isinstance(x, ast.For) and ast.unparse(x.iter) == "self.waiting_queue"
                    and "check_prefetch_progress" in ast.unparse(x))
        code = compile(ast.Module(body=[loop], type_ignores=[]), str(path), "exec")
        hits = {"a": 19456, "b": 19456}
        cache = NS(check_prefetch_progress=lambda rid: True,
                   pop_prefetch_loaded_tokens=lambda rid: hits.pop(rid, 0))
        requests = [NS(rid=rid, storage_hit_length=0, mamba_pool_idx=None,
                       init_next_round_input=Mock()) for rid in hits]
        scheduler = NS(tree_cache=cache, enable_lora=False, waiting_queue=requests,
                       running_batch=NS(reqs=[], batch_is_full=False),
                       get_num_allocatable_reqs=lambda size: 8, disaggregation_mode="null",
                       enable_hicache_storage=True, chunked_req=None, truncation_align_size=None)
        adder = NS(can_run_list=[])

        def admit(req, **kwargs):
            if adder.can_run_list:
                return "full"
            adder.can_run_list.append(req)
            return "continue" if req.rid == "a" else "full"

        adder.add_one_req = admit
        ctx = dict(self=scheduler, adder=adder, DisaggregationMode=NS(PREFILL="prefill"),
                   AddReqResult=NS(CONTINUE="continue", NO_TOKEN="exhausted"))
        exec(code, ctx)
        self.assertEqual(requests[0].storage_hit_length, 19456)
        self.assertEqual(hits, {"b": 19456})
        adder.can_run_list.clear()
        scheduler.waiting_queue = requests[1:]
        exec(code, ctx)
        self.assertEqual(requests[1].storage_hit_length, 19456)
        self.assertEqual(hits, {})


if __name__ == "__main__":
    unittest.main()
