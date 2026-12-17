"""CPU coverage for the 24K mixed-tier rolling pilot."""
import ast
import contextlib
import io
import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from test_e1_flush import ROOT, Pipeline, collect, pilot


ARGS = "--input-len 24576 --prefix-len 23552 --host-prefix-len 11264 --cache-source storage --cache-reset-mode flush --max-new-tokens 1 --rolling --requests-per-dp 4 --max-inflight 2 --request-stagger-ms 250 --dp-offsets-ms 0,0,0,0 --expected-l3-bytes 137438953472 --seed 121724".split()


class Mixed(unittest.TestCase):
    def setUp(self):
        p = self.p = Pipeline()
        p.setUp()
        self.addCleanup(p.doCleanups)
        self.warmed = [0] * 4
        self.demoted = False

    def fake_json(self, a, path, obj=None, timeout=None):
        raw = self.p.fake_json(a, path, obj, timeout)
        if path == "/server_info":
            raw.update(max_req_input_len=54906)
            for dp, st in enumerate(raw["internal_states"]):
                st["memory_usage"]["token_capacity"] = 54912
                st["hicache_l2"].update(
                    device_epoch=int(self.demoted),
                    host_token_capacity=109888,
                    host_free_tokens=109888 - self.warmed[dp],
                    l1_free_tokens=54912 if self.demoted else 54912 - self.warmed[dp],
                    prefetch_capacity_limit=43980,
                )
                if self.demoted and dp == 3 and self.p.fault == "lost":
                    st["hicache_l2"]["host_free_tokens"] += 64
        return raw

    def post(self, a, path, obj, timeout=None):
        if path == "/flush_cache_device":
            self.assertEqual(self.warmed, [45056] * 4)
            self.demoted = True
            return "Device cache evicted."
        return self.p.post(a, path, obj, timeout)

    def send(self, a, spec, job, row, gate):
        phase, dp, ids = job
        if phase.startswith("warm_"):
            self.warmed[dp] += 11264
        if phase == "measure":
            self.assertTrue(self.demoted)
        self.p.send(a, spec, job, row, gate)
        host, storage = (11264, 12288) if phase == "measure" else (
            0, 11264 if phase.startswith("warm_") else 0)
        row.update(dp_rank=dp, prompt_tokens=len(ids), tpot_ms=None,
                   cache=dict(host=host, storage=storage, device=0, total=host+storage))

    def exercise(self, fault=None):
        p = self.p
        p.fault = fault
        argv = ARGS + ["--arm", "default", "--run", "--base-url", "http://test",
                       "--output", str(p.path)]
        argv[argv.index("--expected-l3-bytes") + 1] = "100000"
        with patch.object(pilot, "get_json", self.fake_json), patch.object(
            pilot, "post_text", self.post
        ), patch.object(pilot, "send_one", self.send), patch.object(
            pilot, "urlopen", p.master
        ), patch.object(pilot.time, "sleep"), contextlib.redirect_stderr(io.StringIO()):
            rc = pilot.main(argv)
        data = json.loads(p.path.read_text())
        self.assertEqual(rc, int(bool(fault)), data.get("failure_reason"))
        return data

    def test_pipeline(self):
        d = self.exercise()
        self.assertEqual(len(collect.validate(d)), 16)
        self.p.args.slo_ms = None
        collect.collect(self.p.args)
        summary = json.loads((self.p.args.out / "summary.json").read_text())
        self.assertAlmostEqual(summary["hits"]["total"], 23 / 24)
        self.assertEqual(summary["hits"]["storage"], 0.5)
        self.assertIsNone(summary["tpot_ms"])
        d["requests"][-1]["cache"].update(host=11328, storage=12224)
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            collect.validate(d)

    def test_fail_before_measurement(self):
        d = self.exercise("lost")
        self.assertIn("DP 3", d["failure_reason"])
        self.assertNotIn("measure", self.p.calls)

    def test_prefix_and_guard(self):
        with patch.object(pilot, "workload", wraps=pilot.workload) as make, contextlib.redirect_stdout(io.StringIO()):
            pilot.main(ARGS)
        waves, spec = pilot.workload(make.call_args.args[0])
        self.assertEqual(spec["U"], 1024)
        for i, (_, dp, ids) in enumerate(waves[-1]):
            warm = waves[1 + i % 4][dp][2]
            fill = waves[0][i][2]
            self.assertEqual(warm[:-1], ids[:11264])
            self.assertNotEqual(warm[-1], ids[11264])
            self.assertEqual(fill[:23552], ids[:23552])
            self.assertNotEqual(fill[23552], ids[23552])
        for extra in (["--host-prefix-len", "63"], ["--host-prefix-len", "23552"],
                      ["--verify-prefetch"], ["--cache-reset-mode", "eviction"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                pilot.main(ARGS + extra)

    def test_strict_tiers(self):
        meta = dict(dp_rank=2, cached_tokens=23552, completion_tokens=1, prompt_tokens=24576,
                    finish_reason=dict(type="length"))
        for h, s, d in [(11264, 12288, 0), (11328, 12224, 0), (11200, 12288, 64), (23552, 0, 0)]:
            meta["cached_tokens_details"] = dict(host=h, storage=s, device=d)
            row = dict(routed_dp_rank=2)
            with (contextlib.nullcontext() if h == 11264 else self.assertRaises(ValueError)):
                pilot.check_meta(meta, row, 24576, 23552, "storage", host_prefix_len=11264)
            self.assertEqual(row["cache_pass"], h == 11264)

    def test_device_only_never_resets(self):
        source = ROOT / "python/sglang/srt/managers/scheduler.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        fn = next(x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name == "flush_cache")
        env = {}
        with patch.dict("sys.modules", {"sglang.srt.mem_cache.base_prefix_cache": NS(EvictParams=NS)}):
            exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), "exec"), env)
            s = Mock(enable_hierarchical_cache=True, enable_hicache_storage=True,
                     server_args=NS(extra_metric_labels=dict(qos_build="ok"), hicache_write_policy="write_through"),
                     _hicache_device_epoch=0)
            s.is_fully_idle.return_value = False
            self.assertFalse(env["flush_cache"](s, device_only=True))
            s.tree_cache.evict.assert_not_called()
            s.is_fully_idle.return_value = True
            s.tree_cache.evictable_size.side_effect = [45056, 0]
            s.tree_cache.evict.return_value = NS(num_tokens_evicted=45056)
            self.assertTrue(env["flush_cache"](s, device_only=True))
            self.assertEqual(s._hicache_device_epoch, 1)
            s.tree_cache.reset.assert_not_called()
            s.token_to_kv_pool_allocator.clear.assert_not_called()
