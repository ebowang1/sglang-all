import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import statistics
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "sglang-run/loc-PD/prefill_ep_qos_pilot.py"
SPEC = importlib.util.spec_from_file_location("prefill_ep_qos_pilot", PILOT)
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


def args(**overrides):
    values = dict(
        seed=1,
        round=0,
        arm="default",
        max_new_tokens=1,
        ep_traffic_class=None,
        l3_traffic_class=None,
        input_len=184320,
        requests_per_dp=4,
        evict_count=4,
        evict_len=16384,
        token_base=16,
        cache_source="storage",
        prefix_len=None,
        hit_ratio=0.98,
        rolling=False,
        poisson_rate=2.0,
        request_stagger_ms=500,
        dp_offsets_ms=[0, 167, 333, 500],
        max_inflight=2,
    )
    values.update(overrides)
    return types.SimpleNamespace(**values)


class TestFixedHitRatio(unittest.TestCase):
    def test_180k_uses_page_aligned_prefix_above_98_percent(self):
        _, spec = pilot.workload(args())
        self.assertEqual(spec["P"], 180672)
        self.assertEqual(spec["U"], 3648)
        self.assertEqual(spec["target_hit_ratio"], 0.98)
        self.assertGreaterEqual(spec["constructed_prefix_ratio"], 0.98)
        self.assertEqual(spec["constructed_prefix_ratio"], 180672 / 184320)

    def test_20k_uses_page_aligned_prefix_above_98_percent(self):
        _, spec = pilot.workload(args(input_len=20480))
        self.assertEqual(spec["P"], 20096)
        self.assertEqual(spec["U"], 384)
        self.assertGreaterEqual(spec["constructed_prefix_ratio"], 0.98)

    def test_arbitrary_page_aligned_sequence_length_is_supported(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            rc = pilot.main([
                "--input-len", "81920", "--requests-per-dp", "4",
                "--evict-count", "1", "--hit-ratio", "0.98",
                "--poisson-rate", "1.5",
            ])
        self.assertEqual(rc, 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["workload"]["input_len"], 81920)
        self.assertEqual(report["workload"]["P"], 80320)
        self.assertEqual(report["workload"]["U"], 1600)
        self.assertGreaterEqual(report["workload"]["constructed_prefix_ratio"], 0.98)

    def test_same_manifest_for_default_and_both(self):
        _, default_spec = pilot.workload(args())
        _, both_spec = pilot.workload(args())
        self.assertEqual(pilot.encoded(default_spec), pilot.encoded(both_spec))

    def test_dry_run_exposes_poisson_configuration(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            rc = pilot.main([
                "--input-len", "184320", "--requests-per-dp", "4",
                "--evict-count", "1", "--hit-ratio", "0.98",
                "--poisson-rate", "2",
            ])
        self.assertEqual(rc, 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["status"], "dry_run")
        self.assertEqual(report["workload"]["P"], 180672)
        self.assertEqual(report["workload"]["poisson"]["cluster_request_rate"], 2.0)
        self.assertEqual(report["workload"]["poisson"]["per_dp_request_rate"], 0.5)

    def test_invalid_combinations_are_rejected(self):
        cases = [
            ["--hit-ratio", "0.98", "--prefix-len", "180672"],
            ["--hit-ratio", "1.0"],
            ["--poisson-rate", "0"],
            ["--poisson-rate", "2", "--rolling"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        pilot.main(argv)
                self.assertEqual(raised.exception.code, 2)


class TestPoissonArrivals(unittest.TestCase):
    def test_seed_is_reproducible_and_rank_specific(self):
        first = list(pilot.poisson_arrivals(args(), 0, 20, 10.0))
        repeated = list(pilot.poisson_arrivals(args(), 0, 20, 10.0))
        other_rank = list(pilot.poisson_arrivals(args(), 1, 20, 10.0))
        self.assertEqual(first, repeated)
        self.assertNotEqual(first, other_rank)
        self.assertGreater(first[0][0], 10.0)
        for (_, previous), (target, _) in zip(first, first[1:]):
            self.assertGreater(target, previous)

    def test_four_dp_streams_have_expected_mean_interval(self):
        arrivals = list(pilot.poisson_arrivals(args(), 0, 2000, 0.0))
        intervals = [interval for _, interval in arrivals]
        # 2 req/s cluster-wide => 0.5 req/s per DP => mean interval 2 seconds.
        self.assertAlmostEqual(statistics.mean(intervals), 2.0, delta=0.15)


class TestStaticAndOutputTokens(unittest.TestCase):
    def test_static_arm_records_traffic_classes(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            rc = pilot.main([
                "--arm", "static", "--cache-source", "storage",
                "--ep-traffic-class", "128", "--l3-traffic-class", "160",
                "--input-len", "20480", "--hit-ratio", "0.98",
                "--requests-per-dp", "4", "--evict-count", "1",
                "--poisson-rate", "2", "--max-new-tokens", "8",
            ])
        self.assertEqual(rc, 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["arm"], "static")
        self.assertNotIn("static_prio", report["workload"])
        self.assertEqual(report["workload"]["sampling_params"]["max_new_tokens"], 8)

    def test_static_traffic_classes_are_server_metadata_not_workload_identity(self):
        raw = dict(pilot.FIXED)
        raw.update(
            model_path="/data/models/GLM-5-FP8",
            enable_prefill_ep_qos=False,
            hicache_nic_h2d=False,
            enable_hicache_l3_rdma_qos=False,
            hicache_storage_backend="mooncake",
            cuda_graph_config={"prefill": {"backend": "disabled"}},
            deepep_mode="auto",
            prefill_attention_backend="dsa",
            hicache_mem_layout="page_first",
            extra_metric_labels={"qos_build": "0" * 64},
        )
        for key in pilot.PAIR_KEYS:
            raw.setdefault(key, None)
        a = types.SimpleNamespace(
            arm="static", model="/data/models/GLM-5-FP8", cache_source="storage",
            ep_traffic_class=128, l3_traffic_class=160,
        )
        cfg = pilot.settings(raw, a)
        self.assertEqual(cfg["static_prio"],
                         {"ep_traffic_class": 128, "l3_traffic_class": 160})

    def test_static_run_requires_traffic_classes(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                pilot.main([
                    "--run", "--arm", "static", "--cache-source", "storage",
                    "--seed", "1", "--input-len", "20480",
                    "--base-url", "http://127.0.0.1:30000",
                    "--paired-default", "/tmp/nonexistent-default.json",
                    "--output", "/tmp/should-not-create-static.json",
                ])
        self.assertEqual(raised.exception.code, 2)

    def test_compute_tpot_only_for_multiple_tokens(self):
        self.assertIsNone(pilot.compute_tpot(1.0, 2.0, 1))
        self.assertAlmostEqual(pilot.compute_tpot(1.0, 1.4, 4), 400 / 3)

    def test_non_measure_request_uses_single_token_without_first_token_ts(self):
        response = io.BytesIO(json.dumps({"meta_info": {"dp_rank": 0}}).encode())
        gate = types.SimpleNamespace(wait=lambda timeout: None)
        row = {"routed_dp_rank": 0}
        spec = {"P": 0, "cache_source": "storage"}
        with patch.object(pilot, "open_http", return_value=response) as open_mock, \
                patch.object(pilot, "check_meta", side_effect=lambda *args: None):
            pilot.send_one(args(timeout=1, max_new_tokens=8), spec, ("fill", 0, [1, 2, 3]), row, gate)
        self.assertEqual(row["status"], "passed", row)
        self.assertIsNone(row["tpot_ms"])
        request = json.loads(open_mock.call_args.args[2].decode())
        self.assertEqual(request["sampling_params"]["max_new_tokens"], 1)

    def test_cache_validation_accepts_configured_output_length(self):
        row = {"routed_dp_rank": 0}
        meta = {
            "dp_rank": 0,
            "prompt_tokens": 100,
            "completion_tokens": 8,
            "cached_tokens": 50,
            "cached_tokens_details": {"host": 0, "device": 0, "storage": 50, "total": 50},
            "finish_reason": {"type": "length"},
        }
        pilot.check_meta(meta, row, 100, 50, "storage", expected_new_tokens=8)
        self.assertTrue(row["cache_pass"])


class TestWaveSummary(unittest.TestCase):
    def test_offered_completion_and_lateness_metrics(self):
        rows = [
            {"status": "passed", "scheduled_start_monotonic_s": 0.0,
             "start_monotonic_s": 0.1, "end_monotonic_s": 1.1},
            {"status": "passed", "scheduled_start_monotonic_s": 1.0,
             "start_monotonic_s": 1.2, "end_monotonic_s": 2.0},
        ]
        summary = pilot.wave_summary(rows)
        self.assertEqual(summary["attempted"], 2)
        self.assertEqual(summary["passed"], 2)
        self.assertAlmostEqual(summary["window_s"], 1.9)
        self.assertAlmostEqual(summary["scheduled_window_s"], 2.0)
        self.assertAlmostEqual(summary["window_offered_rate_req_s"], 2 / 1.2)
        self.assertAlmostEqual(summary["window_completed_rate_req_s"], 1.0)
        self.assertAlmostEqual(summary["mean_arrival_late_ms"], 150.0)
        self.assertAlmostEqual(summary["max_arrival_late_ms"], 200.0)


if __name__ == "__main__":
    unittest.main()
