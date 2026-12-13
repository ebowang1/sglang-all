import csv
import gzip
import json
import runpy
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
ns = runpy.run_path(str(ROOT / "sglang-run/loc-PD/l3_overlap_report.py"))


class TestIntervalMath(unittest.TestCase):
    def test_intersect_is_half_open(self):
        self.assertEqual(ns["intersect"](0, 10, 10, 20), (10, 10, 0))
        self.assertEqual(ns["intersect"](0, 11, 10, 20), (10, 11, 1))
        self.assertEqual(ns["intersect"](5, 15, 0, 20), (5, 15, 10))

    def test_merge_only_touches_or_overlaps(self):
        intervals = [(0, 5), (5, 8), (10, 12), (12, 12), (20, 19)]
        self.assertEqual(ns["merge_intervals"](intervals), [[0, 8], [10, 12]])

    def test_ep_classifier_only_matches_deepep_internode(self):
        self.assertEqual(ns["classify_ep"]("deep_ep::internode::dispatch<(bool)1>"), "dispatch")
        self.assertEqual(ns["classify_ep"]("deep_ep::internode::combine<(bool)1>"), "combine")
        self.assertEqual(ns["classify_ep"]("deep_ep::internode::cached_notify<(bool)1>"), "cached_notify")
        self.assertIsNone(ns["classify_ep"]("deep_ep::layout::get_dispatch_layout<(int)256>"))
        self.assertIsNone(ns["classify_ep"]("cutlass::device_kernel<flash::FlashAttnFwdCombine>"))


class TestArtifacts(unittest.TestCase):
    def test_cuda_trace_anchor_and_device_mapping(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "trace.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Start (ns)", "Duration (ns)", "Device", "Strm", "Name"])
                writer.writerow([100, 20, "NVIDIA H20 (0)", 7, "deep_ep::internode::dispatch"])
                writer.writerow([200, 30, "NVIDIA H20 (4)", 8, "deep_ep::internode::combine"])
                writer.writerow([300, 40, "NVIDIA H20 (0)", 9, "cutlass::FlashAttnFwdCombine"])
            events = ns["read_cuda_trace"](path, 1000)
            self.assertEqual(len(events), 2)
            self.assertEqual((events[0]["dp"], events[0]["start_ns"], events[0]["end_ns"]), (0, 1100, 1120))
            self.assertEqual((events[1]["dp"], events[1]["start_ns"], events[1]["end_ns"]), (1, 1200, 1230))
            rank1_events = ns["read_cuda_trace"](path, 1000, 1)
            self.assertEqual((rank1_events[0]["dp"], rank1_events[1]["dp"]), (2, 3))

    def test_read_event_pairing_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "reads.jsonl.gz"
            rows = [
                {"event": "post", "pid": 10, "dp": 0, "peer": "a", "post_ns": 100, "cqe_ns": 0, "bytes": 64, "memory_type": 1, "endpoint_present": 1},
                {"event": "cqe", "pid": 11, "dp": 0, "peer": "a", "post_ns": 100, "cqe_ns": 150, "bytes": 64, "memory_type": 1, "endpoint_present": 1},
                {"event": "cqe", "pid": 2, "dp": 1, "peer": "b", "post_ns": 200, "cqe_ns": 250, "bytes": 64, "memory_type": 1, "endpoint_present": 1},
                {"event": "post", "pid": 3, "dp": 2, "peer": "c", "post_ns": 300, "cqe_ns": 0, "bytes": 64, "memory_type": 1, "endpoint_present": 1},
                {"event": "cqe", "pid": 3, "dp": 2, "peer": "c", "post_ns": 300, "cqe_ns": 299, "bytes": 64, "memory_type": 1, "endpoint_present": 1},
                {"event": "post", "pid": 4, "dp": 0, "peer": "d", "post_ns": 400, "cqe_ns": 0, "bytes": 64, "memory_type": 0, "endpoint_present": 1},
                {"event": "cqe", "pid": 4, "dp": 0, "peer": "d", "post_ns": 400, "cqe_ns": 450, "bytes": 64, "memory_type": 0, "endpoint_present": 1},
                {"event": "post", "pid": 5, "dp": 0, "peer": "e", "post_ns": 500, "cqe_ns": 0, "bytes": 64, "memory_type": 1, "endpoint_present": 1},
            ]
            with gzip.open(path, "wt", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
            intervals, unmatched = ns["read_read_events"](path)
            self.assertEqual(intervals, [(0, 100, 150, "a", 64)])
            self.assertEqual(unmatched["missing_post"], 1)
            self.assertEqual(unmatched["cqe_before_post"], 1)
            self.assertEqual(unmatched["not_remote_dram"], 1)
            self.assertEqual(unmatched["duplicate_post"], 3)

    def test_overlap_by_dp(self):
        reads = [(0, 100, 200, "a", 64), (1, 300, 400, "b", 64)]
        ep = [
            {"dp": 0, "operation": "dispatch", "start_ns": 150, "end_ns": 160},
            {"dp": 0, "operation": "dispatch", "start_ns": 200, "end_ns": 210},
            {"dp": 0, "operation": "dispatch", "start_ns": 50, "end_ns": 120},
            {"dp": 1, "operation": "combine", "start_ns": 350, "end_ns": 360},
            {"dp": 2, "operation": "combine", "start_ns": 100, "end_ns": 200},
        ]
        merged, overlaps = ns["overlap_by_dp"](reads, ep)
        self.assertEqual(merged[0], [[100, 200]])
        self.assertEqual(merged[1], [[300, 400]])
        self.assertEqual(len(overlaps), 3)
        self.assertEqual([event["overlap_ns"] for event in overlaps], [10, 20, 10])
        self.assertEqual({event["operation"] for event in overlaps}, {"dispatch", "combine"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
