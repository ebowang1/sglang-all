#!/usr/bin/env python3
"""Join Mooncake READ post/CQE events with DeepEP CUDA trace intervals."""

import argparse
import bisect
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


EP_RE = re.compile(r"deep_ep::internode::(notify_dispatch|cached_notify|dispatch|combine)")
DEVICE_RE = re.compile(r"\((\d+)\)")


def intersect(a_start, a_end, b_start, b_end):
    start = max(a_start, b_start)
    end = min(a_end, b_end)
    return start, end, max(0, end - start)


def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def classify_ep(name):
    match = EP_RE.search(name)
    return match.group(1) if match else None


def read_cuda_trace(path, anchor_ns, node_rank=0):
    events = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            operation = classify_ep(row["Name"])
            if operation is None:
                continue
            device_match = DEVICE_RE.search(row["Device"])
            if not device_match:
                raise ValueError(f"Cannot parse CUDA device: {row['Device']}")
            device = int(device_match.group(1))
            start = anchor_ns + int(row["Start (ns)"])
            end = start + int(row["Duration (ns)"])
            events.append({
                "dp": node_rank * 2 + device // 4,
                "device": device,
                "stream": int(row["Strm"]),
                "operation": operation,
                "start_ns": start,
                "end_ns": end,
                "name": row["Name"],
            })
    return events


def read_read_events(path):
    posts = {}
    matched = set()
    intervals = []
    unmatched = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = (row["dp"], row["peer"], row["post_ns"], row["bytes"])
            if row["event"] == "post":
                posts[key] = row
            elif row["event"] == "cqe":
                if key not in posts:
                    unmatched["missing_post"] += 1
                    continue
                post = posts[key]
                if row["cqe_ns"] < row["post_ns"]:
                    unmatched["cqe_before_post"] += 1
                    continue
                if row["memory_type"] != 1 or row["endpoint_present"] != 1:
                    unmatched["not_remote_dram"] += 1
                    continue
                if row["dp"] not in (0, 1, 2, 3):
                    unmatched["invalid_dp"] += 1
                    continue
                matched.add(key)
                intervals.append((row["dp"], row["post_ns"], row["cqe_ns"], row["peer"], row["bytes"]))
            else:
                unmatched["unknown_event"] += 1
    unmatched["duplicate_post"] = len(posts) - len(matched)
    return intervals, unmatched


def overlap_by_dp(read_intervals, ep_events):
    merged = {}
    for dp in range(4):
        merged[dp] = merge_intervals((start, end) for dp_value, start, end, _, _ in read_intervals if dp_value == dp)
    overlaps = []
    for event in ep_events:
        dp = event["dp"]
        intervals = merged[dp]
        starts = [item[0] for item in intervals]
        index = bisect.bisect_left(starts, event["start_ns"])
        candidates = []
        if index > 0:
            candidates.append(index - 1)
        if index < len(intervals):
            candidates.append(index)
        best = None
        for candidate in candidates:
            read_start, read_end = intervals[candidate]
            start, end, duration = intersect(read_start, read_end, event["start_ns"], event["end_ns"])
            if duration > 0 and (best is None or duration > best[2]):
                best = (start, end, duration, read_start, read_end)
        if best:
            start, end, duration, read_start, read_end = best
            overlaps.append(dict(event, overlap_start_ns=start, overlap_end_ns=end,
                                 overlap_ns=duration, read_start_ns=read_start,
                                 read_end_ns=read_end))
    return merged, overlaps


def summarize(read_intervals, ep_events, overlaps):
    by_dp = {}
    for dp in range(4):
        ep_count = Counter(event["operation"] for event in ep_events if event["dp"] == dp)
        overlap_count = Counter(event["operation"] for event in overlaps if event["dp"] == dp)
        by_dp[str(dp)] = {
            "ep_events": dict(ep_count),
            "overlap_ep_events": dict(overlap_count),
            "overlap_ns": sum(event["overlap_ns"] for event in overlaps if event["dp"] == dp),
            "read_intervals": sum(1 for item in read_intervals if item[0] == dp),
        }
    return by_dp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-events", required=True, help="gzip JSONL from RDMA-READ post/cqe logs")
    parser.add_argument("--cuda-trace", required=True, help="nsys stats cuda_gpu_trace CSV")
    parser.add_argument("--anchor-ns", type=int, required=True, help="REALTIME ns for CUDA trace relative zero")
    parser.add_argument("--node-rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    read_intervals, unmatched = read_read_events(args.read_events)
    ep_events = read_cuda_trace(args.cuda_trace, args.anchor_ns, args.node_rank)
    merged, overlaps = overlap_by_dp(read_intervals, ep_events)
    by_dp = summarize(read_intervals, ep_events, overlaps)
    examples = sorted(overlaps, key=lambda event: event["overlap_ns"], reverse=True)[:20]
    result = {
        "schema": "l3-read-ep-overlap/v1",
        "anchor_ns": args.anchor_ns,
        "read_event_intervals": len(read_intervals),
        "cuda_ep_events": len(ep_events),
        "overlap_ep_events": len(overlaps),
        "by_dp": by_dp,
        "unmatched": dict(unmatched),
        "examples": examples,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(json.dumps({"output": args.output, "read_event_intervals": len(read_intervals),
                      "cuda_ep_events": len(ep_events), "overlap_ep_events": len(overlaps),
                      "by_dp": by_dp, "unmatched": dict(unmatched)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
