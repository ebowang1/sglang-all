#!/usr/bin/env python3
"""CPU-only E1 extraction. No service calls. See --help and the co-location guide."""

import argparse
import bisect
import csv
import json
import math
import re
import sqlite3
import statistics
from contextlib import closing
from pathlib import Path

from l3_overlap_report import classify_ep
from prefill_ep_qos_pilot import digest, require, validate_demotion, validate_flush, verify_prefetch_evidence

ARMS = {"default": "Default", "both": "uniQ(both)", "static": "StaticPrio", "hnd": "DualPath-HND"}
OPS = ("dispatch", "combine")
READ = re.compile(
    r"event=(post|cqe) peer=(\S+) post_ns=(\d+) cqe_ns=(\d+) bytes=(\d+) "
    r"memory_type=(\d+) endpoint_present=(\d+)"
)
THREAD = re.compile(r"\b(\d+)\s+(?:rdma_endpoint|worker_pool)\.cpp:\d+\]")


def load(path):
    return path.read_text(encoding="utf-8")


def emit(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def read_intervals(node, peers, dp_set, lo, hi):
    tids = {}
    for line in load(node / "tasks.tsv").splitlines():
        pid, tid, dp = map(int, line.split())
        require(dp in dp_set, "unexpected local DP")
        for key in (pid, tid):
            require(tids.setdefault(key, (pid, dp)) == (pid, dp), "ambiguous TID")
    pending = {}
    with (node / "service.log").open(encoding="utf-8", errors="replace") as src:
        for line in src:
            if "[RDMA-READ]" not in line:
                continue
            prefix, body = line.split("[RDMA-READ]", 1)
            event = READ.search(body)
            require(event and body.count("event=") == 1, "malformed READ")
            kind, peer, start, end, size, mem, present = event.groups()
            start, end = int(start), int(end)
            if start >= hi:
                continue
            require(peer.split("@")[0] in peers and mem == present == "1", "foreign READ")
            match = THREAD.search(prefix)
            require(match and int(match[1]) in tids, "missing READ thread mapping")
            # The post and CQE may run on different threads of one worker.
            # Concurrent workers in a DP can post identical lengths in the
            # same ns. Even within a worker, equal starts have the same
            # interval union regardless of which CQE belongs to which post.
            pid, dp = tids[int(match[1])]
            key = (pid, dp, peer, start, size)
            if kind == "post":
                pending[key] = pending.get(key, 0) + 1
            else:
                require(key in pending and end >= start, "unmatched CQE")
                pending[key] -= 1
                if not pending[key]:
                    del pending[key]
                if end > lo and end > start:
                    yield dp, start, end
    require(not pending, "incomplete READ log")


def extract_rank(node, rank, tag, agents):
    """Stream potentially multi-GB logs. One hit per kernel, even across multiple READs."""
    peers = sorted(set(agents.split(",")))
    require(len(peers) == 2 and all(re.fullmatch(r"[^,:\s]+:[0-9]+", p) for p in peers),
            "supply the two actual agent endpoints")
    ep = {2 * rank: [], 2 * rank + 1: []}
    uri = (node / "trace.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        lo, hi = db.execute("SELECT min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
        require(lo and 10**18 < lo < hi, "export nsys with --ts-normalize=true")
        query = """SELECT k.deviceId,k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                   JOIN StringIds s ON k.demangledName=s.id
                   WHERE s.value LIKE '%deep_ep::internode::%' ORDER BY k.start"""
        for gpu, a, b, name in db.execute(query):
            op = classify_ep(name)
            if op in OPS:
                require(0 <= gpu < 8 and a < b, "invalid EP kernel")
                ep[2 * rank + gpu // 4].append((a, b, op, gpu))

    starts, ends = {}, {}
    hits = {dp: set() for dp in ep}
    counts = dict.fromkeys(ep, 0)
    for dp, rows in ep.items():
        for op in OPS:
            devices = {gpu for _, _, kind, gpu in rows if op == kind}
            require(devices == set(range(dp % 2 * 4, dp % 2 * 4 + 4)), "incomplete EP trace")
        starts[dp] = [r[0] for r in rows]
        ends[dp] = []
        limit = 0
        for _, end, _, _ in rows:
            limit = max(limit, end)
            ends[dp].append(limit)
    for dp, a, b in read_intervals(node, peers, ep, lo, hi):
        counts[dp] += 1
        left = bisect.bisect_right(ends[dp], a)
        right = bisect.bisect_left(starts[dp], b)
        for j in range(left, right):
            if ep[dp][j][1] > a:
                hits[dp].add(j)
    require(all(counts.values()), "missing measurement READs or incorrect clock")
    events = [[dp, *ep[dp][j]] for dp in ep for j in sorted(hits[dp])]
    return dict(tag=tag, rank=rank, peers=peers, reads=counts, events=events,
                ep_total={dp: len(rows) for dp, rows in ep.items()})


def validate(d):
    require(d["status"] == "passed", d.get("failure_reason") or "pilot did not pass")
    w = d["workload"]
    require(digest(w) == d["workload_sha256"] and d["pair_fingerprint"], "bad workload identity")
    mode = w["cache_reset_mode"]
    require(mode in ("flush", "eviction") and w["cache_source"] == "storage", "need L3 run")
    n = w["evict_count_per_rank"]
    require((n == 0 if mode == "flush" else n > 0), "reset mode mismatch")
    phases = ["preflight", "fill"] + (["flush"] if not n else [f"evict_{i}" for i in range(n)])
    barriers = d["barriers"]
    checkpoints = ["preflight", "fill", phases[-1]]
    host = w.get("host_prefix_len", 0)
    if host:
        require(not n and 0 < host < w["P"] and w["storage_prefix_len"] == w["P"] - host
                and d["collection"]["cache_validation"] == "strict", "invalid mixed plan")
        warm = [f"warm_{i}" for i in range(w["requests_per_dp"])]
        phases += warm + ["device_eviction"]
        checkpoints += [warm[-1], "device_eviction"]
        for phase in warm:
            batch = [r for r in d["requests"] if r["phase"] == phase]
            require(sorted(r["dp_rank"] for r in batch) == list(range(4)) and all(
                r["status"] == "passed" and r["cache_pass"] and r["prompt_tokens"] == host + 1
                and r["cache"] == dict(host=0, device=0, storage=host, total=host)
                for r in batch), "invalid warmup")
    require([b["after"] for b in barriers] == checkpoints, "barrier order")
    for b in barriers:
        require(b["passed"] and sorted(r["rank"] for r in b["ranks"]) == list(range(4))
                and all(r["write_drained"] and r["storage_idle"] and not r["active_requests"]
                        for r in b["ranks"]), "incomplete barrier")
    ss = d["storage_master"]["snapshots"]
    require([s["phase"] for s in ss] == phases + ["measure"], "incomplete snapshots")
    require(all(s["metrics"]["master_evicted_key_count"] == 0 for s in ss), "L3 eviction")
    if d["collection"].get("expected_l3_bytes") is not None:
        require(all(s["metrics"]["master_total_capacity_bytes"] == d["collection"]["expected_l3_bytes"]
                    for s in ss), "L3 capacity changed")
    if not n:
        require(d["flush"]["passed"], "flush not verified")
        validate_flush(barriers[1]["ranks"], barriers[2]["ranks"], ss[1], ss[2])
    if host:
        require(d["device_eviction"]["passed"], "device eviction not verified")
        validate_demotion(w, barriers[-2]["ranks"], barriers[-1]["ranks"], ss[-3], ss[-2])
    rows = [r for r in d["requests"] if r["phase"] == "measure"]
    for dp in range(4):
        require(sum(r["dp_rank"] == dp for r in rows) == w["requests_per_dp"], "missing DP sample")
    by_read = d["collection"].get("cache_validation") == "prefetch"
    if by_read:
        require(mode == "flush" and d.get("prefetch_verified"), "missing READ evidence")
        verify_prefetch_evidence(d)
    else:
        require(all(r["cache_pass"] and r["cache"]["device"] == 0 and r["cache"]["host"] == host
                    and r["cache"]["storage"] == w["P"] - host
                    and (not host or r["cache"]["total"] == w["P"]) for r in rows), "cache source mismatch")
    require(len(rows) == 4 * w["requests_per_dp"] and all(
        r["status"] == "passed" and r["prompt_tokens"] == w["input_len"]
        and r["completion_tokens"] == w["sampling_params"]["max_new_tokens"] for r in rows
    ), "invalid sample or cache source")
    if host:
        require(w["P"] / w["input_len"] >= .95, "mixed hit below 95%")
    else:
        require(w["P"] / w["input_len"] >= .98, "L3 hit below 98%")
    return rows


def quantiles(values):
    if len(values) < 2:
        return [*values, *([None] * (3 - len(values)))]
    q = statistics.quantiles(values, n=100, method="inclusive")
    return [q[i - 1] for i in (50, 95, 99)]


def fmt(values):
    return "/".join("—" if v is None else f"{v:.6g}" for v in values)


def ep_stats(paths, tag):
    parts = [json.loads(load(p)) for p in paths]
    require(tag and len(parts) == 2 and parts[0]["peers"] == parts[1]["peers"], "EP provenance")
    samples = {op: [] for op in OPS}
    for rank, part in enumerate(parts):
        require(part["tag"] == tag and part["rank"] == rank, "mixed EP runs or ranks")
        for dp in (2 * rank, 2 * rank + 1):
            require(part["reads"][str(dp)] > 0 and part["ep_total"][str(dp)] > 0, "missing DP")
        for dp, a, b, op, gpu in part["events"]:
            require(0 <= gpu < 8 and dp == 2 * rank + gpu // 4 and b > a, "invalid event")
            samples[op].append((b - a) / 1e6)
    return {op: dict(count=len(vals), ms=quantiles(vals)) for op, vals in samples.items()}


def collect(args):
    d = json.loads(load(args.report))
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    emit(out / "prefetch.json", d.get("prefetch_diagnostics", {}))
    rows = validate(d)
    if d["arm"] != "default":
        require(args.baseline, "supply --baseline for non-default arms")
        base = json.loads(load(args.baseline))
        validate(base)
        require(base["arm"] == "default" and all(
            base[k] == d[k] for k in ("workload_sha256", "pair_fingerprint", "collection")
        ), "Default mismatch")
    w, wave = d["workload"], d["wave"]
    n, window = len(rows), wave["window_s"]
    require(window > 0, "invalid window")
    if "rolling" in w and w.get("host_prefix_len") and w["sampling_params"]["max_new_tokens"] == 1:
        require(not args.slo_ms and not args.ep, "single-token rolling report only supports TTFT and wave rate")
        ttft = sorted(r["ttft_ms"] for r in rows)
        require(all(math.isfinite(t) and t >= 0 for t in ttft), "invalid TTFT")
        prompt = sum(r["prompt_tokens"] for r in rows)
        hits = {k: sum(r["cache"][k] for r in rows) / prompt
                for k in ("device", "host", "storage", "total")}
        emit(out / "summary.json", dict(
            arm=d["arm"], run_tag=d["run_tag"], pair=d["pair_fingerprint"], preliminary=True,
            workload_sha256=d["workload_sha256"], samples=n, window_s=window,
            wave_service_rate_req_s=n / window, ttft_p50_ms=statistics.median(ttft),
            ttft_mean_ms=statistics.mean(ttft), hits=hits, tpot_ms=None))
        with (out / "cdf.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["F", "TTFT_ms"])
            writer.writerows((i / n, t) for i, t in enumerate(ttft, 1))
        return
    x, y = [sorted(r[k] for r in rows) for k in ("ttft_ms", "tpot_ms")]
    require(all(math.isfinite(t) and t >= 0 for t in x + y), "invalid latency")
    prompt = sum(r["prompt_tokens"] for r in rows)
    gen = sum(r["completion_tokens"] for r in rows)
    throughput = [prompt / window, (gen - n) / window, gen / window]
    goodput = "not_measured"
    if args.slo_ms:
        a, b = args.slo_ms
        require(all(math.isfinite(t) and t > 0 for t in (a, b)), "invalid SLO")
        goodput = sum(r["ttft_ms"] <= a and r["tpot_ms"] <= b for r in rows) / window
    with (out / "cdf.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["F", "TTFT_ms", "TPOT_ms"])
        writer.writerows((i / n, t, u) for i, (t, u) in enumerate(zip(x, y), 1))
    rates = [wave["window_offered_rate_req_s"], wave["window_completed_rate_req_s"]]
    key = [args.point, w["poisson"]["cluster_request_rate"], ARMS[d["arm"]]]
    hits = [sum(r["cache"][k] for r in rows) / prompt for k in ("device", "host", "storage")]
    status = "prefetch_verified" if d.get("prefetch_verified") else "passed"
    a = [status, n, fmt(rates), wave["mean_arrival_late_ms"],
         *[fmt([statistics.median(v), statistics.mean(v)]) for v in (x, y)],
         goodput, fmt(throughput), fmt([100 * v for v in hits]), args.report.name]
    b = [n, fmt(quantiles(x)), fmt(quantiles(y)), goodput, "cdf.csv"]
    ep, error = None, None
    c = ["not_measured"] * 5 + [throughput[2], "no evidence"]
    if args.ep:
        try:
            require(d["collection"]["read_diag"] == "1" and d["collection"]["nsys"]
                    and d["profile"]["started"] and d["profile"]["stopped"], "need diagnostic run")
            ep = ep_stats(args.ep, d["run_tag"])
            c = ["not_measured"]
            for op in OPS:
                c.extend([ep[op]["count"], fmt(ep[op]["ms"])])
            c.extend([throughput[2], " + ".join(p.name for p in args.ep)])
        except (OSError, TypeError, ValueError, KeyError) as exc:
            error = str(exc)
            c[-1] = "invalid evidence"
    text = "\n".join("| " + " | ".join(map(str, key + data)) + " |" for data in (a, b, c))
    (out / "rows.md").write_text(text + "\n", encoding="utf-8")
    emit(out / "summary.json", dict(
        run_tag=d["run_tag"], collection=d["collection"], reset=w["cache_reset_mode"],
        pair=d["pair_fingerprint"], workload_sha256=d["workload_sha256"], window_s=window,
        samples=n, target=key[1], offered=rates[0], completed=rates[1],
        mean_late_ms=wave["mean_arrival_late_ms"], P=w["P"], U=w["U"],
        evict_count=w["evict_count_per_rank"], seq=w["input_len"], arm=d["arm"],
        hit_l3=hits[2], hit_total=sum(hits), prefetch_verified=d.get("prefetch_verified", False), tok_s=throughput, slo_ms=args.slo_ms,
        goodput=goodput, ttft_ms=quantiles(x), tpot_ms=quantiles(y),
        ttft_mean_ms=statistics.mean(x), tpot_mean_ms=statistics.mean(y),
        ep=ep, ep_error=error, preliminary=n < 1000 or d["collection"]["read_diag"] != "0",
    ))
    print(text)
    if error is not None:
        raise ValueError("A/B saved, C rejected: " + error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    rank = commands.add_parser("rank")
    rank.add_argument("node", type=Path)
    rank.add_argument("--rank", type=int, choices=[0, 1], required=True)
    rank.add_argument("--agents", required=True)
    rank.add_argument("--tag", required=True)
    report = commands.add_parser("report")
    report.add_argument("report", type=Path)
    report.add_argument("--point", required=True)
    report.add_argument("--out", type=Path, required=True)
    report.add_argument("--baseline", type=Path)
    report.add_argument("--slo-ms", type=float, nargs=2, metavar=("TTFT", "TPOT"))
    report.add_argument("--ep", nargs=2, type=Path, metavar=("RANK0", "RANK1"))
    args = parser.parse_args()
    try:
        if args.action == "rank":
            data = extract_rank(args.node, args.rank, args.tag, args.agents)
            path = args.node / f"ep-rank{args.rank}.json"
            require(not path.exists(), f"already exists: {path}")
            emit(path, data)
            print(path, "overlap events", len(data["events"]))
        else:
            collect(args)
    except (OSError, KeyError, TypeError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
