"""Independent PD workload and evidence helpers (stdlib).

Token encoding, scheduling and Master counters follow the co-located pilot
snapshot of 2026-12-16. Never import or run its client or service scripts.
"""
import hashlib
import json
import math
import random
import re
import statistics
import time


RANKS = range(4)
PAGE = 64
SCHEMA = "prefill-ep-qos-pilot/v1"
PHASE = {"prefix": 0, "guard": 1, "new": 2, "evict": 3}
SAMPLING = {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encoded(obj):
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()


def digest(obj):
    return hashlib.sha256(encoded(obj)).hexdigest()


def positive_int(v):
    return type(v) is int and v > 0


def segment(a, rank, role, n, index=0):
    # Injective namespace within the first page (including across --seed/--round).
    # Prep and measurement diverge at the *first* suffix ID, not just a later page.
    tag = [4 * rank + PHASE[role]]
    for num, digits in ((a.seed, 11), (a.round, 6), (index, 6)):
        tag.extend((num >> (6 * i)) & 63 for i in range(digits))
    stream = hashlib.shake_256(encoded([SCHEMA, a.input_len, tag])).digest(n - len(tag))
    return [a.token_base + x for x in tag] + [a.token_base + (b & 63) for b in stream]


def workload(a):
    p = math.ceil(a.input_len * a.hit_ratio / PAGE) * PAGE
    u = a.input_len - p
    waves = [[], []]
    for r in RANKS:
        for session in range(a.requests_per_dp):
            # Session index keeps prefixes, guard tails and new tails disjoint,
            # so N concurrent requests cannot silently collapse into one hit.
            prefix = segment(a, r, "prefix", p, session)
            waves[0].append(("fill", r, prefix + segment(a, r, "guard", PAGE, session)))
            waves[-1].append(("measure", r, prefix + segment(a, r, "new", u, session)))
    manifest = [{"phase": phase, "routed_dp_rank": r, "input_len": len(ids),
                 "input_sha256": digest(ids)} for wave in waves for phase, r, ids in wave]
    spec = {"schema": SCHEMA, "seed": a.seed, "round": a.round, "input_len": a.input_len,
            "P": p, "G": PAGE, "U": u, "target_hit_ratio": a.hit_ratio,
            "constructed_prefix_ratio": p / a.input_len,
            "cache_reset_mode": "flush",
            "evict_count_per_rank": 0,
            "evict_len": 0, "token_base": a.token_base, "token_pool_size": 64,
            "requests_per_dp": a.requests_per_dp,
            "cache_source": a.cache_source,
            "ranks": list(RANKS), "sampling_params": dict(SAMPLING, max_new_tokens=a.max_new_tokens),
            "requests": manifest}
    if a.poisson_rate is not None:
        spec["poisson"] = {
            "cluster_request_rate": a.poisson_rate,
            "per_dp_request_rate": a.poisson_rate / len(RANKS),
            "dp_offsets_ms": a.dp_offsets_ms,
            "max_inflight": a.max_inflight,
        }
    return waves, spec


MASTER_GAUGE_KEYS = (
    "master_key_count",
    "master_evicted_key_count",
    "master_allocated_bytes",
    "master_total_capacity_bytes",
)
MASTER_REQUEST_KEYS = (
    "master_put_start_requests_total",
    "master_put_end_requests_total",
    "master_put_revoke_requests_total",
    "master_get_replica_list_requests_total",
    "master_exist_key_requests_total",
    "master_batch_exist_key_requests_total",
    "master_batch_exist_key_items_total",
    "master_batch_get_replica_list_requests_total",
    "master_batch_get_replica_list_items_total",
    "master_batch_put_start_requests_total",
    "master_batch_put_start_items_total",
    "master_batch_put_end_requests_total",
    "master_batch_put_end_items_total",
    "master_batch_put_revoke_requests_total",
)
MASTER_FAILURE_KEYS = (
    "master_put_start_failures_total",
    "master_put_start_alloc_failures_total",
    "master_put_end_failures_total",
    "master_put_revoke_failures_total",
    "master_get_replica_list_failures_total",
    "master_exist_key_failures_total",
    "master_batch_exist_key_failures_total",
    "master_batch_exist_key_partial_successes_total",
    "master_batch_exist_key_failed_items_total",
    "master_batch_get_replica_list_failures_total",
    "master_batch_get_replica_list_partial_successes_total",
    "master_batch_get_replica_list_failed_items_total",
    "master_batch_put_start_failures_total",
    "master_batch_put_start_partial_successes_total",
    "master_batch_put_start_failed_items_total",
    "master_batch_put_end_failures_total",
    "master_batch_put_end_partial_successes_total",
    "master_batch_put_end_failed_items_total",
    "master_batch_put_revoke_failures_total",
)
MASTER_VALUE_KEYS = MASTER_GAUGE_KEYS + MASTER_REQUEST_KEYS + MASTER_FAILURE_KEYS
SEGMENT_METRIC_RE = re.compile(
    r'^(segment_(?:allocated|total_capacity)_bytes)\{segment="([^"]+)"\}\s+(\d+)\s*$'
)


def parse_master_metrics(text):
    values, segments = {}, {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = SEGMENT_METRIC_RE.fullmatch(line)
        if match:
            name, segment, value = match.groups()
            segments.setdefault(segment, {})[name] = int(value)
            continue
        name, separator, value = line.partition(" ")
        if separator and name in MASTER_VALUE_KEYS:
            require(re.fullmatch(r"-?\d+", value.strip()) is not None,
                    f"non-integer Mooncake metric {name}: {value!r}")
            values[name] = int(value)
    missing = [name for name in MASTER_VALUE_KEYS if name not in values]
    require(not missing, f"Mooncake metrics missing required counters: {missing}")
    # Mooncake creates per-segment allocation gauges lazily on the first PUT.
    # Only infer zeros when the global counters prove that the pool is empty.
    if values["master_allocated_bytes"] == 0 and values["master_key_count"] == 0:
        for item in segments.values():
            require(item.get("segment_allocated_bytes", 0) == 0,
                    "nonzero segment allocation in an empty pool")
            item.setdefault("segment_allocated_bytes", 0)
    require(segments and all(len(item) == 2 for item in segments.values()),
            "Mooncake metrics missing segment allocated/total bytes")
    return values, segments


def validate_fill_put(report):
    state = report.get("storage_master")
    if state is None:
        return
    snapshots = state["snapshots"]
    before = next(item for item in snapshots if item["phase"] == "preflight")
    after = snapshots[-1]
    require(after["phase"] == "fill", "fill PUT validation requires a fill snapshot")
    keys = (
        "master_key_count",
        "master_evicted_key_count",
        "master_allocated_bytes",
        "master_batch_put_start_requests_total",
        "master_batch_put_end_requests_total",
        "master_batch_put_start_items_total",
        "master_batch_put_end_items_total",
    )
    delta = {name: after["metrics"][name] - before["metrics"][name] for name in keys}
    state["fill_put_delta"] = delta
    require(delta["master_batch_put_end_requests_total"] > 0
            and delta["master_batch_put_end_items_total"] > 0,
            f"fill produced no new completed Mooncake batch PUT: {delta}")


def events(response, deadline):
    data = []
    for raw in response:
        now = time.perf_counter()
        require(now <= deadline, "SSE request deadline exceeded")
        line = raw.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            data.append(line[5:].lstrip(b" "))
        elif not line and data:
            payload = b"\n".join(data).strip()
            data.clear()
            if payload:
                yield now, payload


def compute_tpot(first_token_ts, end_ts, completion_tokens):
    if completion_tokens <= 1:
        return None
    return (end_ts - first_token_ts) * 1000 / (completion_tokens - 1)


def full_local_or_storage(cache, prefix):
    # Accept source ambiguity only with a full prefix and no device reuse.
    return (all(type(cache.get(k)) is int and cache[k] >= 0
                for k in ("device", "host", "storage", "total"))
            and cache["device"] == 0
            and cache["total"] == prefix == cache["host"] + cache["storage"])


def verify_prefetch_evidence(report):
    """Pair every measured request with exactly one completed same-DP READ."""
    seen = set()
    w = report["workload"]
    for row in report["requests"]:
        if row["phase"] != "measure":
            continue
        rid = row.get("request_id")
        require(rid and rid not in seen, "missing or duplicate request ID")
        seen.add(rid)
        events = report["prefetch_diagnostics"][str(row["dp_rank"])]
        matches = [e for e in events if e["request_id"] == rid]
        require(len(matches) == 1, f"{rid}: missing or ambiguous prefetch")
        e = matches[0]
        require(full_local_or_storage(row["cache"], w["P"])
                and e["state"] == "completed" and not e["truncated"]
                and e["requested_prefetch_length"] == e["allocated_prefetch_length"] == w["input_len"]
                and e["storage_hit_length"] == e["completed_prefetch_tokens"] == w["P"],
                f"{rid}: incomplete prefetch or wrong total hit")


def validate_flush(before, after, fill, flushed):
    for rows in (before, after):
        require([r["rank"] for r in rows] == list(RANKS), "missing DP flush evidence")
    for prev, now in zip(before, after):
        require(now["flush_epoch"] == prev["flush_epoch"] + 1
                and now["host_free_tokens"] == now["host_capacity"]
                and now["l1_free_tokens"] >= now["l1_capacity"]
                and now["prefetch_tokens_occupied"] == 0,
                f"DP {now['rank']}: incomplete local reset")
    for key in (*MASTER_GAUGE_KEYS, "master_batch_put_end_items_total"):
        require(fill["metrics"][key] == flushed["metrics"][key],
                f"L3 changed across flush: {key}")
    require(fill["segments"] == flushed["segments"], "L3 segments changed across flush")


def poisson_arrivals(a, rank, count, first):
    """Yield deterministic per-DP exponential arrivals; four streams sum to the cluster rate."""
    rng = random.Random(a.seed * 2**32 + a.round * len(RANKS) + rank)
    target = first
    for _ in range(count):
        interval = rng.expovariate(a.poisson_rate / len(RANKS))
        target += interval
        yield target, interval


def wave_summary(rows):
    attempted = len(rows)
    passed = sum(row["status"] == "passed" for row in rows)
    starts = [row["start_monotonic_s"] for row in rows if "start_monotonic_s" in row]
    scheduled = [row["scheduled_start_monotonic_s"] for row in rows
                 if "scheduled_start_monotonic_s" in row]
    last_end = max(row["end_monotonic_s"] for row in rows) if rows else None
    window = last_end - min(starts) if starts else None
    scheduled_window = last_end - min(scheduled) if scheduled else None
    offered_window = max(starts) - min(scheduled) if starts and scheduled else None
    late_ms = [(row["start_monotonic_s"] - row["scheduled_start_monotonic_s"]) * 1000
               for row in rows
               if "start_monotonic_s" in row and "scheduled_start_monotonic_s" in row]
    return {
        "attempted": attempted,
        "passed": passed,
        "window_s": window,
        "window_service_rate_req_s": attempted / window if passed == attempted and window else None,
        "scheduled_window_s": scheduled_window,
        "window_offered_rate_req_s": attempted / offered_window if offered_window else None,
        "window_completed_rate_req_s": passed / scheduled_window if scheduled_window else None,
        "ttft_p50_ms": statistics.median(
            [row["ttft_ms"] for row in rows if row.get("ttft_ms") is not None] or [None]),
        "tpot_p50_ms": statistics.median(
            [row["tpot_ms"] for row in rows if row.get("tpot_ms") is not None] or [None]),
        "mean_arrival_late_ms": sum(late_ms) / len(late_ms) if late_ms else None,
        "max_arrival_late_ms": max(late_ms) if late_ms else None,
    }
