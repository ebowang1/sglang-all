#!/usr/bin/env python3
"""Paired HiCache pilot. Offline by default. Use --run only on a dedicated server.

The default evicts with synthetic requests. Explicit storage-only flush mode
resets all local DP caches once between drained fill and measurement.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


RANKS = range(4)
PAGE = 64
SCHEMA = "prefill-ep-qos-pilot/v1"
BASE_MODEL = "/data/models/GLM-5-FP8"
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
    if a.hit_ratio is not None:
        p = math.ceil(a.input_len * a.hit_ratio / PAGE) * PAGE
    else:
        p = a.prefix_len if a.prefix_len is not None else a.input_len * 19 // 20
    u = a.input_len - p
    mode = getattr(a, "cache_reset_mode", "eviction")
    count = 0 if mode == "flush" else a.evict_count
    host = getattr(a, "host_prefix_len", 0)
    waves = [[] for _ in range(count + 2 + (a.requests_per_dp if host else 0))]
    for r in RANKS:
        for session in range(a.requests_per_dp):
            # Session index keeps prefixes, guard tails and new tails disjoint,
            # so N concurrent requests cannot silently collapse into one hit.
            prefix = segment(a, r, "prefix", p, session)
            waves[0].append(("fill", r, prefix + segment(a, r, "guard", PAGE, session)))
            if host:
                # One nonmatching token keeps the whole host prefix eligible, but
                # cannot populate an extra cache page. Warm one session/DP at a time.
                guard = a.token_base + (prefix[host] - a.token_base + 1) % 64
                waves[session + 1].append((f"warm_{session}", r, prefix[:host] + [guard]))
            waves[-1].append(("measure", r, prefix + segment(a, r, "new", u, session)))
        for i in range(count):
            waves[i + 1].append((f"evict_{i}", r, segment(a, r, "evict", a.evict_len, i)))
    manifest = [{"phase": phase, "routed_dp_rank": r, "input_len": len(ids),
                 "input_sha256": digest(ids)} for wave in waves for phase, r, ids in wave]
    spec = {"schema": SCHEMA, "seed": a.seed, "round": a.round, "input_len": a.input_len,
            "P": p, "G": PAGE, "U": u, "target_hit_ratio": a.hit_ratio,
            "constructed_prefix_ratio": p / a.input_len,
            "cache_reset_mode": mode,
            "evict_count_per_rank": count,
            "evict_len": a.evict_len if count else 0, "token_base": a.token_base, "token_pool_size": 64,
            "requests_per_dp": a.requests_per_dp,
            "cache_source": a.cache_source,
            "ranks": list(RANKS), "sampling_params": dict(SAMPLING, max_new_tokens=a.max_new_tokens),
            "requests": manifest}
    if host:
        spec["host_prefix_len"] = host
        spec["storage_prefix_len"] = p - host
    if a.rolling:
        spec["rolling"] = {
            "request_stagger_ms": a.request_stagger_ms,
            "dp_offsets_ms": a.dp_offsets_ms,
            "max_inflight": a.max_inflight,
        }
    if a.poisson_rate is not None:
        spec["poisson"] = {
            "cluster_request_rate": a.poisson_rate,
            "per_dp_request_rate": a.poisson_rate / len(RANKS),
            "dp_offsets_ms": a.dp_offsets_ms,
            "max_inflight": a.max_inflight,
        }
    return waves, spec


def open_http(a, path, data=None, timeout=None):
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(a.base_url.rstrip("/") + path, data=data, headers=headers)
    return urlopen(req, timeout=min(a.timeout, timeout) if timeout else a.timeout)


def get_json(a, path, obj=None, timeout=None):
    with open_http(a, path, None if obj is None else encoded(obj), timeout) as response:
        return json.load(response)


def server_info(a, timeout=None):
    try:
        return get_json(a, "/server_info", timeout=timeout)
    except HTTPError as exc:
        if exc.code != 404:
            raise
    return get_json(a, "/get_server_info", timeout=timeout)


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


def init_master_metrics(raw, a, report):
    if a.cache_source != "storage":
        return
    extra = raw.get("hicache_storage_backend_extra_config")
    if isinstance(extra, str):
        extra = json.loads(extra)
    require(isinstance(extra, dict), "missing Mooncake storage extra_config")
    address = extra.get("master_server_address")
    port = extra.get("master_metrics_port")
    require(isinstance(address, str) and address and "://" not in address,
            "invalid Mooncake master_server_address")
    require(positive_int(port) and port <= 65535, "invalid Mooncake master_metrics_port")
    master = urlsplit("http://" + address)
    require(master.hostname is not None and master.port is not None
            and master.username is None and master.password is None
            and master.path in ("", "/") and not master.query and not master.fragment,
            "Mooncake master address must be host:port without credentials/path")
    host = f"[{master.hostname}]" if ":" in master.hostname else master.hostname
    report["storage_master"] = {
        "metrics_url": f"http://{host}:{port}/metrics",
        "snapshots": [],
    }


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
    require(segments and all(len(item) == 2 for item in segments.values()),
            "Mooncake metrics missing segment allocated/total bytes")
    return values, segments


def master_snapshot(a, report, phase, *, drained=False):
    state = report.get("storage_master")
    if state is None:
        return None
    with urlopen(state["metrics_url"], timeout=min(a.timeout, 15)) as response:
        text = response.read().decode("utf-8", errors="strict")
    values, segments = parse_master_metrics(text)
    failures = {name: values[name] for name in MASTER_FAILURE_KEYS if values[name]}
    require(not failures, f"{phase}: Mooncake master operation failures: {failures}")
    if drained:
        for prefix in ("master_put", "master_batch_put"):
            require(values[f"{prefix}_start_requests_total"] == values[f"{prefix}_end_requests_total"],
                    f"{phase}: {prefix} request start/end not drained")
        require(values["master_batch_put_start_items_total"]
                == values["master_batch_put_end_items_total"],
                f"{phase}: batch PUT item start/end not drained")
    snapshot = {
        "phase": phase,
        "monotonic_s": time.perf_counter(),
        "metrics": values,
        "segments": segments,
    }
    state["snapshots"].append(snapshot)
    require(values["master_evicted_key_count"] == 0, f"{phase}: L3 eviction detected")
    if a.expected_l3_bytes is not None:
        require(values["master_total_capacity_bytes"] == a.expected_l3_bytes,
                f"{phase}: unexpected L3 capacity")
    return snapshot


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


FIXED = {"dp_size": 4, "tp_size": 16, "ep_size": 16, "nnodes": 2, "pp_size": 1,
         "device": "cuda", "enable_dp_attention": True, "moe_a2a_backend": "deepep",
         "attention_backend": "dsa", "enable_torch_compile": False, "enable_mixed_chunk": False,
         "enable_single_batch_overlap": False, "enable_two_batch_overlap": False,
         "enable_pdmux": False, "disaggregation_mode": "null", "speculative_algorithm": None,
         "enable_hierarchical_cache": True, "disable_radix_cache": False, "page_size": PAGE,
         "enable_cache_report": True, "hicache_write_policy": "write_through",
         "hicache_io_backend": "kernel",
         # ServerArgs divides the launcher's 16384-token chunk by DP size.
         "radix_eviction_policy": "lru", "chunked_prefill_size": 16384 // len(RANKS)}
PAIR_KEYS = ("tokenizer_path", "revision", "weight_version", "dtype", "quantization", "kv_cache_dtype",
             "deepep_mode", "deepep_config", "hicache_ratio", "hicache_size", "hicache_mem_layout",
             "mem_fraction_static", "max_running_requests", "max_prefill_tokens", "schedule_policy",
             "prefill_attention_backend", "decode_attention_backend", "cuda_graph_config")


def canonical(value):
    """Reduce a config value to plain JSON-compatible data before comparing.

    ``/server_info`` returns ``dataclasses.asdict(server_args)`` while each DP
    state comes from ``dict(vars(...))``; the same ``CudaGraphConfig`` therefore
    arrives as a nested dict on one path and as a dataclass instance on the
    other. Comparing the raw shapes fails even when the settings are identical.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: canonical(getattr(value, f.name))
                for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return canonical(to_dict())
    return repr(value)


GRAPH_PHASES = ("decode", "prefill")
# Fields the scheduler resolves or mutates after launch. The head copy of
# server_args keeps the pre-resolution value (None) while a DP reports the
# effective one, and the decode graph shape list grows during capture. Comparing
# them literally can never match, so only the stable identity is kept.
RESOLVED_AT_RUNTIME = ("prefill_attention_backend", "decode_attention_backend")


def read_budget(raw):
    """Compare the limit across ranks and arms, excluding dynamic Store ports."""
    extra = raw.get("hicache_storage_backend_extra_config") or {}
    if isinstance(extra, str):
        extra = json.loads(extra)
    if not isinstance(extra, dict) or "l3_read_wqe_limit" not in extra:
        return {}
    limit = extra["l3_read_wqe_limit"]
    require(positive_int(limit) and limit <= 65535, "invalid L3 READ WQE limit")
    budget = {"l3_read_wqe_limit": limit}
    if "l3_read_pause_slots" in extra:
        slots = extra["l3_read_pause_slots"]
        require(positive_int(slots) and slots in (1, 8), "invalid L3 READ pause slots")
        budget["l3_read_pause_slots"] = slots
    return budget


def prefill_controls(raw):
    """Include the effective per-DP cap and window policy in paired reports."""
    limit = raw.get("prefill_max_requests")
    require(limit is None or positive_int(limit), "invalid prefill_max_requests")
    mode = (raw.get("extra_metric_labels") or {}).get("qos_ep_window")
    require(mode in (None, "outer", "data", "early_read"), "invalid qos_ep_window")
    return {"prefill_max_requests": limit, "qos_ep_window": mode}


def identity_of(raw):
    """Extract the arm-relevant settings that are stable across head and DP."""
    cfg = {k: canonical(raw[k]) for k in (*FIXED, "model_path", *PAIR_KEYS)
           if k in raw}
    # Arm switches belong in the identity: a DP on the other mechanism must never
    # pass as part of this arm's server.
    for key in ("enable_prefill_ep_qos", "hicache_nic_h2d", "enable_hicache_l3_rdma_qos"):
        cfg[key] = canonical(raw.get(key))
    cfg.update(read_budget(raw))
    cfg.update(prefill_controls(raw))
    graph = cfg.get("cuda_graph_config") or {}
    cfg["cuda_graph_config"] = {
        phase: {"backend": (graph.get(phase) or {}).get("backend")}
        for phase in GRAPH_PHASES
    }
    for key in RESOLVED_AT_RUNTIME:
        # Keep the value only when both sides actually report one.
        cfg.pop(key, None)
    # The build fingerprint decides whether two arms are comparable at all.
    cfg["qos_build"] = (raw.get("extra_metric_labels") or {}).get("qos_build")
    return cfg


def same_identity(a, b):
    """Return the first differing key, or None when the two identities match."""
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            return key
        if a[key] != b[key]:
            return key
    return None


def settings(raw, a):
    # `hnd` and `uniq` are alternative measurement arms; both must show the other
    # mechanism off, so a partially configured server can never be reported as clean.
    expected = {
        **FIXED,
        "model_path": a.model,
        "enable_prefill_ep_qos": a.arm in ("uniq", "both"),
        "hicache_nic_h2d": a.arm == "hnd",
        "enable_hicache_l3_rdma_qos": a.arm in ("rdma", "both"),
        "hicache_storage_backend": "mooncake" if a.cache_source == "storage" else None,
    }
    for key, wanted in expected.items():
        require(key in raw and type(raw[key]) is type(wanted) and raw[key] == wanted,
                f"{key}: expected {wanted!r}, got {raw.get(key)!r} (or missing)")
    cfg = {k: canonical(raw[k]) for k in (*expected, *PAIR_KEYS)}
    require(cfg["cuda_graph_config"]["prefill"]["backend"] == "disabled", "Prefill must be eager in both arms")
    require(cfg["deepep_mode"] in ("normal", "auto"), "normal DeepEP Prefill required")
    require(cfg["prefill_attention_backend"] in (None, "dsa"), "effective Prefill backend must be dsa")
    require(cfg["hicache_mem_layout"] in ("layer_first", "page_first"), "unsupported HiCache layout")
    if a.arm == "static":
        cfg["static_prio"] = {
            "ep_traffic_class": a.ep_traffic_class,
            "l3_traffic_class": a.l3_traffic_class,
        }
    if a.arm == "hnd":
        # The NIC arm is only meaningful with a usable engine; its knobs are part
        # of the arm identity, so they travel into the report.
        nic_keys = ("hicache_nic_max_fetch", "hicache_nic_num_qps", "hicache_nic_qp_depth")
        require(all(k in raw for k in (*nic_keys, "hicache_nic_traffic_class")),
                "NIC H2D knobs are missing from server_info")
        knobs = {k: raw[k] for k in nic_keys}
        require(all(positive_int(v) for v in knobs.values()),
                "NIC H2D knobs must be positive on the hnd arm")
        traffic_class = raw["hicache_nic_traffic_class"]
        require(type(traffic_class) is int and 0 <= traffic_class <= 255,
                "NIC H2D traffic class must be in [0, 255]")
        cfg.update(knobs)
        cfg["hicache_nic"] = {
            "max_fetch": knobs["hicache_nic_max_fetch"],
            "num_qps": knobs["hicache_nic_num_qps"],
            "qp_depth": knobs["hicache_nic_qp_depth"],
            "device": raw.get("hicache_nic_device"),
            "traffic_class": traffic_class,
        }
    build = raw["extra_metric_labels"]["qos_build"]
    require(isinstance(build, str) and re.fullmatch(r"[0-9a-f]{64}", build), "missing/invalid qos_build SHA256")
    cfg["qos_build"] = build
    cfg.update(prefill_controls(raw))
    if a.cache_source == "storage":
        cfg.update(read_budget(raw))
    return cfg


def inspect_server(raw, a):
    cfg = settings(raw, a)
    # Compare only the arm-stable identity; the head copy keeps pre-resolution
    # attention backends and a shorter decode graph list than a live DP.
    head_identity = identity_of(raw)
    ranks = {}
    for st in raw["internal_states"]:
        differ = same_identity(head_identity, identity_of(st))
        require(differ is None,
                f"DP state differs from head at {differ!r}; "
                f"head={head_identity.get(differ)!r} dp={identity_of(st).get(differ)!r}")
        l2 = st["hicache_l2"]
        r, cap, host = l2["dp_rank"], st["memory_usage"]["token_capacity"], l2["host_token_capacity"]
        require(type(r) is int and r in RANKS and r not in ranks, "duplicate/invalid DP state")
        require(positive_int(cap) and positive_int(host) and type(l2["write_drained"]) is bool,
                f"DP {r}: missing capacity/write-drain evidence")
        storage = st.get("hicache_storage") or {}
        storage_idle = storage.get("idle") is True
        if a.cache_source == "storage":
            require(storage.get("enabled") is True and type(storage.get("idle")) is bool,
                    f"DP {r}: missing Mooncake storage backup status")
        ranks[r] = {"rank": r,
                    "flush_epoch": l2.get("flush_epoch"),
                    "device_epoch": l2.get("device_epoch"),
                    "l1_free_tokens": l2.get("l1_free_tokens"),
                    "host_free_tokens": l2.get("host_free_tokens"),
                    "prefetch_tokens_occupied": l2.get("prefetch_tokens_occupied"),
                    "prefetch_capacity_limit": l2.get("prefetch_capacity_limit"),
                    "diag_enabled": l2.get("prefetch_diagnostics") is not None,
                    "l1_capacity": cap, "host_capacity": host,
                    "write_drained": l2["write_drained"],
                    "storage_idle": storage_idle,
                    "storage_backup": storage}
    require(set(ranks) == set(RANKS), "need one live state for each DP 0..3")
    rows = [ranks[r] for r in RANKS]
    version = raw["version"]
    require(isinstance(version, str) and version.strip(), "missing SGLang version")
    cfg.update(version=version, max_req_input_len=raw["max_req_input_len"],
               capacities=[[row["l1_capacity"], row["host_capacity"]] for row in rows])
    cfg["prefetch_diag_enabled"] = [row["diag_enabled"] for row in rows]
    return cfg, rows


def admit(a, report):
    raw = server_info(a)
    cfg, rows = inspect_server(raw, a)
    init_master_metrics(raw, a, report)
    report["server"] = cfg  # allowlisted, never save raw server_info (can contain secrets)
    p = report["workload"]["P"]
    flush = a.cache_reset_mode == "flush"
    longest = a.input_len if flush else max(a.input_len, a.evict_len)
    require(positive_int(cfg["max_req_input_len"]) and longest < cfg["max_req_input_len"],
            "input length exceeds reported serving limit")
    eviction = a.evict_count * a.evict_len
    for row in rows:
        if a.require_prefetch_diag:
            require(row["diag_enabled"], f"DP {row['rank']}: enable SGLANG_HICACHE_PREFETCH_DIAG=1")
        if flush:
            require(row["host_capacity"] >= a.input_len, "L2 cannot stage a full request")
            require(all(type(row[k]) is int for k in
                        ("flush_epoch", "host_free_tokens", "l1_free_tokens", "prefetch_tokens_occupied")),
                    "flush requires current server with per-DP reset evidence")
            if a.host_prefix_len:
                check_mixed_capacity(report["workload"], row)
        elif a.cache_source == "storage":
            # L3 mode must evict the target from both local tiers while leaving
            # the remote Mooncake copy intact. This is a conservative floor.
            require(eviction >= row["l1_capacity"] + row["host_capacity"],
                    f"DP {row['rank']}: L3 mode needs eviction >= L1+L2 capacity")
        else:
            require(eviction >= row["l1_capacity"], f"DP {row['rank']}: increase eviction volume to at least L1 capacity")
            require(eviction + a.requests_per_dp * (p + PAGE) <= row["host_capacity"],
                    f"DP {row['rank']}: need more L2 or less eviction for {a.requests_per_dp} sessions")
    model = get_json(a, "/model_info")
    require(model["model_path"] == a.model and model["is_generation"] is True and
            a.model_arch in model["architectures"],
            f"require a generating server with architecture {a.model_arch}")
    model_keys = ("model_path", "model_type", "architectures", "tokenizer_path", "weight_version")
    report["model"] = {k: model[k] for k in model_keys}
    ids = [[i] for i in range(a.token_base, a.token_base + 64)]
    # Restrict the synthetic vocabulary to unique printable ASCII characters.
    # A tokenizer that ignores skip_special_tokens may otherwise round-trip a
    # multi-character control token and incorrectly admit it as ordinary text.
    texts = get_json(a, "/detokenize", {"tokens": ids, "skip_special_tokens": True})["text"]
    require(isinstance(texts, list) and len(texts) == 64 and
            all(isinstance(t, str) and len(t) == 1 and '!' <= t <= '~' for t in texts) and
            len(set(texts)) == 64,
            "token pool must decode to 64 distinct printable ASCII characters; check --token-base in both arms")
    check = get_json(a, "/tokenize", {"prompt": texts, "add_special_tokens": False})["tokens"]
    require(check == ids, "token pool is not ordinary, exact round-trippable serving vocabulary")
    # Pool allocation and the derived input limit are measured after launch.
    # Record them, but do not treat a one-page allocator variation as a change
    # of software build; capacity suitability and observed hits are checked too.
    # Arm-defining switches are excluded from the pair identity; everything else
    # must match so a difference can only come from the mechanism under test.
    ARM_KEYS = ("enable_prefill_ep_qos", "hicache_nic_h2d", "hicache_nic",
                "hicache_nic_max_fetch", "hicache_nic_num_qps", "hicache_nic_qp_depth",
                "hicache_nic_traffic_class", "enable_hicache_l3_rdma_qos", "static_prio",
                "capacities", "max_req_input_len")
    pair_cfg = {k: v for k, v in cfg.items() if k not in ARM_KEYS}
    report["pair_fingerprint"] = digest([
        pair_cfg, report["model"], texts, report["workload_sha256"],
        report["collection"], report.get("storage_master", {}).get("metrics_url"),
    ])
    if a.arm != "default":
        with open(a.paired_default, encoding="utf-8") as f:
            baseline = json.load(f)
        require(baseline.get("schema") == SCHEMA and baseline.get("status") == "passed" and
                baseline.get("arm") == "default"
                and baseline["server"]["enable_prefill_ep_qos"] is False
                and baseline["server"]["hicache_nic_h2d"] is False
                and baseline["server"].get("enable_hicache_l3_rdma_qos", False) is False,
                "paired default must be a passed measurement from this client (not dry-run)")
        if a.verify_prefetch:
            require(baseline.get("prefetch_verified"), "unverified Default")
            verify_prefetch_evidence(baseline)
        require(report["pair_fingerprint"] == baseline["pair_fingerprint"],
                "paired default build/version, model, settings, vocabulary or workload differ")
        caps = baseline["server"]["capacities"]
        require(isinstance(caps, list) and len(caps) == len(rows) and
                all(isinstance(c, list) and len(c) == 2 and all(positive_int(x) for x in c) for c in caps),
                "invalid default capacity snapshot")
        # Per DP: allow one L1 page and its corresponding ratio-scaled L2 pages.
        tolerance = (PAGE, PAGE * max(1, math.ceil(cfg["hicache_ratio"])))
        deltas = [[now - before for now, before in zip(cur, old)]
                  for cur, old in zip(cfg["capacities"], caps)]
        report["capacity_delta_tokens"] = deltas
        require(all(abs(d) <= tol for delta in deltas for d, tol in zip(delta, tolerance)),
                "paired GPU/Host capacities differ beyond page tolerance; match capacity before comparing")
        report["paired_default"] = str(a.paired_default)
    return cfg


def barrier(a, cfg, report, label):
    # Loads establish scheduler idleness; the independent write_drained query observes
    # each *reporting rank's* queue/stream. Neither proves the target page is still in L2.
    entry = {"after": label, "polls": 0, "passed": False}
    report["barriers"].append(entry)
    start = time.monotonic()
    end = start + a.barrier_timeout
    for _ in range(120):
        remaining = end - time.monotonic()
        if remaining <= 0:
            break
        entry["polls"] += 1
        loads = get_json(a, "/get_load", timeout=remaining)
        active = {row["dp_rank"]: row["num_reqs"] for row in loads}
        require(len(loads) == 4 and sorted(active) == list(RANKS) and
                all(type(n) is int and n >= 0 for n in active.values()), "incomplete /get_load for DP 0..3")
        remaining = end - time.monotonic()
        if remaining <= 0:
            break
        seen, rows = inspect_server(server_info(a, timeout=remaining), a)
        require(seen == cfg, "server identity/configuration changed during pilot")
        entry.update(ranks=[dict(row, active_requests=active[row["rank"]]) for row in rows],
                     elapsed_s=time.monotonic() - start)
        storage_idle = all(row["storage_idle"] for row in rows)
        if a.cache_reset_mode == "flush":
            storage_idle = storage_idle and all(row["prefetch_tokens_occupied"] == 0 for row in rows)
        if (time.monotonic() <= end and not any(active.values())
                and all(row["write_drained"] for row in rows)
                and (a.cache_source != "storage" or storage_idle)):
            entry["passed"] = True
            return
        time.sleep(min(0.5, max(0, end - time.monotonic())))
    raise TimeoutError(f"{label}: D2H drain/idleness not observed on all four reporting ranks")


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


def check_meta(meta, row, ids_len, expected_tokens, cache_source, expected_new_tokens=1,
               *, verify_prefetch=False, host_prefix_len=0):
    counts = meta.get("cached_tokens_details")
    total = meta.get("cached_tokens")
    # A cold request has no details in SGLang. Never infer a missing host/device count for a hit.
    if counts is None and type(total) is int and total == 0:
        counts = {"device": 0, "host": 0}
    counts = counts or {}
    if host_prefix_len:
        require(cache_source == "storage" and 0 < host_prefix_len < expected_tokens
                and not verify_prefetch, "invalid mixed-cache expectation")
    want = {
        "host": expected_tokens if cache_source == "host" else host_prefix_len,
        "device": 0,
        "storage": expected_tokens - host_prefix_len if cache_source == "storage" else 0,
        "total": expected_tokens,
    }
    cache = {"host": counts.get("host"), "device": counts.get("device"),
             "storage": counts.get("storage", 0), "total": total}
    row.update(cache=cache, expected_cache=want, dp_rank=meta.get("dp_rank"),
               request_id=meta.get("id"),
               prompt_tokens=meta.get("prompt_tokens"), completion_tokens=meta.get("completion_tokens"),
               finish_reason=meta.get("finish_reason"))
    row["cache_pass"] = all(type(cache[k]) is int and cache[k] == v for k, v in want.items())
    require(type(row["dp_rank"]) is int and row["dp_rank"] == row["routed_dp_rank"], "DP routing not verified")
    require(row["prompt_tokens"] == ids_len and type(row["completion_tokens"]) is int
            and row["completion_tokens"] == expected_new_tokens,
            "unexpected prompt/completion token count")
    require((row["finish_reason"] or {}).get("type") in ("length", "stop"), f"abnormal finish: {row['finish_reason']}")
    if verify_prefetch:
        require(full_local_or_storage(cache, expected_tokens), f"incomplete cache hit: {cache}")
    else:
        require(row["cache_pass"], f"cache source/length mismatch: {cache} != {want}")


def send_one(a, spec, job, row, gate):
    phase, rank, ids = job
    measure = phase == "measure"
    host = spec.get("host_prefix_len", 0)
    expected = spec["P"] if measure else host if phase.startswith("warm_") else 0
    row.update(status="failed", ttft_ms=None, tpot_ms=None, cache=None, cache_pass=None, error=None)
    meta = {}
    try:
        sampling = dict(SAMPLING, max_new_tokens=a.max_new_tokens if measure else 1)
        data = encoded({"input_ids": ids, "routed_dp_rank": rank, "stream": measure, "sampling_params": sampling})
        gate.wait(timeout=a.timeout)
        start = row["start_monotonic_s"] = time.perf_counter()
        with open_http(a, "/generate", data) as res:
            first_token_ts = None
            if measure:
                require(res.headers.get_content_type() == "text/event-stream", "expected /generate SSE")
                done = False
                for ts, payload in events(res, start + a.timeout):
                    if payload == b"[DONE]":
                        done = True
                        break
                    event = json.loads(payload)
                    require("error" not in event, f"SSE error: {str(event.get('error'))[:300]}")
                    meta.update(event.get("meta_info") or {})
                    count = meta.get("completion_tokens")
                    output = event.get("output_ids") or []
                    has_token = (type(count) is int and count > 0) or any(type(i) is int and i >= 0 for i in output)
                    if has_token and row["ttft_ms"] is None:
                        first_token_ts = ts
                        row["ttft_ms"] = (ts - start) * 1000
                        row["first_token_evidence"] = {"completion_tokens": count, "output_ids": output}
                require(done and row["ttft_ms"] is not None, "incomplete stream or no generated token")
            else:
                meta = json.load(res)["meta_info"]
            row["end_monotonic_s"] = time.perf_counter()
            if first_token_ts is not None:
                row["tpot_ms"] = compute_tpot(
                    first_token_ts, row["end_monotonic_s"], meta["completion_tokens"])
        options = {}
        if measure and host:
            options["host_prefix_len"] = host
        if measure and getattr(a, "verify_prefetch", False):
            options["verify_prefetch"] = True
        check_meta(meta, row, len(ids), expected, spec["cache_source"],
                   a.max_new_tokens if measure else 1, **options)
        row["status"] = "passed"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        if meta and row["cache"] is None:
            # A truncated stream may already contain useful observations; keep them
            # without accepting the failed request or including it in a valid rate.
            try:
                check_meta(meta, row, len(ids), expected, spec["cache_source"],
                           a.max_new_tokens if measure else 1, host_prefix_len=host if measure else 0)
            except (ValueError, AttributeError, TypeError):
                pass
    finally:
        row.setdefault("end_monotonic_s", time.perf_counter())


def post_text(a, path, payload, timeout=120):
    """POST and read a plain-text response; profile endpoints are not JSON.

    ``/start_profile`` and ``/stop_profile`` return ``Start profiling.`` /
    ``Stop profiling. This will take some time.`` as text, so ``get_json`` would
    raise ``JSONDecodeError`` even on success.
    """
    with open_http(a, path, encoded(payload), timeout) as res:
        body = res.read().decode("utf-8", errors="replace").strip()
    require(res.status == 200, f"{path} returned HTTP {res.status}: {body[:200]}")
    return body


def start_profile(a, report):
    # Only the measured wave belongs in the attribution report. Preparation and
    # eviction have many more EP calls and would drown the four target requests.
    post_text(a, "/start_profile", {
        "output_dir": a.profile_dir,
        "activities": ["CUDA_PROFILER"] if a.nsys else ["CPU", "GPU"],
        "profile_prefix": f"{a.arm}-r{a.round}-len{a.input_len}",
    }, timeout=120)
    report["profile"] = {"output_dir": a.profile_dir, "started": True, "stopped": False,
                         "mode": "nsys" if a.nsys else "kineto"}


def flush_local(a, report, cfg):
    """One administrative reset after the fill barrier. Never clear L3."""
    snapshots = report["storage_master"]["snapshots"]
    pre, fill = snapshots[0], snapshots[-1]
    before = report["barriers"][-1]
    require(fill["phase"] == before["after"] == "fill" and before["passed"],
            "flush requires drained fill")
    for key in ("master_key_count", "master_allocated_bytes"):
        require(fill["metrics"][key] > pre["metrics"][key], f"no fill growth: {key}")
    evidence = report["flush"] = {"passed": False}
    body = post_text(a, "/flush_cache", {}, timeout=a.barrier_timeout)
    evidence["response"] = body[:200]
    require(body.startswith("Cache flushed."), "flush not acknowledged")
    barrier(a, cfg, report, "flush")
    after = master_snapshot(a, report, "flush", drained=True)
    validate_flush(before["ranks"], report["barriers"][-1]["ranks"], fill, after)
    evidence["passed"] = True


def check_mixed_capacity(spec, row):
    dp = row["rank"]
    host, n = spec["host_prefix_len"], spec["requests_per_dp"]
    in_flight = (spec.get("rolling") or spec.get("poisson") or {}).get("max_inflight", n)
    page_budget = math.ceil((spec["input_len"] + spec["sampling_params"]["max_new_tokens"]) / PAGE) * PAGE
    require(type(row.get("device_epoch")) is int, f"DP {dp}: need device-only eviction support")
    require(row["l1_capacity"] >= max(n * host, in_flight * page_budget),
            f"DP {dp}: insufficient GPU KV for warming or concurrent inputs")
    require(row["host_capacity"] >= n * page_budget,
            f"DP {dp}: insufficient L2 for all prefixes and prefetch staging")
    limit = row.get("prefetch_capacity_limit")
    require(positive_int(limit) and (in_flight - 1) * (spec["input_len"] - host) < limit,
            f"DP {dp}: prefetch budget too small for concurrency")


def validate_demotion(spec, before, after, warm, demoted):
    target = spec["requests_per_dp"] * spec["host_prefix_len"]
    for rows in (before, after):
        require([r["rank"] for r in rows] == list(RANKS), "missing DP device eviction evidence")
    for prev, now in zip(before, after):
        require(now["device_epoch"] == prev["device_epoch"] + 1
                and now["flush_epoch"] == prev["flush_epoch"]
                and now["l1_free_tokens"] >= now["l1_capacity"]
                and now["l1_free_tokens"] - prev["l1_free_tokens"] == target
                and prev["host_free_tokens"] == now["host_free_tokens"] == now["host_capacity"] - target
                and now["prefetch_tokens_occupied"] == 0,
                f"DP {now['rank']}: expected {target} tokens retained only in L2")
    for key in (*MASTER_GAUGE_KEYS, "master_batch_put_end_items_total"):
        require(warm["metrics"][key] == demoted["metrics"][key], f"L3 changed during demotion: {key}")
    require(warm["segments"] == demoted["segments"], "L3 segments changed during demotion")


def demote_warm_prefixes(a, report, cfg):
    before = report["barriers"][-1]
    warm = report["storage_master"]["snapshots"][-1]
    evidence = report["device_eviction"] = {"passed": False}
    require(before["passed"] and before["after"] == warm["phase"]
            and warm["phase"].startswith("warm_"), "need drained host warmup")
    body = post_text(a, "/flush_cache_device", {}, timeout=a.barrier_timeout)
    require(body.startswith("Device cache evicted."), "device eviction not acknowledged")
    barrier(a, cfg, report, "device_eviction")
    after = master_snapshot(a, report, "device_eviction", drained=True)
    validate_demotion(report["workload"], before["ranks"], report["barriers"][-1]["ranks"], warm, after)
    evidence["passed"] = True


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


def collect_diagnostics(a, report):
    # Outside the timed window. Preserve evidence even on a failed measurement.
    states = server_info(a, timeout=min(15, a.timeout))["internal_states"]
    diag = {}
    for st in states:
        l2 = st["hicache_l2"]
        history = l2.get("prefetch_diagnostics")
        if history is not None:
            diag[str(l2["dp_rank"])] = history
    report["prefetch_diagnostics"] = diag
    if a.require_prefetch_diag:
        require(set(diag) == {str(r) for r in RANKS}, "missing DP diagnostics")
        for row in report["requests"]:
            if row["phase"] == "measure" and row["status"] == "passed":
                rid = row.get("request_id")
                require(rid and any(event["request_id"] == rid for event in diag[str(row["dp_rank"])]),
                        f"missing prefetch diagnostic for {rid}")


def run(a, report, waves):
    cfg = admit(a, report)
    barrier(a, cfg, report, "preflight")
    master_snapshot(a, report, "preflight", drained=True)
    try:
        _run_waves(a, report, waves, cfg)
    finally:
        failed = sys.exc_info()[0] is not None
        errors = []
        if (a.profile_dir and isinstance(report.get("profile"), dict)
                and report["profile"].get("started")):
            try:
                post_text(a, "/stop_profile", {}, timeout=180)
                report["profile"]["stopped"] = True
            except Exception as exc:
                errors.append(f"stop_profile: {exc}")
        if any(cfg["prefetch_diag_enabled"]):
            try:
                collect_diagnostics(a, report)
                if a.verify_prefetch:
                    verify_prefetch_evidence(report)
                    report["prefetch_verified"] = True
            except Exception as exc:
                errors.append(f"diagnostics: {exc}")
        if errors:
            report["collection_errors"] = errors
            if not failed:
                raise ValueError("; ".join(errors))


def run_rolling_wave(a, spec, wave, rows, workers):
    """Run cold requests with per-DP offsets and bounded rolling concurrency."""
    jobs_by_rank = {
        r: list(zip(wave, rows))[i * a.requests_per_dp:(i + 1) * a.requests_per_dp]
        for i, r in enumerate(RANKS)
    }

    def schedule(rank):
        pending = []
        first = time.perf_counter() + a.dp_offsets_ms[rank] / 1000
        for index, (job, row) in enumerate(jobs_by_rank[rank]):
            target = first + index * a.request_stagger_ms / 1000
            row.update(scheduled_start_monotonic_s=target,
                       rolling_index=index,
                       dp_offset_ms=a.dp_offsets_ms[rank],
                       request_stagger_ms=a.request_stagger_ms)
            if len(pending) >= a.max_inflight:
                pending.pop(0).result()
            remaining = target - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            # A one-party barrier is only an immediate-release adapter for send_one.
            pending.append(workers.submit(send_one, a, spec, job, row,
                                          threading.Barrier(1)))
        for future in pending:
            future.result()

    with ThreadPoolExecutor(max_workers=len(RANKS)) as orchestrators:
        list(orchestrators.map(schedule, RANKS))


def poisson_arrivals(a, rank, count, first):
    """Yield deterministic per-DP exponential arrivals; four streams sum to the cluster rate."""
    rng = random.Random(a.seed * 2**32 + a.round * len(RANKS) + rank)
    target = first
    for _ in range(count):
        interval = rng.expovariate(a.poisson_rate / len(RANKS))
        target += interval
        yield target, interval


def run_poisson_wave(a, spec, wave, rows, workers):
    """Run a finite Poisson pilot with bounded per-DP in-flight requests."""
    jobs_by_rank = {
        r: list(zip(wave, rows))[i * a.requests_per_dp:(i + 1) * a.requests_per_dp]
        for i, r in enumerate(RANKS)
    }

    def schedule(rank):
        pending = []
        first = time.perf_counter() + a.dp_offsets_ms[rank] / 1000
        arrivals = poisson_arrivals(a, rank, len(jobs_by_rank[rank]), first)
        for index, ((job, row), (target, interval)) in enumerate(zip(jobs_by_rank[rank], arrivals)):
            row.update(scheduled_start_monotonic_s=target,
                       poisson_index=index,
                       poisson_interval_s=interval,
                       dp_offset_ms=a.dp_offsets_ms[rank],
                       cluster_request_rate=a.poisson_rate)
            if len(pending) >= a.max_inflight:
                pending.pop(0).result()
            remaining = target - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            pending.append(workers.submit(send_one, a, spec, job, row,
                                          threading.Barrier(1)))
        for future in pending:
            future.result()

    with ThreadPoolExecutor(max_workers=len(RANKS)) as orchestrators:
        list(orchestrators.map(schedule, RANKS))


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


def _run_waves(a, report, waves, cfg):
    spec = report["workload"]
    cursor = 0
    with ThreadPoolExecutor(max_workers=4 * a.requests_per_dp) as workers:
        for wi, wave in enumerate(waves):
            count = len(wave)
            rows = report["requests"][cursor:cursor + count]
            cursor += count
            if wi == len(waves) - 1 and a.profile_dir:
                start_profile(a, report)
            if wi == len(waves) - 1 and a.poisson_rate is not None:
                run_poisson_wave(a, spec, wave, rows, workers)
            elif wi == len(waves) - 1 and a.rolling:
                run_rolling_wave(a, spec, wave, rows, workers)
            else:
                gate = threading.Barrier(count)
                futures = [workers.submit(send_one, a, spec, job, row, gate) for job, row in zip(wave, rows)]
                for f in futures:
                    f.result()
            if wi == len(waves) - 1:
                report["wave"] = wave_summary(rows)
            drained = wi in (0, len(waves) - 2)
            if drained:
                barrier(a, cfg, report, wave[0][0])
            master_snapshot(a, report, wave[0][0], drained=drained)
            if wi == 0:
                validate_fill_put(report)
            require(all(row["status"] == "passed" for row in rows),
                    "; ".join(f"{row['phase']}:DP{row['routed_dp_rank']} {row['error']}" for row in rows if row["error"]))
            if wi == len(waves) - 2 and spec.get("host_prefix_len"):
                demote_warm_prefixes(a, report, cfg)
            if wi == 0 and a.cache_reset_mode == "flush":
                flush_local(a, report, cfg)
    assert cursor == len(report["requests"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只输出可重放计划，无网络；缺省行为")
    mode.add_argument("--run", action="store_true", help="在已独占的试验服务上执行")
    parser.add_argument("--arm", choices=("default", "static", "uniq", "hnd", "rdma", "both"), help="预期服务配置；不会修改服务设置")
    parser.add_argument("--ep-traffic-class", type=int, help="static：EP 的 NCCL/NVSHMEM TC，例如 128")
    parser.add_argument("--l3-traffic-class", type=int, help="static：L3 Mooncake TC，例如 160")
    parser.add_argument("--cache-source", choices=("host", "storage"), default="host", help="正式前缀必须来自 L2 Host 或 Mooncake L3 storage")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--round", type=int, default=0, help="跨轮隔离编号；同一配对须一致")
    parser.add_argument("--requests-per-dp", type=int, default=1, help="每个 DP 的独立并发会话数；用于跨请求重叠对照")
    parser.add_argument("--rolling", action="store_true", help="正式波次改为滚动错峰，限制在途请求；fill/eviction 仍按原波次")
    parser.add_argument("--poisson-rate", type=float, help="正式波次使用 Poisson 到达，数值为全集群 req/s；与 --rolling 互斥")
    parser.add_argument("--request-stagger-ms", type=int, default=500, help="rolling：同一 DP 相邻请求的计划到达间隔")
    parser.add_argument("--dp-offsets-ms", default="0,167,333,500", help="rolling/Poisson：DP0～3 初始偏移，逗号分隔的四个非负整数")
    parser.add_argument("--max-inflight", type=int, default=2, help="rolling/Poisson：每个 DP 最多同时在途请求数")
    parser.add_argument("--input-len", type=int, help="固定总输入长度，必须为大于 64 的 64 倍数，可扫任意 seq")
    parser.add_argument("--max-new-tokens", type=int, default=1, help="每请求输出 token 数；>1 时才计算 TPOT，正式 goodput 不应使用 1")
    parser.add_argument("--prefix-len", type=int, help="覆盖默认 95% 的历史前缀长度；必须为 64 的倍数，用于 98% 等对照")
    parser.add_argument("--hit-ratio", type=float, help="按目标命中率向上对齐 prefix 到 64 的倍数；与 --prefix-len 互斥，例如 0.98")
    parser.add_argument("--cache-reset-mode", choices=("eviction", "flush"), default="eviction",
                        help="flush: storage only, reset dedicated server after drained fill")
    parser.add_argument("--host-prefix-len", type=int, default=0,
                        help="storage + flush: stage this many prefix tokens in L2, rest in L3")
    parser.add_argument("--verify-prefetch", action="store_true",
                        help="draft only: verify full L3 READ and total hit, preserve reported tiers")
    parser.add_argument("--require-prefetch-diag", action="store_true",
                        help="require SGLANG_HICACHE_PREFETCH_DIAG=1 on all DPs")
    parser.add_argument("--expected-l3-bytes", type=int, help="verify capacity in every Master snapshot")
    parser.add_argument("--run-tag", default=os.environ.get("TAG"), help="unique artifact tag")
    parser.add_argument("--evict-count", type=int, default=4, help="每个 DP 的驱逐请求数")
    parser.add_argument("--evict-len", type=int, default=16384, help="每次驱逐的页对齐 token 数")
    parser.add_argument("--token-base", type=int, default=16, help="64 个连续合成 ID；实跑验证服务端普通词表")
    parser.add_argument("--model", default=BASE_MODEL, help="必须吻合服务实际 model_path")
    parser.add_argument("--model-arch", default="GlmMoeDsaForCausalLM",
                        help="实际 /model_info architectures 中的类名；DeepSeek 需先查询后覆盖")
    parser.add_argument("--base-url")
    parser.add_argument("--output", help="独占创建 JSON；不覆盖已有结果")
    parser.add_argument("--paired-default", help="uniq 必须指定已通过的同负载 default JSON")
    parser.add_argument("--timeout", type=int, default=600, help="单请求 socket 超时 / 流事件时限（秒）")
    parser.add_argument("--barrier-timeout", type=int, default=60, help="每个排空屏障时限（秒）")
    parser.add_argument("--profile-dir", help="T3：仅对正式波次采集 CPU/GPU profile 到该目录（两机各看自己的目录）；默认关闭，避免污染 TTFT")
    parser.add_argument("--nsys", action="store_true", help="与 --profile-dir 联用：仅触发 cudaProfilerStart/Stop，配合 NSYS=1 启动，避免 Kineto 大文件")
    a = parser.parse_args(argv)
    if a.verify_prefetch:
        if a.cache_reset_mode != "flush" or a.cache_source != "storage":
            parser.error("--verify-prefetch requires storage + flush")
        a.require_prefetch_diag = True
    if a.expected_l3_bytes is not None and (
            a.expected_l3_bytes <= 0 or a.cache_source != "storage"):
        parser.error("--expected-l3-bytes requires positive capacity and --cache-source storage")
    if a.cache_reset_mode == "flush" and a.cache_source != "storage":
        parser.error("flush requires --cache-source storage")
    if a.run:
        if any(x is None for x in (a.arm, a.seed, a.input_len, a.base_url, a.output)):
            parser.error("--run requires explicit --arm --seed --input-len --base-url --output")
        url = urlsplit(a.base_url)
        if url.scheme not in ("http", "https") or not url.hostname or url.username is not None or url.query or url.fragment:
            parser.error("--base-url must be an HTTP(S) serving URL without credentials/query/fragment")
        if bool(a.paired_default) != (a.arm != "default"):
            parser.error("provide --paired-default for every non-default measurement arm")
        if a.arm in ("rdma", "both") and a.cache_source != "storage":
            parser.error("rdma/both arms currently require --cache-source storage")
        if a.arm == "static":
            if a.cache_source != "storage":
                parser.error("static currently requires --cache-source storage")
            for name, value in (("ep", a.ep_traffic_class), ("l3", a.l3_traffic_class)):
                if type(value) is not int or not 0 <= value <= 255:
                    parser.error(f"static requires --{name}-traffic-class in [0,255]")
    a.seed = 1 if a.seed is None else a.seed
    a.input_len = a.input_len or 20480
    try:
        a.dp_offsets_ms = [int(item.strip()) for item in a.dp_offsets_ms.split(",")]
    except ValueError:
        parser.error("--dp-offsets-ms must contain four non-negative integers")
    if len(a.dp_offsets_ms) != len(RANKS) or any(x < 0 for x in a.dp_offsets_ms):
        parser.error("--dp-offsets-ms must contain four non-negative integers")
    if a.poisson_rate is not None:
        if a.rolling:
            parser.error("--poisson-rate and --rolling are mutually exclusive")
        if a.poisson_rate <= 0 or not math.isfinite(a.poisson_rate):
            parser.error("--poisson-rate must be a positive finite cluster req/s")
        if not 1 <= a.max_inflight <= a.requests_per_dp:
            parser.error("Poisson requires 1<=max-inflight<=requests-per-dp")
    if a.rolling and (a.requests_per_dp < 2 or a.request_stagger_ms <= 0
                      or not 1 <= a.max_inflight <= a.requests_per_dp):
        parser.error("rolling requires requests-per-dp>=2, request-stagger-ms>0 and 1<=max-inflight<=requests-per-dp")
    if a.hit_ratio is not None:
        if a.prefix_len is not None:
            parser.error("--hit-ratio and --prefix-len are mutually exclusive")
        if not 0 < a.hit_ratio < 1:
            parser.error("--hit-ratio must be in (0, 1)")
        derived_prefix = math.ceil(a.input_len * a.hit_ratio / PAGE) * PAGE
        if not 0 < derived_prefix < a.input_len:
            parser.error("--hit-ratio leaves no new tokens; lower it or increase --input-len")
    if a.input_len <= PAGE or a.input_len % PAGE:
        parser.error("--input-len must be a multiple of 64 greater than 64")
    if not 1 <= a.max_new_tokens <= 65536:
        parser.error("--max-new-tokens must be in [1,65536]")
    if a.cache_reset_mode == "eviction" and not (
            0 < a.evict_count <= 64 and 64 <= a.evict_len <= 131072 and a.evict_len % PAGE == 0):
        parser.error("invalid eviction dimensions")
    if not (0 <= a.seed < 2**64 and 0 <= a.round < 2**32 and 0 <= a.token_base <= 2**30 and
            a.timeout > 0 and a.barrier_timeout > 0 and 1 <= a.requests_per_dp <= 8):
        parser.error("invalid seed/round, requests-per-dp, eviction dimensions, token base, or timeout")
    if (a.prefix_len is not None and
            (a.prefix_len % PAGE or a.prefix_len <= 0 or a.prefix_len >= a.input_len)):
        parser.error("--prefix-len must be a positive multiple of 64 smaller than --input-len")
    if a.host_prefix_len:
        p = (derived_prefix if a.hit_ratio is not None else
             a.prefix_len if a.prefix_len is not None else a.input_len * 19 // 20)
        if (a.cache_source != "storage" or a.cache_reset_mode != "flush" or a.verify_prefetch
                or not 0 < a.host_prefix_len < p or a.host_prefix_len % PAGE or p % PAGE):
            parser.error("--host-prefix-len needs strict storage + flush and two positive page-aligned tiers")
    try:
        out = open(a.output, "x", encoding="utf-8") if a.output else nullcontext(sys.stdout)
    except OSError as exc:
        parser.exit(2, f"cannot exclusively create output: {exc}\n")
    with out as f:
        waves, spec = workload(a)
        report = {"schema": SCHEMA, "arm": a.arm, "run_tag": a.run_tag, "status": "dry_run", "workload": spec,
                  "workload_sha256": digest(spec), "traffic": "synthetic input IDs, not natural language",
                  "profile": "disabled; latency-only pilot", "failure_reason": None}
        report["collection"] = {
            "cache_validation": "prefetch" if a.verify_prefetch else "strict",
            "topology": os.environ.get("TOPOLOGY"),
            "expected_l3_bytes": a.expected_l3_bytes,
            "read_diag": os.environ.get("READ_DIAG"),
            "nsys": a.nsys,
        }
        if a.run:
            report.update(status="failed", requests=[dict(q, status="not_sent") for q in spec["requests"]], barriers=[])
            try:
                run(a, report, waves)
                if a.verify_prefetch:
                    require(report.get("prefetch_verified"), "unverified prefetch")
                report["status"] = "passed"
            except (Exception, KeyboardInterrupt) as exc:
                report["failure_reason"] = f"{type(exc).__name__}: {exc}"
        json.dump(report, f, indent=2, ensure_ascii=True, allow_nan=False)
        f.write("\n")
    if a.output:
        print(f"{report['status']}: {a.output}; workload_sha256={report['workload_sha256']}", file=sys.stderr)
    if report["failure_reason"]:
        print(report["failure_reason"], file=sys.stderr)
    return int(report["status"] == "failed")


if __name__ == "__main__":
    sys.exit(main())
