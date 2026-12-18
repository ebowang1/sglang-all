"""Read-only admission and drain checks. Only the pilot may issue a P-only flush."""
import json
import re
import time
import pd_config as c
from pd_workload import (MASTER_FAILURE_KEYS, RANKS, require,
                         parse_master_metrics, digest)


class CapacityError(ValueError):
    pass


def enough(ok, reason):
    if not ok:
        raise CapacityError(reason)


def master(phase, *, drained=True, report=None):
    with c.request(c.METRICS, timeout=15) as response:
        values, segments = parse_master_metrics(response.read().decode())
    snapshot = dict(phase=phase, metrics=values, segments=segments, timestamp=time.time())
    if report is not None:
        report["storage_master"]["snapshots"].append(snapshot)
    expected = {f"{c.IP[n]}:{c.SEG_PORT}" for n in c.STORES}
    require(set(segments) == expected, "wrong PD Store members")
    enough(values["master_total_capacity_bytes"] == 2 * c.STORE_BYTES
           and all(s["segment_total_capacity_bytes"] == c.STORE_BYTES for s in segments.values()),
           "wrong L3 capacity")
    enough(values["master_evicted_key_count"] == 0, f"{phase}: L3 eviction")
    failures = {k: values[k] for k in MASTER_FAILURE_KEYS if values[k]}
    require(not failures, f"Master failures: {failures}")
    if drained:
        for prefix, suffix in (("put", "requests"), ("batch_put", "requests"),
                               ("batch_put", "items")):
            require(values[f"master_{prefix}_start_{suffix}_total"] ==
                    values[f"master_{prefix}_end_{suffix}_total"], "undrained PUT")
    return snapshot


def launch_identity(raw, role, batch):
    labels = raw.get("extra_metric_labels") or {}
    expected = dict(pd_batch=batch, pd_config=c.CONFIG_ID, pd_scripts=c.SCRIPT_ID)
    require(all(labels.get(k) == v for k, v in expected.items()), "foreign PD instance")
    require(all(re.fullmatch("[0-9a-f]{64}", labels.get(k, ""))
                for k in ("qos_build", "pd_model")), "missing source or model fingerprint")
    require(raw.get("disaggregation_mode") == role, "wrong PD role")
    result = {k: labels[k] for k in (*expected, "qos_build", "pd_model")}
    if c.BOUNDED or c.MAIN:
        require(re.fullmatch("[0-9a-f]{64}", labels.get("pd_native", "")),
                "missing native build fingerprint")
        result["pd_native"] = labels["pd_native"]
    return result


def inspect_role(raw, role, batch, a):
    is_p = role == "prefill"
    labels = launch_identity(raw, role, batch)
    expected = dict(model_path=c.MODEL, dp_size=4, tp_size=16, ep_size=16, nnodes=2,
                    page_size=64, enable_dp_attention=True, enable_cache_report=True,
                    moe_a2a_backend="deepep", disaggregation_transfer_backend="mooncake",
                    disaggregation_bootstrap_port=c.BOOT, kv_cache_dtype=c.KV,
                    enable_hierarchical_cache=is_p, enable_hisparse=False,
                    disaggregation_decode_enable_radix_cache=False,
                    disaggregation_decode_enable_offload_kvcache=False,
                    enable_prefill_ep_qos=False, hicache_nic_h2d=False,
                    enable_hicache_l3_rdma_qos=False, enable_pd_rdma_qos=False,
                    enable_pd_rdma_credit=False, mem_fraction_static=c.MEM[role],
                    hicache_storage_backend="mooncake" if is_p else None)
    if c.MAIN:
        expected.update(deepep_mode="auto" if is_p else "low_latency", stream_interval=1,
                        enable_pd_remote_signal=c.FULL, pd_write_wqe_limit=c.WRITE_LIMIT)
    if c.AFFINITY:
        expected.update(disaggregation_ib_device=c.WORKER_IB)
        if is_p:
            expected.update(mooncake_ib_device=c.WORKER_IB)
    if c.BOUNDED:
        expected.update(enable_pd_remote_signal=c.FULL,
                        pd_write_wqe_limit=c.WRITE_LIMIT,
                        deepep_mode="auto" if is_p else "low_latency",
                        enable_pd_rdma_qos=is_p and c.FULL,
                        enable_prefill_ep_qos=is_p and c.FULL,
                        enable_hicache_l3_rdma_qos=is_p and c.FULL)
    if is_p:
        expected.update(hicache_ratio=c.RATIO, hicache_io_backend="kernel",
                        hicache_storage_prefetch_policy="wait_complete",
                        hicache_write_policy="write_through", hicache_mem_layout="page_first")
        storage = raw["hicache_storage_backend_extra_config"]
        if isinstance(storage, str):
            storage = json.loads(storage)
        require(all(storage.get(k) == v for k, v in c.storage_config().items()), "unexpected L3 config")
        if c.MAIN and not c.BOUNDED:
            require(not storage.get("l3_read_wqe_limit") and not storage.get("rdma_qos_targets"),
                    "native Default must not install the experimental READ budget")
        require(raw["cuda_graph_config"]["prefill"]["backend"] == "disabled", "P must be eager")
    for k, v in expected.items():
        require(k in raw and raw[k] == v, f"{role}: wrong {k}")
    enough(raw["max_req_input_len"] > a.input_len, f"{role}: input limit")
    states = raw["internal_states"]
    require(len(states) == 4, f"{role}: expected four DP states")
    capacity, ranks = [], []
    for st in states:
        require(launch_identity(st, role, batch) == labels, "DP identity mismatch")
        if c.MAIN:
            enough(st["effective_max_running_requests_per_dp"] >= 2,
                   f"{role}: two in-flight requests per DP required")
            for key in ("stream_interval", "deepep_mode", "enable_pd_remote_signal",
                        "pd_write_wqe_limit"):
                require(st.get(key) == expected[key], f"{role}: DP differs at {key}")
        if c.BOUNDED:
            require(st.get("enable_pd_remote_signal") == c.FULL
                    and st.get("pd_write_wqe_limit") == c.WRITE_LIMIT,
                    "mismatched PD signal settings")
            require(st["pd_signal"]["self_errors"] == 0, "PD registration failure")
            if c.AFFINITY:
                sig = st["pd_signal"]
                require(sig["device"] == c.GPU_HCAS[str(sig["gpu"])], "incorrect worker HCA")
            if c.PROBE and not c.FULL:
                quiet = ("signaled", "observations", "local_blocks", "remote_blocks") if is_p else (
                    "sent", "skipped", "marker", "targets")
                require(not any(st["pd_signal"].get(k, 0) for k in quiet),
                        f"Default-WQE{c.WRITE_LIMIT} must have no dynamic PD signals or blocks")
            if is_p:
                pd = st["pd_signal"]
                if c.PREFIX != "off":
                    require(pd.get("prefix_mode") == c.PREFIX
                            and pd.get("prefix_pages") == c.PREFIX_PAGES
                            and pd.get("max_block_us") == c.MAX_BLOCK_US
                            and pd.get("cache_policy") == (c.CACHE_POLICY if c.FULL else "off")
                            and "pd_quanta" in pd and "stall_rescues" in pd
                            and "inherited_checks" in pd and "pause_local_fallbacks" in pd,
                            "incorrect PD scheduling policy")
                require(pd["limit"] == c.WRITE_LIMIT and pd["peak"] <= c.WRITE_LIMIT
                        and not pd["timeouts"], "invalid PD WRITE gate")
                group, = st["pd_read_group"]
                require(group["max_outstanding_wqe"] == c.READ_LIMIT
                        and group["peak_reserved"] <= c.READ_LIMIT
                        and not group["watchdog_timeouts"] and not group["watcher_errors"]
                        and not st["pd_watcher_errors"], "invalid L3 READ gate")
            elif c.FULL:
                require(not st["pd_signal"]["errors"] and not st["pd_signal"]["aborts"],
                        "Decode signal error")
        for k in ("model_path", "disaggregation_transfer_backend", "enable_hierarchical_cache",
                  "enable_hisparse", "enable_pd_rdma_qos", "enable_pd_rdma_credit",
                  "enable_prefill_ep_qos", "enable_hicache_l3_rdma_qos", "hicache_nic_h2d"):
            require(st.get(k) == expected[k], f"{role}: DP differs at {k}")
        cap = st["memory_usage"]["token_capacity"]
        enough(cap >= a.input_len + (0 if is_p else a.max_new_tokens), f"{role}: KV capacity")
        if c.MAIN and not is_p:
            # A must leave space for B on the same DP. Include scheduler reservations.
            reserve = raw.get("num_reserved_decode_tokens", 512)
            enough(cap >= 2 * a.input_len + 376 + 8 + 2 * reserve,
                   "Decode DP cannot admit a long request and an arriving short request")
        capacity.append(cap)
        if not is_p:
            continue
        l2, storage = st["hicache_l2"], st["hicache_storage"]
        require(storage["enabled"] is True and isinstance(l2["prefetch_diagnostics"], list),
                "P storage or diagnostics missing")
        enough(l2["host_token_capacity"] >= a.input_len * a.max_inflight,
               "P L2 cannot stage requested concurrency")
        enough(l2["prefetch_capacity_limit"] > (a.max_inflight - 1) * a.input_len,
               "P prefetch admission threshold too small")
        ranks.append(dict(rank=l2["dp_rank"], host_capacity=l2["host_token_capacity"],
                          l1_capacity=cap, storage_idle=storage["idle"],
                          **{k: l2[k] for k in ("flush_epoch", "host_free_tokens", "l1_free_tokens",
                                                "write_drained", "prefetch_tokens_occupied",
                                                "prefetch_capacity_limit")}))
    if is_p:
        ranks.sort(key=lambda r: r["rank"])
        require([r["rank"] for r in ranks] == list(RANKS), "missing P DP")
    return dict(labels=labels, capacities=sorted(capacity), version=raw["version"],
                max_input=raw["max_req_input_len"], config=expected), ranks


def backend_identity(batch):
    for role, url in c.API.items():
        launch_identity(c.get(url+"/server_info"), role, batch)


def queues(role):
    loads = c.get(c.API[role]+"/v1/loads?include=core,disagg")["loads"]
    require(sorted(r["dp_rank"] for r in loads) == list(RANKS), f"{role}: missing DP load")
    result = {}
    for row in loads:
        q = row["disaggregation"]
        require(q["mode"] == role, "wrong queue mode")
        keys = (("prefill_bootstrap", "prefill_inflight") if role == "prefill" else
                ("decode_prealloc", "decode_transfer", "decode_retracted"))
        counts = [row["num_running_reqs"], row["num_waiting_reqs"]]
        counts += [q[k+"_queue_reqs"] for k in keys]
        require(all(type(v) is int and v >= 0 for v in counts), "bad queue counters")
        result[row["dp_rank"]] = counts
    return result


def drain(a, report, phase):
    end = time.monotonic() + a.barrier_timeout
    record = {"after": phase, "passed": False}
    report["barriers"].append(record)
    while True:
        loads = {role: queues(role) for role in c.API}
        raw = {role: c.get(url+"/server_info") for role, url in c.API.items()}
        if c.BOUNDED:
            record["signals"] = {role: [st.get("pd_signal") for st in info["internal_states"]]
                                 for role, info in raw.items()}
            record["read_groups"] = [st.get("pd_read_group") for st in raw["prefill"]["internal_states"]]
        p, ranks = inspect_role(raw["prefill"], "prefill", a.batch, a)
        d, _ = inspect_role(raw["decode"], "decode", a.batch, a)
        require(p == report["prefill"] and d == report["decode"], "service changed during test")
        record.update(queues=loads, ranks=ranks)
        if (not any(any(v) for rows in loads.values() for v in rows.values())
                and (not c.BOUNDED or not any(x["outstanding"] for x in record["signals"]["prefill"]))
                and all(r["write_drained"] and r["storage_idle"] and
                        not r["prefetch_tokens_occupied"] for r in ranks)):
            record["passed"] = True
            return ranks
        if time.monotonic() >= end:
            raise TimeoutError(f"{phase}: P/D queues or P cache not drained")
        time.sleep(0.5)


def admit(a, report):
    info = c.get(c.ROUTER+"/health")
    require(info == dict(batch=a.batch, api=c.API, config=c.CONFIG_ID,
                         scripts=c.SCRIPT_ID), "wrong PD Router")
    for role, url in c.API.items():
        model = c.get(url+"/model_info")
        require(model["model_path"] == c.MODEL and c.ARCH in model["architectures"]
                and model["is_generation"], f"wrong model on {role}")
        cfg, _ = inspect_role(c.get(url+"/server_info"), role, a.batch, a)
        report[role] = cfg
    require(report["prefill"]["labels"] == report["decode"]["labels"], "P/D build mismatch")
    ids = [[n] for n in range(a.token_base, a.token_base+64)]
    p = c.API["prefill"]
    texts = c.get(p+"/detokenize", dict(tokens=ids, skip_special_tokens=True))["text"]
    require(len(set(texts)) == 64 and all(len(t) == 1 and "!" <= t <= "~" for t in texts)
            and c.get(p+"/tokenize", dict(prompt=texts, add_special_tokens=False))["tokens"] == ids,
            "synthetic vocabulary does not round-trip")
    drain(a, report, "preflight")
    baseline = master("preflight", report=report)
    # Store setup can leave warmup objects. Exclude a previously filled pool.
    require(baseline["metrics"]["master_allocated_bytes"] < c.GIB,
            "unexpected pre-existing L3 data; use a clean PD pool")
    pair_settings = dict(c.SETTINGS)
    if c.MAIN:
        # Native-vs-system deliberately includes the cost of both depth limits.
        for k in ("read_limit", "write_limit"):
            pair_settings.pop(k)
    report["pair_fingerprint"] = digest([pair_settings, c.SCRIPT_ID,
        report["prefill"]["labels"]["qos_build"], report["prefill"]["labels"]["pd_model"],
        report["prefill"]["labels"].get("pd_native"),
        report["workload_sha256"], a.verify_prefetch, texts,
        [report[role]["version"] for role in c.API]])
    if c.BOUNDED:
        report["store_agents"] = c.store_agents()
    if c.MAIN and c.FULL and a.run:
        from pd_mixed import validate_pair
        with open(a.paired_default, encoding="utf-8") as f:
            paired = json.load(f)
        validate_pair(paired, report, before_run=True)
        report["paired_default_sha256"] = digest(paired)
        report["paired_default"] = str(a.paired_default)
    elif c.FULL and a.run:
        with open(a.paired_bounded, encoding="utf-8") as file:
            baseline = json.load(file)
        require(baseline["arm"] == "bounded" and baseline["schema"] == report["schema"]
                and baseline["batch"] != a.batch
                and baseline["status"] == ("diagnostic_only" if a.verify_prefetch else "passed")
                and baseline["pair_fingerprint"] == report["pair_fingerprint"]
                and baseline["workload_sha256"] == report["workload_sha256"]
                and baseline["prefetch_verified"], "missing or mismatched bounded baseline")
        for role in c.API:
            require(all(abs(x-y) <= 64 for x, y in zip(
                report[role]["capacities"], baseline[role]["capacities"], strict=True
            )), "P/D KV capacities differ by more than one page")
        report["paired_bounded"] = str(a.paired_bounded)
