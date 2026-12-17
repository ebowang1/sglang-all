"""The one-point GLM experiment. Only enabled by PD_MAIN=1."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import threading
import time

import pd_config as c
from pd_workload import RANKS, digest, require, validate_flush, verify_prefetch_evidence

SCHEMA = "pd-glm64k-burst/v1"
TRIGGER = 8


def configure(a):
    require((a.input_len, a.requests_per_dp, a.max_inflight, a.max_new_tokens,
             a.poisson_rate, a.token_base) == (65536, 4, 2, 376, None, 16),
            "PD_MAIN has fixed geometry and no Poisson arrivals")
    require(not a.paired_bounded, "PD_MAIN requires native Default, not bounded")
    require(bool(a.paired_default) == (c.FULL and a.run),
            "specify --paired-default only for the full measurement")


def annotate(spec):
    require((spec["P"], spec["U"]) == (64256, 1280), "unexpected prefix")
    spec["schema"] = SCHEMA
    spec["sampling_params"].pop("max_new_tokens")
    spec["burst"] = dict(trigger_tokens=TRIGGER, trigger="all_A", step_ms=250,
                         dp_offset_ms=62.5, max_active_A=1, max_active_B=1)
    for i, row in enumerate(spec["requests"]):
        dp, slot = divmod(i % 16, 4)
        require(row["routed_dp_rank"] == dp, "wrong request order")
        fill = row["phase"] == "fill"
        row.update(slot=slot, cohort="fill" if fill else ("A" if not slot else "B"),
                   output_target=1 if fill else (376 if not slot else 8),
                   offset_ms=None if fill or not slot else 250 * (slot - 1) + 62.5 * dp)


def passed(d):
    return d["status"] == ("diagnostic_only" if d["validation"] == "prefetch" else "passed")


def validated_rows(d):
    """Recheck provenance and raw samples even when loading an archived baseline."""
    w = d["workload"]
    require(d["validation"] in ("strict", "prefetch") and d["decode_mode"] == "hbm"
            and d["settings"].get("experiment") == "glm64k-burst/v1"
            and (w["input_len"], w["P"], w["U"], w["G"]) == (65536, 64256, 1280, 64)
            and "poisson" not in w, "wrong experiment")
    if d["settings"]["trace"]:
        require(all(d["profile"][role]["started"] and d["profile"][role]["stopped"]
                    for role in ("prefill","decode")), "incomplete capture")
    if d["arm"] == "full":
        ev = d["signal_evidence"]
        require(ev["posted"] > 0 and ev["sent"] > 0 and ev["skipped"] == 0,
                "missing WRITE or signal evidence")
    require(d["schema"] == w["schema"] == SCHEMA and passed(d)
            and d["stage"] == "complete" and d["prefetch_verified"] and d["flush"]["passed"]
            and digest(w) == d["workload_sha256"], "invalid main report")
    snaps = d["storage_master"]["snapshots"]
    require([s["phase"] for s in snaps] == ["preflight","fill","flush","measure"] and
            all(s["metrics"]["master_evicted_key_count"] == 0 and
                s["metrics"]["master_total_capacity_bytes"] == 2*d["settings"]["store_bytes"]
                for s in snaps), "incomplete or invalid L3 snapshots")
    require([b["after"] for b in d["barriers"]] == ["preflight","fill","flush","measure"]
            and all(b["passed"] for b in d["barriers"]), "undrained batch")
    validate_flush(d["barriers"][1]["ranks"], d["barriers"][2]["ranks"], snaps[1], snaps[2])
    verify_prefetch_evidence(d)
    require(len(w["requests"]) == len(d["requests"]) == 32, "missing requests")
    require(len({r["bootstrap_room"] for r in d["requests"]}) == 32, "duplicate room")
    for r, plan in zip(d["requests"], w["requests"]):
        require(all(r[k] == v for k, v in plan.items()) and r["status"]=="passed"
                and r["completion_tokens"]==r["output_target"] and r["input_len"]==r["prompt_tokens"]
                and r["dp_rank"]==r["decode_dp_rank"]==r["routed_dp_rank"]==r["bootstrap_room"]%4
                and r["cache"]==r["decode_cache"], "invalid request/routing")
        if d["validation"] == "strict" or r["phase"]=="fill":
            p = w["P"] if r["phase"]=="measure" else 0
            require(r["cache_pass"] and r["cache"] == dict(device=0,host=0,storage=p,total=p),
                    "invalid strict cache")
    rows=d["requests"][16:]
    for r in rows:
        times = r["token_events"]
        require(times and times[0][1] == r["client_first_s"]
                and times[-1][0] == r["completion_tokens"]
                and times[-1][1] == r["end_monotonic_s"]
                and r["start_monotonic_s"] <= times[0][1] <= times[-1][1] <= r["receipt_done_s"]
                and all(x[0] < y[0] and x[1] <= y[1] for x, y in zip(times, times[1:])),
                "invalid token timing")
        if r["cohort"] == "A":
            crossing = next(e for e in times if e[0] >= TRIGGER)
            require(crossing[:2] == [r["trigger_observed_count"], r["token8_s"]]
                    and r["scheduled_start_monotonic_s"] == d["burst"]["planned_a_s"],
                    "wrong A trigger")
    trigger=d["burst"]["trigger_s"]
    require(trigger == max(r["token8_s"] for r in rows[::4]), "bad trigger")
    for dp in RANKS:
        anchor,*short=rows[dp*4:dp*4+4]
        require(anchor["cohort"]=="A" and anchor["completion_tokens"]==376
                and anchor["end_monotonic_s"]>trigger, "A completed before burst")
        prev=trigger
        for j,r in enumerate(short):
            target=trigger+(250*j+62.5*dp)/1000
            require(r["cohort"]=="B" and r["completion_tokens"]==8 and
                    r["scheduled_start_monotonic_s"]==target and
                    r["start_monotonic_s"]>=max(prev,target), "B schedule or in-flight violation")
            prev=r["receipt_done_s"]
    return rows


def validate_pair(base, full, before_run=False):
    validated_rows(base)
    def common(d):
        return {k:v for k,v in d["settings"].items() if k not in ("read_limit","write_limit")}
    require(common(base) == common(full), "different experiment settings")
    require(base["arm"]=="default" and full["arm"]=="full" and
            full["schema"]==base["schema"] and full["batch"]!=base["batch"] and
            base["validation"]==full["validation"] and
            base["workload_sha256"]==full["workload_sha256"] and
            base["pair_fingerprint"]==full["pair_fingerprint"], "wrong Default pair")
    for d,limit in [(base,0),(full,16)]:
        require(d["settings"]["read_limit"]==d["settings"]["write_limit"]==limit,
                "incorrect experimental limit")
        for role in ("prefill","decode"):
            cfg=d[role]["config"]
            require(cfg["enable_pd_remote_signal"] == bool(limit)
                    and all(cfg[k] == (bool(limit) and role=="prefill")
                            for k in ("enable_pd_rdma_qos", "enable_hicache_l3_rdma_qos",
                                      "enable_prefill_ep_qos"))
                    and cfg["pd_write_wqe_limit"]==limit and not cfg["enable_pd_rdma_credit"]
                    and cfg["deepep_mode"]==("auto" if role=="prefill" else "low_latency"),
                    "wrong arm settings")
    for role in ("prefill","decode"):
        require(len(base[role]["capacities"])==len(full[role]["capacities"])==4 and
                all(abs(x-y)<=64 for x,y in zip(base[role]["capacities"],full[role]["capacities"])),
                f"{role} capacity mismatch")
    if not before_run:
        require(full["paired_default_sha256"] == digest(base), "different Default report")
        validated_rows(full)


class Trigger:
    def __init__(self, report):
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.failed = threading.Event()
        self.state = report["burst"] = {"token8_by_dp": {}}

    def advance(self, row, count, now):
        if row["cohort"] != "A" or count < TRIGGER or "token8_s" in row:
            return
        with self.lock:
            row["token8_s"] = now
            row["trigger_observed_count"] = count
            times=self.state["token8_by_dp"]
            times[str(row["routed_dp_rank"])]=now
            if len(times)==4:
                self.state["trigger_s"]=max(times.values())
                self.ready.set()

    def cancel(self):
        self.failed.set()
        self.ready.set()


def burst(a, jobs, rows, report, send):
    """One persistent A lane and one serial B lane per DP. No FIFO wait on A."""
    trigger = Trigger(report)
    def start():
        t = time.perf_counter()
        report["burst"]["planned_a_s"] = t
        for r in rows[::4]:
            r["scheduled_start_monotonic_s"] = t

    barrier = threading.Barrier(4,action=start)
    def anchor(dp):
        idx=dp*4
        try:
            send(a, jobs[idx], rows[idx], barrier, trigger)
        finally:
            if rows[idx]["status"]!="passed" or "trigger_s" not in trigger.state:
                trigger.cancel()

    def arrivals(dp):
        if not trigger.ready.wait(timeout=690):
            trigger.cancel()
        for i in range(1,4):
            if trigger.failed.is_set():
                return
            idx=dp*4+i
            r=rows[idx]
            target=trigger.state["trigger_s"]+r["offset_ms"]/1000
            r["scheduled_start_monotonic_s"]=target
            while (remaining := target-time.perf_counter()) > 0:
                if trigger.failed.wait(remaining):
                    return
            send(a, jobs[idx], r)
            if r["status"]!="passed":
                trigger.cancel()
                return

    with ThreadPoolExecutor(8) as pool:
        futures=[pool.submit(fn,dp) for fn in (arrivals,anchor) for dp in RANKS]
        for future in futures:
            future.result()
    require(not trigger.failed.is_set(), "burst aborted: check A trigger, SSE and per-request errors")
    require(all(r["end_monotonic_s"]>trigger.state["trigger_s"] for r in rows[::4]),
            "A ended before all DPs reached token 8")


@contextmanager
def profile(report):
    """Both role heads control their own CUDA profiler. Always stop started roles."""
    with ExitStack() as stack:
        if c.TRACE:
            state=report["profile"]={}
            def stop(role, url):
                with c.request(url+"/stop_profile", {}, 180) as response:
                    response.read()
                state[role]["stopped"]=True
            for role,url in c.API.items():
                state[role]={"started":False,"stopped":False}
                body=dict(activities=["CUDA_PROFILER"],output_dir=str(c.ROOT/report["batch"]),
                          profile_prefix=role)
                with c.request(url+"/start_profile",body,180) as response:
                    response.read()
                state[role]["started"]=True
                stack.callback(stop,role,url)
        start=time.perf_counter()
        report["clock"]={"mono_s":start,"wall_ns":time.time_ns()}
        try:
            yield
        finally:
            report["clock"].update(end_mono_s=time.perf_counter(),end_wall_ns=time.time_ns())
