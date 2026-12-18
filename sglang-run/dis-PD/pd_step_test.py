"""Diagnostic-only, 4 long + 4 arriving requests. Run on the isolated 238 router."""
import argparse
import json
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pd_config as c
import pd_mixed
import pd_preflight as checks
import pd_qos_pilot as pilot
import pd_workload as w


def layout(a):
    waves, spec = w.workload(a)
    pd_mixed.annotate(spec)
    spec["schema"] = "pd-write-probe/v1"
    spec["requests_per_dp"] = 2
    spec["requests"] = [q for q in spec["requests"] if q["slot"] < 2]
    for q in spec["requests"]:
        if q["cohort"] == "A":
            q["output_target"] = 512
    return [[job for i,job in enumerate(wave) if i % 4 < 2] for wave in waves], spec


def bind(a):
    """Register all four real PD lanes before checking the native WRITE budget."""
    target = c.ROOT / a.batch / "238" / "bind.json"
    checks.backend_identity(a.batch)
    w.require(c.get(c.ROUTER+"/health") == dict(batch=a.batch, api=c.API,
              config=c.CONFIG_ID, scripts=c.SCRIPT_ID), "foreign router")
    w.require(checks.master("before-bind")["metrics"]["master_allocated_bytes"] < c.GIB,
              "expected a fresh pool")
    for role,url in c.API.items():
        w.require(not any(any(v) for v in checks.queues(role).values()), "busy backend")
        for state in c.get(url+"/server_info")["internal_states"]:
            sig = state["pd_signal"]
            w.require(state["pd_write_wqe_limit"] == c.WRITE_LIMIT
                      and state["enable_pd_remote_signal"] == c.FULL
                      and not sig["self_errors"], "wrong PD gate")
            if role == "prefill":
                w.require(sig["sessions"] == sig["posted"] == sig["limit"] == 0,
                          "target already registered")
    rows = [dict(request_id=a.batch+"-bind-"+secrets.token_hex(6), expected_prefix=0)
            for _ in range(4)]
    with target.open("x",encoding="utf8") as f:
        try:
            pilot.wave(a, [("fill",i,[120+i,133,147,162]) for i in range(4)], rows, False)
        finally:
            json.dump(rows,f,indent=2)
    w.require(all(r["status"] == "passed" for r in rows), "PD handshake failed")
    for role,url in c.API.items():
        checks.inspect_role(c.get(url+"/server_info"),role,a.batch,a)
    print("bound",c.ARM,target)


def pair(left, right):
    w.require(left["arm"] == "bounded" and right["arm"] == "full"
              and left["status"] == "diagnostic_only" and left["stage"] == "complete"
              and left["batch"] != right["batch"] and not left.get("signal_check_error")
              and left["pair_fingerprint"] == right["pair_fingerprint"]
              and left["settings"] == right["settings"]
              and left["width_ms"] == right["width_ms"] == 0
              and left["delay_ms"] == right["delay_ms"]
              and left["workload"] == right["workload"], "mismatched step probe pair")
    for role in c.API:
        x,y = left[role]["capacities"],right[role]["capacities"]
        w.require(len(x)==len(y)==4 and all(abs(i-j)<=64 for i,j in zip(x,y)), "KV capacity mismatch")
    w.require(left["wave"]["passed"] == 8 and left["signal_evidence"]["posted"]>0
              and left["signal_evidence"]["local_blocks"]==left["signal_evidence"]["remote_blocks"]==0,
              "invalid limit-only evidence")
    right["paired_bounded_sha256"] = w.digest(left)


def prefix_evidence(rows):
    result = dict(measured=len(rows), dispatched=0, worker_before_finish=0,
                  completed_before_finish=0, fallback=0, tokens=0)
    for row in rows:
        p = row["prefill_timing"]
        tokens = p["pd_prefix_tokens"]
        if not tokens:
            result["fallback"] += 1
            continue
        ready, submitted, first, done, ack = (
            p[name] for name in ("pd_prefix_ready", "pd_first_chunk", "pd_first_send",
                                 "pd_prefix_done", "prefill_kv_transfer_finish_time"))
        finish = p["prefill_finished_time"]
        w.require(0 < ready <= submitted <= first <= done <= ack and 0 < finish <= ack,
                  "invalid early PD timing")
        w.require(tokens == row["expected_prefix"] and tokens % 64 == 0
                  and tokens < row["input_len"], "incorrect prefix page coverage")
        result["dispatched"] += 1
        result["tokens"] += tokens
        result["worker_before_finish"] += int(first < finish)
        result["completed_before_finish"] += int(done < finish)
    return result


def execute(a, waves, d):
    checks.admit(a, d)
    if a.paired_bounded:
        pair(json.loads(a.paired_bounded.read_text(encoding="utf8")),d)
    jobs, measure = waves
    rows = d["requests"] = [dict(q, request_id=a.batch+"-"+secrets.token_hex(12),
        status="not_sent", expected_prefix=0 if q["phase"]=="fill" else d["workload"]["P"])
        for q in d["workload"]["requests"]]
    d["stage"] = "fill"
    for i in range(2):
        part = rows[i:8:2]
        pilot.wave(a, jobs[i::2], part, False)
        w.require(all(r["status"]=="passed" for r in part), "fill error")
        print("fill", i+1, flush=True)
    before = checks.drain(a, d, "fill")
    filled = checks.master("fill", report=d)
    w.validate_fill_put(d)
    d["stage"] = "flush"
    checks.backend_identity(a.batch)
    with c.request(c.API["prefill"]+"/flush_cache", {}, a.barrier_timeout) as response:
        w.require(response.read().startswith(b"Cache flushed."), "no flush ACK")
    after = checks.drain(a, d, "flush")
    w.validate_flush(before, after, filled, checks.master("flush", report=d))
    d["stage"] = "measure"
    rows = rows[8:]
    trig = pd_mixed.Trigger(d)
    mono = time.perf_counter()
    d["clock"] = dict(mono=mono, wall=time.time())
    for row in rows[::2]:
        row["scheduled_start_monotonic_s"] = mono
    gate = threading.Barrier(4)
    def anchor(i):
        try:
            pilot.send(a, measure[i], rows[i], gate, trig)
        finally:
            if rows[i]["status"] != "passed" or not trig.ready.is_set():
                trig.cancel()

    def short(i):
        row = rows[i]
        target = trig.state["trigger_s"] + row["offset_ms"]/1000
        row["scheduled_start_monotonic_s"] = target
        row["request_id"] = f'{a.batch}-freeze-{d["epoch_ms"]}-{a.width_ms}-'+secrets.token_hex(6)
        time.sleep(max(0,target-time.perf_counter()))
        pilot.send(a, measure[i], row)

    print("starting measurement",flush=True)
    with ThreadPoolExecutor(8) as pool:
        tasks = [pool.submit(anchor,i) for i in range(0,8,2)]
        w.require(trig.ready.wait(680) and not trig.failed.is_set(), "A trigger failure")
        d["epoch_ms"] = round(1000*(trig.state["trigger_s"]-mono+d["clock"]["wall"]))+a.delay_ms
        print("B wave, pause at", d["epoch_ms"], "ms for", a.width_ms, "ms", flush=True)
        tasks.extend(pool.submit(short,i) for i in range(1,8,2))
        for task in tasks:
            task.result()
    d["wave"] = w.wave_summary(rows)
    checks.drain(a,d,"measure")
    checks.master("measure", report=d)
    pilot.diagnostics(a,d)
    w.require(all(r["status"]=="passed" for r in rows),"measurement error")
    w.verify_prefetch_evidence(d)
    if c.P_TRACE:
        from pd_prefill_collect import join_batches

        d["global_batches"], d["request_batches"] = join_batches(d, d["prefill_batches"])
        for row in rows:
            diag = next(r for r in d["prefetch_diagnostics"][str(row["dp_rank"])]
                        if r["request_id"] == row["request_id"])
            w.require(diag.get("get_count", 0) > 0 and "get_to_seen_ms" in diag,
                      "missing L3 GET timing")
    if c.PREFIX != "off":
        d["prefix_evidence"] = prefix_evidence(rows)
        w.require(d["prefix_evidence"]["worker_before_finish"] > 0,
                  "no observed PD worker start before Prefill finish")
    try:
        pilot.verify_signals(d)
    except ValueError as error:
        d["signal_check_error"] = str(error)
    d.update(stage="complete",status="diagnostic_only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay-ms", type=int, default=5100)
    parser.add_argument("--width-ms", type=int, default=2000 if c.FULL else 0)
    parser.add_argument("--paired-bounded", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--bind", action="store_true")
    opts = parser.parse_args()
    w.require(c.PROBE and 0 <= opts.width_ms <= 3000 and 0 < opts.delay_ms <= 9000
              and (c.FULL or opts.width_ms==0), "requires step probe; bounded cannot pause")
    w.require(not opts.paired_bounded or (c.FULL and opts.run and opts.width_ms==0),
              "paired step probes require full --run --width-ms 0")
    a = pilot.options(["--check"] if opts.run or opts.bind else [])
    if opts.bind:
        return bind(a)
    a.paired_bounded = opts.paired_bounded
    a.delay_ms, a.width_ms = opts.delay_ms, opts.width_ms
    waves, spec = layout(a)
    d = dict(schema=spec["schema"], arm=c.ARM, workload=spec, workload_sha256=w.digest(spec),
             batch=a.batch, settings=c.SETTINGS, barriers=[], storage_master={"snapshots":[]},
             stage="admission", status="failed", delay_ms=a.delay_ms, width_ms=a.width_ms)
    if not opts.run:
        print(json.dumps(spec))
        return
    path = c.ROOT / a.batch / "238" / "probe.json"
    with path.open("x",encoding="utf8") as f:
        try:
            execute(a,waves,d)
        except Exception as e:
            d["error"]=str(e)
            raise
        finally:
            json.dump(d,f,indent=2,allow_nan=False)
    print(path,d["status"],d.get("signal_check_error"),flush=True)


if __name__ == "__main__":
    main()
