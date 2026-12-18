"""Independent PD pilot for a dedicated batch. Offline unless --check or --run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import secrets
import sys
import threading
import time

import pd_config as c
import pd_preflight as checks
import pd_mixed as mixed
from pd_workload import (RANKS, SAMPLING, compute_tpot, digest, events, full_local_or_storage,
                         poisson_arrivals, require, validate_fill_put, validate_flush,
                         verify_prefetch_evidence, wave_summary, workload)


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--check", action="store_true", help="Read-only service admission")
    modes.add_argument("--run", action="store_true", help="Fill, flush P and measure once")
    parser.add_argument("--input-len", type=int, default=65536 if c.MAIN else 131072)
    parser.add_argument("--paired-default", help="native Default JSON, for PD_MAIN full --run only")
    parser.add_argument("--paired-bounded", help="limit-only JSON for the legacy Poisson full run")
    parser.add_argument("--poisson-rate", type=float, choices=(0.5, 1, 1.5, 2), default=2.0)
    parser.add_argument("--requests-per-dp", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--max-inflight", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, choices=(8, 376), default=8)
    parser.add_argument("--verify-prefetch", action="store_true",
                        help="Separate diagnostic mode for ambiguous Host/Storage accounting")
    parser.add_argument("--barrier-timeout", type=int, default=180)
    parser.add_argument("--token-base", type=int, default=16)
    parser.set_defaults(seed=1, round=0, hit_ratio=0.98, cache_source="storage",
                        dp_offsets_ms=[0, 167, 333, 500])
    if c.MAIN:
        parser.set_defaults(max_new_tokens=376, max_inflight=2, requests_per_dp=4,
                            poisson_rate=None)
    a = parser.parse_args(argv)
    if c.MAIN:
        if c.PROBE and a.run:
            parser.error("use pd_step_test.py --run for step probes")
        try:
            mixed.configure(a)
        except ValueError as exc:
            parser.error(str(exc))
    elif a.paired_default or bool(a.paired_bounded) != (a.run and c.FULL):
        parser.error("--paired-bounded is required only for full --run")
    if a.input_len not in [n*1024 for n in (64, 80, 96, 112, 128, 160)]:
        parser.error("input length is not on the PD grid")
    if not 1 <= a.max_inflight <= a.requests_per_dp or a.barrier_timeout <= 0:
        parser.error("invalid per-DP concurrency or timeout")
    a.batch = c.batch_id() if a.run or a.check else "preview"
    return a


def cache(meta):
    details = meta.get("cached_tokens_details") or {}
    total = meta["cached_tokens"]
    if total:
        require("device" in details and "host" in details, "missing cache breakdown")
    return dict(total=total, **{k: details.get(k, 0) for k in ("device", "host", "storage")})


def send(a, job, row, gate=None, trigger=None):
    phase, rank, ids = job
    measure = phase == "measure"
    wanted = row.get("output_target", a.max_new_tokens if measure else 1)
    body = dict(rid=row["request_id"], pd_batch=a.batch, input_ids=ids, routed_dp_rank=rank,
                sampling_params=dict(SAMPLING, max_new_tokens=wanted), stream=True)
    first = last = receipt = None
    meta = {}
    count = 0
    if c.MAIN and measure:
        row["token_events"] = []
    row.update(status="failed", ttft_ms=None, tpot_ms=None)
    try:
        if gate:
            gate.wait(timeout=30)
        start = row["start_monotonic_s"] = time.perf_counter()
        with c.request(c.ROUTER+"/generate", body, 660) as response:
            require(response.headers.get_content_type() == "text/event-stream", "expected SSE")
            for ts, data in events(response, start+660):
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                require("error" not in event, str(event.get("error")))
                if "pd_receipt" in event:
                    require(receipt is None, "duplicate PD receipt")
                    receipt = event["pd_receipt"]
                    continue
                meta.update(event["meta_info"])
                advance = meta.get("completion_tokens", 0)
                if c.MAIN and measure:
                    require(type(advance) is int and count <= advance <= wanted,
                            "invalid cumulative completion_tokens")
                    if advance == count:
                        continue
                    count = advance
                    row["token_events"].append([advance, ts, event["meta_info"].get("pd_emit_s")])
                    if trigger:
                        trigger.advance(row, count, ts)
                if advance or event.get("output_ids"):
                    first = first or ts
                    last = ts
            else:
                raise ValueError("unterminated SSE")
        require(first and last and receipt, "missing token or Prefill receipt")
        p = receipt["prefill"]
        if c.MAIN and measure:
            row.update(prefill_timing=p.get("pd_timing"), decode_timing=meta.get("pd_timing"),
                       client_first_s=first, arrival_late_ms=(start-row["scheduled_start_monotonic_s"])*1000,
                       e2e_ms=(last-start)*1000, receipt_done_s=time.perf_counter())
        row.update(bootstrap_room=receipt["room"], dp_rank=p["dp_rank"],
                   decode_dp_rank=meta["dp_rank"], cache=cache(p), decode_cache=cache(meta),
                   prompt_tokens=meta["prompt_tokens"], completion_tokens=meta["completion_tokens"],
                   finish_reason=meta.get("finish_reason"), end_monotonic_s=last,
                   ttft_ms=(first-start)*1000, tpot_ms=compute_tpot(first, last, wanted))
        require(p["id"] == meta["id"] == row["request_id"]
                and p["dp_rank"] == rank == meta["dp_rank"] == receipt["room"] % 4,
                "P/D route mismatch")
        require(p["prompt_tokens"] == len(ids) == row["prompt_tokens"]
                and row["completion_tokens"] == wanted
                and (row["finish_reason"] or {}).get("type") in ("length", "stop"),
                "invalid output length or finish reason")
        prefix = row["expected_prefix"]
        row["cache_pass"] = row["cache"] == dict(device=0, host=0, storage=prefix, total=prefix)
        require(row["decode_cache"] == row["cache"], "P/D cache metadata mismatch")
        require(row["cache_pass"] or (measure and a.verify_prefetch
                and full_local_or_storage(row["cache"], prefix)), "cache source or length mismatch")
        row["status"] = "passed"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        row.setdefault("end_monotonic_s", time.perf_counter())


def wave(a, jobs, rows, measure):
    n = a.requests_per_dp
    with ThreadPoolExecutor(len(rows)) as pool:
        if not measure:
            gate = threading.Barrier(len(rows))
            futures = [pool.submit(send, a, job, row, gate) for job, row in zip(jobs, rows)]
            for future in futures:
                future.result()
        else:
            start = time.perf_counter()

            def schedule(rank):
                pending = []
                arrivals = poisson_arrivals(a, rank, n, start+a.dp_offsets_ms[rank]/1000)
                for i, (target, interval) in enumerate(arrivals):
                    idx = rank*n+i
                    require(jobs[idx][1] == rank, "invalid DP ordering")
                    rows[idx].update(scheduled_start_monotonic_s=target, poisson_interval_s=interval)
                    if len(pending) >= a.max_inflight:
                        pending.pop(0).result()
                    time.sleep(max(0, target-time.perf_counter()))
                    pending.append(pool.submit(send, a, jobs[idx], rows[idx]))
                for future in pending:
                    future.result()

            with ThreadPoolExecutor(4) as schedulers:
                list(schedulers.map(schedule, RANKS))


def diagnostics(a, report):
    raw = c.get(c.API["prefill"]+"/server_info")
    checks.inspect_role(raw, "prefill", a.batch, a)
    if c.P_TRACE:
        report["prefill_batches"] = {
            str(st["hicache_l2"]["dp_rank"]): st["pd_prefill_batches"]
            for st in raw["internal_states"]
        }
    report["prefetch_diagnostics"] = {
        str(st["hicache_l2"]["dp_rank"]): st["hicache_l2"]["prefetch_diagnostics"]
        for st in raw["internal_states"]
    }


def pilot(a, report, waves):
    checks.admit(a, report)
    if a.check:
        report["status"] = "ready"
        return
    w = report["workload"]
    rows = report["requests"] = [dict(q, request_id=a.batch+"-"+secrets.token_hex(12),
                                     status="not_sent", expected_prefix=w["P"] if
                                     q["phase"] == "measure" else 0) for q in w["requests"]]
    fill, measure = rows[:len(waves[0])], rows[len(waves[0]):]
    report["stage"] = "fill"
    if c.MAIN:
        # Each cold fill round reserves at most one long context per DP.
        for slot in range(4):
            wave(a, waves[0][slot::4], fill[slot::4], False)
            require(all(r["status"]=="passed" for r in fill[slot::4]), "fill round failed")
    else:
        wave(a, waves[0], fill, False)
    require(all(r["status"] == "passed" for r in fill), "fill failed, see requests")
    before = checks.drain(a, report, "fill")
    filled = checks.master("fill", report=report)
    validate_fill_put(report)
    delta = report["storage_master"]["fill_put_delta"]["master_allocated_bytes"]
    checks.enough(delta > 0, "fill did not increase L3 usage")
    report["capacity"] = dict(fill_bytes=delta,
        free_after_fill=2*c.STORE_BYTES-filled["metrics"]["master_allocated_bytes"],
        bytes_per_prefix=delta/len(fill))
    report["stage"] = "flush"
    report["flush"] = {"passed": False}
    # One P-only reset. Re-check batch ownership immediately before the mutation.
    checks.backend_identity(a.batch)
    with c.request(c.API["prefill"]+"/flush_cache", {}, a.barrier_timeout) as response:
        require(response.read().startswith(b"Cache flushed."), "missing Flush ACK")
    after = checks.drain(a, report, "flush")
    flushed = checks.master("flush", report=report)
    validate_flush(before, after, filled, flushed)
    report["flush"]["passed"] = True
    report["stage"] = "measure"
    if c.MAIN:
        with mixed.profile(report):
            mixed.burst(a, waves[1], measure, report, send)
    else:
        wave(a, waves[1], measure, True)
    report["wave"] = wave_summary(measure)
    checks.drain(a, report, "measure")
    checks.master("measure", report=report)
    diagnostics(a, report)
    if all("cache" in r for r in measure):
        report["reported_l3_ratio"] = sum(r["cache"]["storage"] for r in measure) / (
            w["input_len"] * len(measure))
        report["strict_hits"] = sum(bool(r.get("cache_pass")) for r in measure)
    require(all(r["status"] == "passed" for r in measure), "invalid measurement, see requests")
    require(len({r["bootstrap_room"] for r in rows}) == len(rows), "duplicate bootstrap room")
    verify_prefetch_evidence(report)
    report["prefetch_verified"] = True
    report["verified_prefetch_ratio"] = w["P"] / w["input_len"]
    if c.BOUNDED:
        verify_signals(report)
    report["status"] = "diagnostic_only" if a.verify_prefetch else "passed"
    report["stage"] = "complete"
    if c.MAIN:
        mixed.validated_rows(report)


def verify_signals(report):
    before, after = [b["signals"] for b in report["barriers"][-2:]]
    p, d = after["prefill"], after["decode"]
    require(all(x["posted"] and x["sessions"] for x in p)
            and all(x["registered"] for x in d), "missing P/D registration or WRITE")
    def delta(role, key):
        return sum(x[key] for x in after[role]) - sum(x[key] for x in before[role])
    evidence = report["signal_evidence"] = dict(
        posted=delta("prefill", "posted"), local_blocks=delta("prefill", "local_blocks"),
        remote_blocks=delta("prefill", "remote_blocks"))
    require(evidence["posted"] > 0, "missing measured PD WRITE")
    if c.PREFIX != "off":
        for key in ("prefix_requests", "prefix_tokens", "prefix_late", "promotions",
                    "pd_quanta", "urgent_checks", "inherited_checks", "stall_rescues",
                    "pause_local_fallbacks"):
            evidence[key] = delta("prefill", key)
        def read_count(barrier):
            return sum(groups[0]["urgent_admissions"] for groups in barrier["read_groups"])

        evidence["l3_urgent_admissions"] = (
            read_count(report["barriers"][-1]) - read_count(report["barriers"][-2])
        )
        if c.PREFIX == "selective":
            require(evidence["pd_quanta"] > 0, "no request-level PD admission")
    if c.FULL:
        evidence.update(sent=delta("decode", "sent"), skipped=delta("decode", "skipped"),
                        observed=delta("prefill", "observations"))
        require(all(x["signaled"] == x["sessions"] for x in p)
                and all(x["targets"] == x["registered"] and x["attention_sites"] > 0
                        and not (x["marker"] & 1) for x in d),
                "incomplete RDMA control coverage or unclosed window")
        require(evidence["sent"] > 0 and not evidence["skipped"], "missing or skipped EP signals")
        evidence["remote_effect_observed"] = evidence["remote_blocks"] > 0


def main(argv=None):
    a = options(argv)
    waves, spec = workload(a)
    if c.MAIN:
        mixed.annotate(spec)
    report = dict(schema=mixed.SCHEMA if c.MAIN else "pd-core/v2", arm=c.ARM, decode_mode="hbm", batch=a.batch,
                  settings=c.SETTINGS, workload=spec, workload_sha256=digest(spec),
                  validation="prefetch" if a.verify_prefetch else "strict",
                  barriers=[], storage_master={"snapshots": []}, status="dry_run", stage="admission")
    if not (a.run or a.check):
        print(json.dumps(report, indent=2))
        return 0
    out = c.ROOT / a.batch / "238"
    out.mkdir(parents=True, exist_ok=True)
    path = out / (c.ARM+".json" if a.run else "admission.json")
    with path.open("x", encoding="utf-8") as handle:
        try:
            pilot(a, report, waves)
        except (Exception, KeyboardInterrupt) as exc:
            report["status"] = ("capacity_blocked" if isinstance(exc, checks.CapacityError)
                                else "config_blocked" if report["stage"] == "admission" else "failed")
            report["failure_reason"] = f"{type(exc).__name__}: {exc}"
            if report["stage"] != "admission":
                for collect in (lambda: diagnostics(a, report),
                                lambda: checks.master("failure", drained=False, report=report)):
                    try:
                        collect()
                    except Exception as error:
                        report.setdefault("collection_errors", []).append(str(error))
        finally:
            json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
    print(path, report["status"], report.get("failure_reason", ""))
    return int(report["status"] not in ("ready", "passed", "diagnostic_only"))


if __name__ == "__main__":
    sys.exit(main())
