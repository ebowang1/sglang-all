"""One-point GLM analysis. Only validated JSONs can populate the comparison."""
import argparse
import bisect
import csv
import json
import math
from pathlib import Path
import statistics

import pd_config as c
from pd_mixed import validate_pair, validated_rows
from pd_workload import require


def quantile(ordered, fraction):
    x = (len(ordered)-1)*fraction
    lo = int(x)
    return ordered[lo] + (x-lo)*(ordered[min(lo+1,len(ordered)-1)]-ordered[lo])


def distribution(values):
    values = sorted(x for x in values if x is not None)
    require(all(math.isfinite(x) and x>=0 for x in values), "invalid metric sample")
    if not values:
        return {"n":0}
    return dict(n=len(values), mean=statistics.fmean(values), sd=statistics.pstdev(values),
                p50=quantile(values,.5), p95=quantile(values,.95), p99=quantile(values,.99),
                maximum=values[-1])


def dump_csv(path, rows):
    if not rows:
        return
    with path.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def elapsed(stamps, start, end):
    a,b=stamps.get(start),stamps.get(end)
    return (b-a)*1000 if a and b and b>=a else None


def stages(row, d):
    p=row.get("prefill_timing") or {}
    dec=row.get("decode_timing") or {}
    diag=next(e for e in d["prefetch_diagnostics"][str(row["dp_rank"])]
              if e["request_id"]==row["request_id"])
    return dict(
        p_bootstrap_ms=elapsed(p,"prefill_bootstrap_queue_entry_time","wait_queue_entry_time"),
        p_queue_ms=elapsed(p,"wait_queue_entry_time","forward_entry_time"),
        l3_prefetch_ms=diag.get("prefetch_elapsed_ms"),
        l3_get_ms=diag.get("get_calls_ms"),
        l3_queue_ms=diag.get("get_queue_ms"),
        l3_get_span_ms=diag.get("get_span_ms"),
        indexer_get_ms=diag.get("indexer_get_ms"),
        l3_get_to_seen_ms=diag.get("get_to_seen_ms"),
        l3_seen_to_confirm_ms=diag.get("seen_to_confirm_ms"),
        l3_get_to_confirm_ms=diag.get("get_to_confirm_ms"),
        prefill_ms=elapsed(p,"forward_entry_time","prefill_finished_time"),
        prefix_tokens=p.get("pd_prefix_tokens", 0),
        prefix_ready_ahead_ms=elapsed(p,"pd_prefix_ready","prefill_finished_time"),
        pd_enqueue_ahead_ms=elapsed(p,"pd_first_chunk","prefill_finished_time"),
        pd_worker_ahead_ms=elapsed(p,"pd_first_send","prefill_finished_time"),
        pd_prefix_done_ahead_ms=elapsed(p,"pd_prefix_done","prefill_finished_time"),
        pd_prefix_late_ms=elapsed(p,"prefill_finished_time","pd_prefix_done"),
        pd_after_prefill_ms=elapsed(p,"prefill_finished_time","prefill_kv_transfer_finish_time"),
        pd_transfer_ms=elapsed(p,"pd_first_chunk","prefill_kv_transfer_finish_time"),
        d_prealloc_ms=elapsed(dec,"decode_prealloc_queue_entry_time","decode_transfer_queue_entry_time"),
        d_kv_wait_ms=elapsed(dec,"decode_transfer_queue_entry_time","wait_queue_entry_time"),
        d_queue_ms=elapsed(dec,"wait_queue_entry_time","forward_entry_time"),
        d_prebuilt_ms=elapsed(dec,"forward_entry_time","decode_prebuilt_finish_time"),
        first_d_step_ms=elapsed(dec,"pd_first_decode_start","pd_first_decode_done"),
    )


def concurrency(rows, start, end):
    marks = []
    for r in rows:
        if r[end] > r[start]:
            marks.extend([(r[start],1), (r[end],-1)])
    current = peak = 0
    for _, delta in sorted(marks):
        current += delta
        peak = max(current, peak)
    return peak


def summarize(d, slo=None, itl_slo=None):
    rows=validated_rows(d)
    arm=d["arm"]
    first=min(x["start_monotonic_s"] for x in rows)
    last=max(x["end_monotonic_s"] for x in rows)
    window=last-first
    require(window>0, "invalid window")
    shots=[r for r in rows if r["cohort"]=="B"]
    burst0=min(x["start_monotonic_s"] for x in shots)
    burst1=max(x["end_monotonic_s"] for x in shots)
    trigger=d["burst"]["trigger_s"]
    summary=dict(arm=arm, batch=d["batch"], window_s=window,
                 b_start_s=burst0-first,b_end_s=burst1-first,trigger_s=trigger-first,
                 input_tok_s=sum(r["prompt_tokens"] for r in rows)/window,
                 decode_tok_s=sum(r["completion_tokens"]-1 for r in rows)/window,
                 output_tok_s=sum(r["completion_tokens"] for r in rows)/window,
                 completed_req_s=len(rows)/window,
                 pending_peak=concurrency(rows,"scheduled_start_monotonic_s","start_monotonic_s"),
                 inflight_peak=concurrency(rows,"start_monotonic_s","receipt_done_s"),
                 b_late_by_slot=sum(r["arrival_late_ms"] >= 250 for r in shots),
                 first_chunk_merged=sum(r["token_events"][0][0]>1 for r in rows),
                 anchor_trigger_counts=[r["trigger_observed_count"] for r in rows[::4]],
                 strict_hits=d["strict_hits"],reported_l3_ratio=d["reported_l3_ratio"],
                 verified_prefetch_ratio=d["verified_prefetch_ratio"],
                 master_evictions=max(s["metrics"]["master_evicted_key_count"]
                                      for s in d["storage_master"]["snapshots"]),
                 signal_evidence=d.get("signal_evidence"),groups={},stages={},phase_itl={})
    summary["cache_ratios"]={k:sum(r["cache"][k] for r in rows)/sum(r["prompt_tokens"] for r in rows)
                             for k in ("device","host","storage")}
    intervals=[]
    timeline=[]
    table=[]
    cdf=[]
    cuts=[burst0,burst1]
    for r in rows:
        label=r["cohort"]
        meta=dict(arm=arm,cohort=label,dp=r["dp_rank"],slot=r["slot"],rid=r["request_id"])
        stamps=r["token_events"]
        require(stamps and stamps[-1][0]==r["output_target"], "missing final token event")
        missed=0
        prev=0
        for n,t,server in stamps:
            require(prev<n and t>=r["start_monotonic_s"], "invalid token order")
            record=dict(meta,token=n,delta_tokens=n-prev,client_ms=(t-first)*1000,
                        service_emit_s=server,phase=None,itl_ms=None,emit_itl_ms=None)
            if n-prev>1:
                missed += n-prev-1
            if prev:
                require(t>=prior,"decreasing token timestamps")
                if n==prev+1:
                    where=bisect.bisect_right(cuts,t)
                    phase=(["before","burst","after"][where] if
                           where==bisect.bisect_right(cuts,prior) else "boundary")
                    record.update(phase=phase,itl_ms=(t-prior)*1000)
                    if server and prior_server and server>=prior_server:
                        record["emit_itl_ms"]=(server-prior_server)*1000
                    intervals.append(record)
            timeline.append(record)
            prev,prior,prior_server=n,t,server
        table.append(dict(meta,room=r["bootstrap_room"],prompt=r["prompt_tokens"],
                          output=r["completion_tokens"],plan_ms=(r["scheduled_start_monotonic_s"]-first)*1000,
                          start_ms=(r["start_monotonic_s"]-first)*1000,
                          first_ms=(r["client_first_s"]-first)*1000,
                          last_ms=(r["end_monotonic_s"]-first)*1000,
                          receipt_ms=(r["receipt_done_s"]-first)*1000,
                          first_count=stamps[0][0], trigger_count=r.get("trigger_observed_count"),
                          late_ms=r["arrival_late_ms"],ttft_ms=r["ttft_ms"],tpot_ms=r["tpot_ms"],
                          offered_ttft_ms=r["arrival_late_ms"]+r["ttft_ms"],
                          e2e_ms=r["e2e_ms"],missing_token_times=missed,
                          **r["cache"],**stages(r,d)))
    for label in ("all","A","B"):
        group=[r for r in table if label=="all" or r["cohort"]==label]
        g=summary["groups"][label]={"n":len(group)}
        start_span=(max(r["start_ms"] for r in group)-min(r["start_ms"] for r in group))/1000
        g["start_span_s"]=start_span
        g["actual_arrival_req_s"]=(len(group)-1)/start_span if start_span>0 else None
        g["goodput_req_s"]=None if not slo else sum(
            r["ttft_ms"]<=slo[0] and r["tpot_ms"]<=slo[1] for r in group)/window
        for key in ("ttft_ms","tpot_ms","offered_ttft_ms","e2e_ms","late_ms","pd_transfer_ms"):
            vals=[r[key] for r in group if r[key] is not None]
            g[key]=distribution(vals)
            cdf.extend(dict(arm=arm,cohort=label,metric=key,ms=v,F=i/len(vals))
                       for i,v in enumerate(sorted(vals),1))
        itls=[r["itl_ms"] for r in intervals if label=="all" or r["cohort"]==label]
        g["itl_ms"]=distribution(itls)
        g["emit_itl_ms"]=distribution(r["emit_itl_ms"] for r in intervals
                                       if label=="all" or r["cohort"]==label)
        g["intervals_expected"]=sum(r["output"]-1 for r in group)
        g["itl_coverage"]=len(itls)/g["intervals_expected"]
        g["itl_over_slo"]=None if itl_slo is None or not itls else sum(
            x>itl_slo for x in itls)/len(itls)
        cdf.extend(dict(arm=arm,cohort=label,metric="itl_ms",ms=v,F=i/len(itls))
                   for i,v in enumerate(sorted(itls),1))
        summary["stages"][label]={key:distribution(r[key] for r in group)
                                  for key in stages(rows[0],d)}
    for phase in ("before","burst","after","boundary"):
        summary["phase_itl"][phase]=distribution(r["itl_ms"] for r in intervals
                                                  if r["cohort"]=="A" and r["phase"]==phase)
    summary["b_start_with_A"]=sum(any(a["dp_rank"]==r["dp_rank"] and
        a["end_monotonic_s"]>r["start_monotonic_s"] for a in rows[::4]) for r in shots)
    return summary,table,timeline,cdf


def fmt(value):
    return "not_measured" if value is None else f"{value:.3f}"


def comparison(left,right):
    result=["| 指标 | 原生 Default | uniQ(full) | 相对变化 |","|---|---:|---:|---:|"]
    def line(name,a,b):
        diff="—" if a in (None,0) or b is None else f"{(b/a-1)*100:+.2f}%"
        result.append(f"| {name} | {fmt(a)} | {fmt(b)} | {diff} |")
    for key in ("window_s","completed_req_s","input_tok_s","decode_tok_s","output_tok_s",
                "pending_peak","inflight_peak","b_start_with_A","b_late_by_slot",
                "first_chunk_merged","reported_l3_ratio","verified_prefetch_ratio",
                "strict_hits","master_evictions"):
        line(key,left[key],right[key])
    for key in ("posted","local_blocks","sent","observed","remote_blocks","skipped"):
        line(key,(left["signal_evidence"] or {}).get(key),(right["signal_evidence"] or {}).get(key))
    for group in ("all","A","B"):
        a,b=left["groups"][group],right["groups"][group]
        for key in ("goodput_req_s","actual_arrival_req_s","intervals_expected","itl_coverage","itl_over_slo"):
            line(f"{group} {key}",a[key],b[key])
        for key in ("ttft_ms","tpot_ms","e2e_ms","late_ms","offered_ttft_ms","pd_transfer_ms",
                    "itl_ms","emit_itl_ms"):
            for stat in (("n","mean","p50","p95","p99","maximum","sd") if key=="itl_ms"
                         else ("n","mean","p50","p95","p99")):
                line(f"{group} {key} {stat}",a[key].get(stat),b[key].get(stat))
        for k,values in left["stages"][group].items():
            other=right["stages"][group][k]
            for stat in ("n","p50"):
                line(f"{group} {k} {stat}",values.get(stat),other.get(stat))
    for k,values in left["phase_itl"].items():
        for stat in ("n","p50","p95","p99"):
            line(f"A {k} ITL ms {stat}",values.get(stat),right["phase_itl"][k].get(stat))
    return "\n".join(result)+"\n"


def collect(base,full,out,slo=None,itl_slo=None):
    validate_pair(base,full)
    require(all(math.isfinite(n) and n>0 for n in [*(slo or []), *([] if itl_slo is None else [itl_slo])]),
            "invalid SLO")
    a,ar,at,ac=summarize(base,slo,itl_slo)
    b,br,bt,bc=summarize(full,slo,itl_slo)
    report=dict(workload_sha256=base["workload_sha256"],pair=base["pair_fingerprint"],
                validation=base["validation"],trace=base["settings"]["trace"],
                slo_ms=slo,itl_slo_ms=itl_slo,default=a,full=b)
    out.mkdir(exist_ok=False,parents=True)
    c.save(out/"summary.json",report)
    dump_csv(out/"requests.csv",ar+br)
    dump_csv(out/"tokens.csv",at+bt)
    dump_csv(out/"cdf.csv",ac+bc)
    snapshots = []
    for barrier in full["barriers"]:
        for role, states in barrier["signals"].items():
            for i, st in enumerate(states):
                raw = dict(arm="full", phase=barrier["after"], role=role, state_index=i, **st)
                if role=="prefill":
                    group, = barrier["read_groups"][i]
                    raw.update({"l3_"+k:v for k,v in group.items()})
                snapshots.append(raw)
    dump_csv(out/"signals.csv", snapshots)
    pairs=[]
    for x,y in zip(ar,br):
        require((x["slot"],x["dp"])==(y["slot"],y["dp"]), "pair order")
        pairs.append(dict(cohort=x["cohort"],dp=x["dp"],slot=x["slot"],default=x["rid"],full=y["rid"],
                          **{"delta_"+k:y[k]-x[k] for k in ("ttft_ms","tpot_ms","e2e_ms","late_ms")}))
    dump_csv(out/"paired.csv",pairs)
    (out/"rows.md").write_text(
        f"缓存验收 {base['validation']}，trace={report['trace']}。小样本描述统计，变化为 full / Default − 1。\n\n"
        + comparison(a,b),encoding="utf8")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("default",type=Path)
    parser.add_argument("full",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--slo-ms",type=float,nargs=2,metavar=("TTFT","TPOT"))
    parser.add_argument("--itl-slo-ms",type=float)
    args=parser.parse_args()
    data=collect(json.loads(args.default.read_text(encoding="utf8")),
                 json.loads(args.full.read_text(encoding="utf8")),args.out,args.slo_ms,args.itl_slo_ms)
    print(args.out/"rows.md",data["validation"])
