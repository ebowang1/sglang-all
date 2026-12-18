"""Validate and export measured P batches, per-rank layers and request timings."""
import argparse
import json
from pathlib import Path

from pd_collect import dump_csv, stages
from pd_workload import require


def join_batches(report, by_dp):
    """PP=CP=1. Match by collective ordinal, not unsynchronized host clocks."""
    requests = {row["request_id"]: row for row in report["requests"]
                if row["phase"] == "measure"}
    require(set(by_dp) == {"0", "1", "2", "3"}, "missing DP trace")
    steps, matched = {}, {}
    for dp, rows in by_dp.items():
        for r in rows:
            seq = r["seq"]
            group = steps.setdefault(seq, {})
            require(str(r["dp"]) == dp and dp not in group, "duplicate or misrouted P batch")
            group[dp] = r
            for rid in r["requests"]:
                if rid in requests:
                    require(requests[rid]["dp_rank"] == int(dp), "wrong P request route")
                    matched.setdefault(rid, []).append(seq)
    require(requests and set(matched) == set(requests), "incomplete P request coverage")
    batches = []
    for seq in sorted({s for ids in matched.values() for s in ids}):
        group = steps[seq]
        require(set(group) == set(by_dp), f"missing DP/IDLE rank in global batch {seq}")
        tokens = group["0"]["tokens"]
        require(tokens and len(tokens)==4 and all(r["tokens"] == tokens for r in group.values()),
                f"DP token vector mismatch in batch {seq}")
        for dp, r in group.items():
            require(sum(r["extend"]) == tokens[int(dp)], f"DP token mismatch in batch {seq}")
            require(r["gpu_ms"].get("forward", -1) >= 0, "missing P GPU forward")
        batches.append(dict(batch_id=seq, tokens=tokens,
                            modes=[group[str(dp)]["mode"] for dp in range(4)],
                            requests=[group[str(dp)]["requests"] for dp in range(4)]))
    return batches, matched


def flatten(report, output, rank_dirs):
    by_dp = report["prefill_batches"]
    batches, matched = join_batches(report, by_dp)
    selected = {b["batch_id"]: b for b in batches}
    requests = []
    for r in report["requests"]:
        if r["phase"] == "measure":
            requests.append(dict(rid=r["request_id"], dp=r["dp_rank"],
                                 batches=matched[r["request_id"]], **stages(r, report)))
    if rank_dirs:
        files = [f for d in rank_dirs for f in d.glob("prefill-gpu-*.json")]
        require(len(files)==16, "need eight P files from each of 238/88")
        ranks = [json.loads(p.read_bytes()) for p in files]
        require(all(r["batch"]==report["batch"] for r in ranks), "foreign P trace")
    else:
        ranks = [dict(batches=rows) for rows in by_dp.values()]
    seen, rows, layers = set(), [], []
    for rank in ranks:
        for row in rank["batches"]:
            seq = row["seq"]
            if seq not in selected:
                continue
            dp, tp = row["dp"], row["tp"]
            key = (seq, tp)
            require(key not in seen and row["tokens"]==selected[seq]["tokens"]
                    and row["requests"]==selected[seq]["requests"][dp],
                    f"inconsistent P trace {key}")
            seen.add(key)
            common = dict(batch_id=seq, tp=tp, dp=dp)
            rows.append(dict(**common, mode=row["mode"], requests=row["requests"],
                             pending_read=row["pending_read"], promoted_read=row["promoted_read"],
                             pending_read_source=row.get("pending_read_source"),
                             select_ms=(row["sync_ns"]-row["select_ns"])/1e6,
                             dp_sync_ms=(row["selected_ns"]-row["sync_ns"])/1e6,
                             prepare_ms=(row["launch_ns"]-row["selected_ns"])/1e6,
                             submit_ms=(row["submitted_ns"]-row["launch_ns"])/1e6,
                             submit_to_collect_ms=(row["collect_ns"]-row["submitted_ns"])/1e6,
                             collect_ms=(row["collected_ns"]-row["collect_ns"])/1e6,
                             copy_wait_ms=((row["copy_done_ns"]-row["collect_ns"])/1e6
                                           if "copy_done_ns" in row else None),
                             collect_after_gpu_ms=row["collect_after_gpu_ms"],
                             clock_uncertainty_us=row["clock_uncertainty_us"],
                             **{k+"_ms":v for k,v in row["gpu_ms"].items()}))
            for layer, events in row.get("layers",{}).items():
                for stage, start, end in events:
                    layers.append(dict(**common, layer=layer, stage=stage,
                                       start_ms=start, end_ms=end, duration_ms=end-start))
    require(len(seen)==len(ranks)*len(batches), "incomplete P rank coverage")
    if rank_dirs:
        require(layers and all({tp for s,tp in seen if s==seq}==set(range(16))
                               for seq in selected), "missing P rank/layer data")
    output.mkdir(parents=True, exist_ok=True)
    dump_csv(output/"global-batches.csv", batches)
    dump_csv(output/"p-stages.csv", rows)
    dump_csv(output/"p-requests.csv", requests)
    dump_csv(output/"p-layers.csv", layers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--ranks",type=Path,nargs=2,metavar=("P238","P88"))
    args = parser.parse_args()
    flatten(json.loads(args.probe.read_bytes()),args.out,args.ranks)
