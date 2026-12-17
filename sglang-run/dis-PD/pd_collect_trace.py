"""Reduce one node's measurement-only Nsight Systems SQLite export, using local time only."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
import sqlite3

from pd_collect import distribution, dump_csv
import pd_config as c
from pd_workload import require


def classify(name):
    match = re.search(r"deep_ep::(internode(?:_ll)?)::(dispatch|combine)(?:<|\()", name)
    if match:
        return match[1] + "." + match[2]
    if "hicache_qos::mark_pd(" in name:
        return "marker"
    if "hicache_qos::transfer" in name:
        for flag, direction in (("0|false", "H2D"), ("1|true", "D2H")):
            if re.search(r",\s*(?:\(bool\))?(" + flag + r")\s*>", name):
                return direction
    if ("hicache_transfer_per_layer" in name or
            "get_global_offset_pf<const char>, &get_global_offset_lf<char>" in name):
        return "H2D"
    if ("hicache_transfer_all_layer" in name or
            "get_global_offset_lf_tbl<const char>, &get_global_offset_pf<char>" in name):
        return "D2H"


def merged(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def overlap(ep, other):
    # Each input is a union. Simultaneous calls must never count twice.
    if not ep or not other:
        return None
    total = sum(b-a for a,b in ep)
    j = hits = 0
    for a,b in ep:
        while j < len(other) and other[j][1] <= a:
            j += 1
        k = j
        while k < len(other) and other[k][0] < b:
            hits += max(0, min(b, other[k][1])-max(a, other[k][0]))
            k += 1
    return dict(ep_ns=total, intersection_ns=hits, fraction=hits/total)


def analyze(db, node, arm):
    role = c.WORKERS[node][0]
    windows = defaultdict(lambda: defaultdict(list))
    devices = defaultdict(set)
    for gpu,pid,start,end,name in db.execute("""
        SELECT k.deviceId, (k.globalPid >> 24) & 16777215, k.start, k.end, s.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
        WHERE k.end>k.start AND (s.value LIKE '%deep_ep::internode%'
            OR s.value LIKE '%hicache%' OR s.value LIKE '%transfer_kernel_impl%')
        ORDER BY k.start"""):
        kind = classify(name)
        if kind:
            devices[pid].add(gpu)
            windows[gpu][kind].append((start,end))
    require(windows, "no supported kernels in capture")
    calls = []
    unmapped = 0
    columns = {r[1] for r in db.execute("pragma table_info(NVTX_EVENTS)")}
    if role == "prefill" and columns:
        label = "coalesce(e.text,s.value)" if "textId" in columns else "e.text"
        join = "LEFT JOIN StringIds s ON s.id=e.textId" if "textId" in columns else ""
        for pid,a,b,text in db.execute(f"""
            SELECT (e.globalTid >> 24) & 16777215,e.start,e.end,{label}
            FROM NVTX_EVENTS e {join} WHERE e.end>e.start AND {label} LIKE 'PD_MAIN:%'
            ORDER BY e.start"""):
            _,kind,*fields = text.split(":")
            if kind not in ("PD","GET","PUT"):
                continue
            if len(devices[pid]) != 1:
                unmapped += 1
                continue
            gpu, = devices[pid]
            windows[gpu][kind].append((a,b))
            calls.append(dict(node=node, gpu=gpu, pid=pid, kind=kind,
                              start_ns=a, end_ns=b, duration_us=(b-a)/1000,
                              rid=fields[0] if kind=="GET" else None,
                              room=fields[0] if kind=="PD" else None,
                              payload_bytes=int(fields[1]) if kind=="PD" else None))
    report = dict(node=node, arm=arm, role=role, unmapped_ranges=unmapped, gpus={})
    expected = "internode" if role=="prefill" else "internode_ll"
    for gpu, data in sorted(windows.items()):
        d = report["gpus"][str(gpu)] = dict(duration_us={}, overlap={})
        if role == "decode" and arm == "full":
            markers = data.get("marker", [])
            d["paired_markers"] = bool(markers) and len(markers)%2==0 and all(
                x[1] <= y[0] for x,y in zip(markers, markers[1:]))
            if d["paired_markers"]:
                # Ordered GPU marks bracket a candidate window, not actual NIC silence.
                data["marker_window"] = [(x[1], y[0]) for x,y in zip(markers[::2],markers[1::2])]
        for key, seq in data.items():
            d["duration_us"][key] = distribution((b-a)/1000 for a,b in seq)
        for op in ("dispatch","combine"):
            key = expected+"."+op
            ep = merged(data.get(key, []))
            kinds = ["H2D","D2H","GET","PUT","PD"] if role=="prefill" else ["marker_window"]
            d["overlap"][op] = {k:overlap(ep,merged(data.get(k,[]))) for k in kinds}
    report["complete_ep"] = set(windows)==set(range(8)) and all(
        data.get(expected+".dispatch") and data.get(expected+".combine") for data in windows.values())
    report["markers_complete"] = (report["complete_ep"] and all(
        d.get("paired_markers") for d in report["gpus"].values())
        if role=="decode" and arm=="full" else None)
    return report,calls


def reduce_node(folder, node, arm):
    folder = folder.resolve()
    db = sqlite3.connect((folder/"measure.sqlite").as_uri()+"?mode=ro",uri=True)
    try:
        report,calls = analyze(db,node,arm)
    finally:
        db.close()
    report["batch"] = folder.parent.name
    require(folder.name==node, "expected BATCH/NODE directory")
    out = folder/"gpu"
    out.mkdir()
    c.save(out/"gpu.json",report)
    dump_csv(out/"calls.csv",calls)
    print(out, "EP coverage", report["complete_ep"], "unmapped", report["unmapped_ranges"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("node",choices=c.WORKERS)
    parser.add_argument("arm",choices=("default","full"))
    args = parser.parse_args()
    reduce_node(args.folder,args.node,args.arm)
