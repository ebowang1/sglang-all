"""Opt-in, per-rank timing for short eager P runs. No new collectives.

GPU markers are recorded on the producing stream with the common device
globaltimer. Host time is used for scheduling and for collecting the result.
"""
import json
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

current = None
_LIMIT = 524288
_TAGS = ("forward_start", "forward_end", "load_start", "load_end",
         "wait_start", "wait_end", "attention_start", "attention_end",
         "dispatch_start", "dispatch_end", "combine_start", "combine_end",
         "mlp_start", "mlp_end")
_CODES = {name: i+1 for i, name in enumerate(_TAGS)}


def init():
    global current
    if os.getenv("SGLANG_PD_PREFILL_TRACE") == "1":
        import torch
        from sglang.jit_kernel.hicache_qos import _marker_module

        if current is not None:
            raise RuntimeError("duplicate Prefill trace initialization")
        current = Trace(torch, _marker_module(), Path(os.environ["SGLANG_PD_STEP_DIR"]))


def unpack(samples):
    """Atomic writes from the load and compute streams can interleave."""
    result = defaultdict(list)
    for ns, tag in samples:
        if tag:
            result[tag >> 24].append((int(ns), _TAGS[(tag & 255)-1],
                                      ((tag >> 8) & 65535)-1))
    return result


def summarize(events, offset):
    totals = defaultdict(float)
    layers = defaultdict(list)
    opened = {}
    forward = []
    gaps = []
    for ns, name, layer in sorted(events, key=lambda x: x[0]):
        stage, edge = name.rsplit("_", 1)
        if stage == "forward":
            forward.append(ns)
        if edge == "start":
            if (stage,layer) in opened:
                raise ValueError("duplicate Prefill start")
            opened[stage,layer] = ns
        else:
            start = opened.pop((stage,layer))
            totals[stage] += (ns-start)/1e6
            if layer >= 0:
                layers[layer].append((stage,start,ns))
            if stage == "dispatch":
                gaps.append((layer,ns))
        if name == "combine_start":
            if not gaps or gaps[-1][0] != layer:
                raise ValueError("Combine without corresponding Dispatch")
            begin = gaps.pop()[1]
            totals["expert"] += (ns-begin)/1e6
            layers[layer].append(("expert",begin,ns))
    if opened or gaps or len(forward) != 2:
        raise ValueError("incomplete Prefill markers")
    anchor = forward[0]
    # Per-stream durations can overlap. Never add H2D or Attention wait to
    # forward; expert is the interval between dispatch and combine.
    return dict(gpu_ms=dict(totals), gpu_start_ns=anchor, gpu_end_ns=forward[-1],
                gpu_end_host_ns=forward[-1]+offset,
                layers={str(k): [(op, (s-anchor)/1e6, (e-anchor)/1e6)
                                 for op,s,e in values] for k,values in layers.items()})


class Trace:
    def __init__(self, torch, module, folder):
        self.torch, self.module = torch, module
        self.gpu = torch.cuda.current_device()
        self.path = folder / f"prefill-gpu-{self.gpu}.json"
        self.buf = torch.zeros((_LIMIT+1,2),dtype=torch.int64,device="cuda")
        torch.cuda.current_stream().synchronize()  # before first use by the load stream
        self.rows = {}
        self.seq = self.saved = self.active = 0
        self.layer = -1
        self.select_ns = self.sync_ns = 0
        self.new_reads = []

    def tick(self, tag):
        self.module.probe_tick(self.buf, self.buf.data_ptr(), tag)

    def mark(self, name, layer=None):
        load = name.startswith("load_")
        seq = self.seq+1 if load else self.active
        if not seq:
            return
        if layer is None:
            layer = self.layer
        self.tick((seq << 24) | ((layer+1) << 8) | _CODES[name])

    def selected(self, batch, ps):
        # PP1/DP attention issues the same ordered non-empty global batches,
        # including an IDLE launch on every rank with zero local tokens.
        self.seq += 1
        batch.pd_trace_id = self.seq
        vector = getattr(batch, "pd_token_vector", None)
        row = dict(seq=self.seq, tp=int(ps.tp_rank), dp=int(ps.attn_dp_rank),
                   tokens=vector, mode=batch.forward_mode.name,
                   requests=[r.rid for r in batch.reqs],
                   extend=list(batch.extend_lens or []),
                   pending_read=getattr(self, "pending_read", None),
                   pending_read_source=getattr(self, "pending_read_source", None),
                   promoted_read=getattr(self, "promoted_read", None),
                   select_ns=self.select_ns, sync_ns=self.sync_ns,
                   selected_ns=time.perf_counter_ns())
        self.rows[self.seq] = row

    def run(self, scheduler, batch):
        row = self.rows[batch.pd_trace_id]
        row["launch_ns"] = time.perf_counter_ns()
        self.active = batch.pd_trace_id
        self.layer = -1
        try:
            return scheduler.run_batch(batch)
        finally:
            self.active = 0
            row["submitted_ns"] = time.perf_counter_ns()

    def result(self, scheduler, batch, result):
        row = self.rows[batch.pd_trace_id]
        row["collect_ns"] = time.perf_counter_ns()
        scheduler.process_batch_result(batch, result)
        row["collected_ns"] = time.perf_counter_ns()

    @contextmanager
    def forward(self):
        self.mark("forward_start", -1)
        try:
            yield
        finally:
            self.mark("forward_end", -1)

    def snapshot(self):
        # Called by server_info at explicit barriers, not by each forward.
        if self.seq != self.saved and all("collected_ns" in r for r in self.rows.values()):
            self.torch.cuda.synchronize()
            lo = time.perf_counter_ns()
            self.tick(0)
            self.torch.cuda.current_stream().synchronize()
            hi = time.perf_counter_ns()
            n = int(self.buf[0,0].item())
            if n > _LIMIT:
                raise RuntimeError("P trace buffer overflow, shorten the diagnostic run")
            samples = self.buf[1:n+1].cpu().tolist()
            offset = (hi+lo)//2 - samples[-1][0]
            for seq, events in unpack(samples).items():
                row = self.rows[seq]
                if "gpu_ms" not in row:
                    row.update(summarize(events, offset))
                    row["clock_uncertainty_us"] = (hi-lo)/2000
                    row["collect_after_gpu_ms"] = (
                        row["collected_ns"]-row["gpu_end_host_ns"])/1e6
            if any("gpu_ms" not in row for row in self.rows.values()):
                raise RuntimeError("missing P forward, cannot infer step time")
            temp = self.path.with_suffix(".tmp")
            with temp.open("w") as f:
                json.dump(dict(batch=os.environ["PD_BATCH"], gpu=self.gpu,
                               batches=list(self.rows.values()),
                               reads=self.new_reads), f)
            os.replace(temp, self.path)
            self.saved = self.seq
        return [{k:v for k,v in row.items() if k!="layers"}
                for row in self.rows.values() if "gpu_ms" in row][-256:]
