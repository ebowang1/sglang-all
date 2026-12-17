"""Short, opt-in in-place PD intervention. No extra control port or CUDA sync per step."""
import json
from functools import wraps
import os
import re
import threading
import time
from pathlib import Path

DIR = os.getenv("SGLANG_PD_STEP_DIR")
GPU = None
iteration = 0
_gloo = 0
_rows = []
_started = set()
_io = {"get_ok": 0, "put_ok": 0, "get_bytes": 0}
_affinity = bool(os.getenv("SGLANG_PD_GPU_HCAS"))


def record_io(kind, results):
    """Per process, successful L3 objects. PUTs can be deduplicated by the Store."""
    if results is not None:
        _io[kind + "_ok"] += sum(1 for x in results if x >= 0)
        if kind == "get":
            _io["get_bytes"] += sum(int(x) for x in results if x > 0)


def arm(req, links):
    """A test-only B rid carries an absolute, bounded pause interval on this rank."""
    if not DIR or not links or not links.is_p:
        return
    prefix = os.environ["PD_BATCH"] + "-freeze-"
    if (not isinstance(req.rid, str) or not req.rid.startswith(prefix)
            or not re.fullmatch(r"[0-9]{13}-[0-9]{1,4}-[0-9a-f]{12}", req.rid[len(prefix):])
            or req.rid in _started):
        return
    ms, duration, _ = req.rid[len(prefix):].split("-", 2)
    epoch, width = int(ms)/1000, int(duration)/1000
    if not links.remote and width:
        raise ValueError("Default-WQE16 cannot issue a forced pause")
    if not (0 <= width <= 3 and -15 <= epoch-time.time() <= 10):
        raise ValueError("Invalid diagnostic interval")
    with links.lock:
        targets = list(links.probe_targets.items())
    if not targets:
        raise RuntimeError("No live PD diagnostic session")
    _started.add(req.rid)
    threading.Thread(target=observe, args=(links, targets, epoch, width, req.rid),
                     name="PDProbe", daemon=True).start()


def observe(links, targets, epoch, width, rid):
    engine = links.engine
    path = Path(DIR)/f"tx-{links.gpu}-{rid}.jsonl"
    counter = Path("/sys/class/infiniband")/links.device/"ports/1/counters/port_xmit_data"
    with path.open("x", encoding="utf8", buffering=1) as stream:
        def log(kind):
            s = engine.pd_write_stats()
            record = dict(kind=kind, when=time.time_ns(), planned=epoch, duration=width,
                          gpu=links.gpu, **s)
            if _affinity:
                record.update(device=links.device, **_io)
            if _affinity or links.gpu == 0:
                try:
                    record["tx_words"] = int(counter.read_text())
                except (OSError, ValueError):
                    pass
            stream.write(json.dumps(record)+"\n")
        def set_gate(on):
            for session, gpu in targets:
                args = (f"cuda:{links.gpu}", session, f"cuda:{gpu}")
                if on:
                    rc = engine.pause_transfer(*args, 1.0, "write")
                else:
                    rc = engine.resume_transfer(*args)
                if rc:
                    raise RuntimeError(f"PD gate returned {rc}")
        end = time.monotonic() + (epoch-time.time()) + width
        log("begin")
        while time.time() < epoch and time.monotonic() < end:
            time.sleep(min(.025,max(0,epoch-time.time())))
            log("before")
        if width and time.monotonic() < end:
            try:
                set_gate(True)
                log("pause")
                while time.monotonic() < end:
                    time.sleep(min(.025, max(0,end-time.monotonic())))
                    log("hold")
            finally:
                set_gate(False)
                log("resume")
        # In passive comparisons cover the entire B transfer, including its tail.
        for _ in range(180 if width else 720):
            time.sleep(.025)
            log("after")


class DeviceTrace:
    def __init__(self, module, device):
        import torch
        self.module = module
        self.gpu = int(torch.cuda.current_device())
        self.buf = torch.zeros((1+524288, 2), device=device, dtype=torch.int64)
        self.saved = 0
        self.stamp(0)

    def stamp(self, tag):
        self.module.probe_tick(self.buf, self.buf.data_ptr(), tag)

    def save(self):
        if not _rows or len(_rows) == self.saved:
            return
        import numpy as np
        import torch
        # Only called at idle / explicit server_info, never on a running token.
        torch.cuda.synchronize()
        lo = time.time_ns()
        self.stamp(0)
        torch.cuda.synchronize()
        hi = time.time_ns()
        n = int(self.buf[0,0].item())
        data = self.buf[1:1+n].cpu().numpy()
        path = Path(DIR)/f"gpu-{self.gpu}.npz"
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, clock=np.array([lo,hi]), n=n, gpu=data, cpu=np.array(_rows,dtype=np.int64))
        os.replace(tmp,path)
        self.saved = len(_rows)


def tick(tag):
    if GPU is not None:
        GPU.stamp(tag)


def attention_end(fn):
    if not DIR:
        return fn

    @wraps(fn)
    def call(*args, **kwargs):
        result = fn(*args, **kwargs)
        tick(12)
        return result
    return call


def init(module, device):
    global GPU
    if DIR:
        GPU = DeviceTrace(module, device)


def begin():
    global iteration, _gloo
    iteration += 1
    _gloo = 0
    return time.time_ns()


def add_gloo(ns):
    global _gloo
    _gloo += ns


def end(start, recv, queued, chosen, launched, size):
    if size >= 0:
        _rows.append((iteration,start,recv,queued,chosen,launched,time.time_ns(),_gloo,size))
    elif GPU is not None and len(_rows) >= 80:
        GPU.save()


def dump():
    if GPU is not None:
        GPU.save()
