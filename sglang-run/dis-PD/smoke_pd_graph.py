"""Isolated CUDA graph -> D signal -> P WRITE, with two Mooncake engines on one H20."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import mmap
import tempfile
import time
from types import SimpleNamespace as NS

import torch
from mooncake.engine import TransferEngine, PdSignalLink

from sglang.srt.disaggregation.pd_signal import SessionLinks, initialize_decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--nic", required=True)
    args = parser.parse_args()
    p, d = TransferEngine(), TransferEngine()
    for e in (p, d):
        assert e.initialize(args.ip, "P2PHANDSHAKE", "rdma", args.nic) == 0
    session = f"{args.ip}:{d.get_rpc_port()}"
    f = tempfile.TemporaryFile(dir="/dev/shm")
    f.truncate(mmap.PAGESIZE)
    # Two distinct Store and D targets are needed for the full service.
    # This isolated test uses the local mapping only as the P signal source.
    p.configure_l3_read_group(f.fileno(), 1, 16, [session])
    w = initialize_decode(0, NS(first_k_dense_replace=3, moe_layer_freq=1))
    n = 16 * 1024**2
    src = torch.arange(n, device="cuda", dtype=torch.uint8)
    dst = torch.zeros_like(src)
    torch.cuda.synchronize()
    for e, buf in ((p, src), (d, dst)):
        assert e.register_memory(buf.data_ptr(), n, "cuda:0") == 0

    def manager(e, role):
        return NS(engine=NS(engine=e, get_ib_device=lambda: args.nic),
                  server_args=NS(disaggregation_mode=role, pd_write_wqe_limit=16,
                                 enable_pd_remote_signal=True))

    def graph(mark):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            mark()
        return g

    pre = SessionLinks(manager(p, "prefill"), PdSignalLink, None)
    dec = SessionLinks(manager(d, "decode"), PdSignalLink, w)
    try:
        offer, ready = dec.offer(dict(rank_ip=args.ip, rank_port=1), [n])
        reply = pre.accept(NS(mooncake_session_id=session, dst_kv_ptrs=[dst.data_ptr()]), offer)
        dec.finish(reply)
        assert ready.is_set()
        start = graph(lambda: w.attention(3))
        finish = graph(w.complete)
        with ThreadPoolExecutor(1) as worker:
            for i in range(4):
                dst.zero_()
                start.replay()
                torch.cuda.synchronize()
                assert w.host.item() == 4*i+3
                time.sleep(0.005)
                before = pre.stats()
                task = worker.submit(p.transfer_sync_write, session, src.data_ptr(), dst.data_ptr(), n)
                deadline = time.monotonic()+1
                while pre.stats()["remote_blocks"] == before["remote_blocks"] and time.monotonic()<deadline:
                    time.sleep(0.001)
                try:
                    assert not task.done() and pre.stats()["posted"] == before["posted"]
                    assert pre.stats()["remote_blocks"] > before["remote_blocks"]
                finally:
                    finish.replay()
                    torch.cuda.synchronize()
                assert task.result(timeout=10) == 0
                assert torch.equal(src, dst)
        assert pre.stats()["outstanding"] == pre.stats()["timeouts"] == 0
        assert not dec.stats()["errors"] and not dec.stats()["skipped"]
        print("PASS GPU session", pre.stats(), dec.stats())
    finally:
        w.publisher.close()
        p.unregister_memory(src.data_ptr())
        d.unregister_memory(dst.data_ptr())
        f.close()


if __name__ == "__main__":
    main()
