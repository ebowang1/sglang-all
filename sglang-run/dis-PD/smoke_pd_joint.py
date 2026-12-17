"""Three isolated engines: real L3 GET/PUT and PD WRITE in the same P engine."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import mmap
import os
import time
from types import SimpleNamespace as NS

import torch
from mooncake.engine import TransferEngine, PdSignalLink
from sglang.srt.mem_cache import l3_rdma_qos as l3
from sglang.srt.mem_cache.prefill_ep_qos import initialize_signal
from sglang.srt.disaggregation.pd_signal import SessionLinks, initialize_decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--nic", required=True)
    args = parser.parse_args()
    assert os.environ["QOS_EP_WINDOW"] == "early_read"
    assert os.environ["SGLANG_L3_QOS_LOCAL_RANKS"] == "1"
    p, d, store = TransferEngine(), TransferEngine(), TransferEngine()
    for engine in (p, d, store):
        assert engine.initialize(args.ip, "P2PHANDSHAKE", "rdma", args.nic) == 0
    d_id = f"{args.ip}:{d.get_rpc_port()}"
    store_id = f"{args.ip}:{store.get_rpc_port()}"
    assert store_id != d_id
    n = 4*1024**2
    cpu = [mmap.mmap(-1, 2*n) for _ in (p, store)]
    a, b = [ctypes.addressof(ctypes.c_char.from_buffer(m)) for m in cpu]
    assert p.register_memory(a, 2*n, "cpu:0") == 0
    assert store.register_memory(b, 2*n, "cpu:0") == 0
    src = torch.arange(n, dtype=torch.uint8, device="cuda")
    dst = torch.zeros_like(src)
    assert p.register_memory(src.data_ptr(), n, "cuda:0") == 0
    assert d.register_memory(dst.data_ptr(), n, "cuda:0") == 0
    win = initialize_decode(0, NS(first_k_dense_replace=3, moe_layer_freq=1))
    local = initialize_signal("cuda", 0)
    local.bind_read_group(0)
    shared = NS(engine=p, gpu_id=0, get_ib_device=lambda: args.nic)
    l3.register_engine(shared, [store_id], remote_dev="cpu:0", direction="all")

    def side(engine, role):
        return SessionLinks(NS(engine=NS(engine=engine, get_ib_device=lambda: args.nic),
                               server_args=NS(disaggregation_mode=role,
                                              enable_pd_remote_signal=True, pd_write_wqe_limit=16)),
                            PdSignalLink, win)

    pre, dec = side(p,"prefill"), side(d,"decode")
    offer, ready = dec.offer(dict(rank_ip=args.ip,rank_port=1), [n])
    dec.finish(pre.accept(NS(mooncake_session_id=d_id,dst_kv_ptrs=[dst.data_ptr()]), offer))
    assert ready.is_set()

    def get():
        return p.transfer_sync_read(store_id,a,b,n)

    def put():
        return p.transfer_sync_write(store_id,a+n,b+n,n)

    def pd():
        return p.transfer_sync_write(d_id,src.data_ptr(),dst.data_ptr(),n)

    try:
        assert get()==put()==pd()==0
        dst.zero_()
        ctypes.memset(b, 42, n)
        ctypes.memset(a+n, 31, n)
        with ThreadPoolExecutor(3) as pool:
            try:
                win.attention(3)
                win.dispatch()
                local.arm_reads()
                torch.cuda.synchronize()
                time.sleep(.02)
                transfers = [pool.submit(op) for op in (get, put, pd)]
                time.sleep(.04)
                print("local+remote pending:",[not t.done() for t in transfers],flush=True)
                assert not any(t.done() for t in transfers)
                local.release_reads()
                torch.cuda.synchronize()
                read, write, kv = transfers
                assert read.result(2)==write.result(2)==0
                assert cpu[0][:]==cpu[1][:] and not kv.done()
                assert pre.stats()["remote_blocks"] > 0
            finally:
                local.release_reads()
                win.complete()
                torch.cuda.synchronize()
            assert kv.result(3)==0 and torch.equal(src,dst)
        counts = pre.stats()
        group = p.l3_read_group_stats()
        assert counts["local_blocks"] and counts["remote_blocks"]
        assert group["peak_reserved"] and group["outstanding"]==counts["outstanding"]==0
        assert not (l3.watcher_errors(0) or counts["timeouts"] or dec.stats()["errors"])
        print("PASS early_read/all + remote PD",counts,group,dec.stats())
    finally:
        win.publisher.close()
        l3._unregister_all()
        p.unregister_memory(a)
        store.unregister_memory(b)
        p.unregister_memory(src.data_ptr())
        d.unregister_memory(dst.data_ptr())


if __name__=="__main__":
    main()
