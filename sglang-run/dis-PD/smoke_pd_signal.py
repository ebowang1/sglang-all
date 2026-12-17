"""Isolated Linux smoke test for the PD core extension. No model or server."""
import argparse
import ctypes
import mmap
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

from mooncake.engine import PdSignalLink, PdSignalPublisher, TransferEngine


def wait_until(predicate, reason):
    deadline = time.monotonic() + 2
    while not predicate():
        if time.monotonic() > deadline:
            raise RuntimeError(reason)
        time.sleep(0.0002)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--nic", required=True)
    parser.add_argument("--gid", type=int, default=3)
    args = parser.parse_args()
    engines = [TransferEngine(), TransferEngine()]
    for e in engines:
        assert e.initialize(args.ip, "P2PHANDSHAKE", "rdma", args.nic) == 0
    p, d = engines
    session = f"{args.ip}:{d.get_rpc_port()}"
    print("ports", p.get_rpc_port(), d.get_rpc_port(), flush=True)
    assert p.get_rpc_port() != d.get_rpc_port()
    n = 16 * 1024**2
    src, dst = mmap.mmap(-1, 2*n), mmap.mmap(-1, 2*n)
    a, b = [ctypes.addressof(ctypes.c_char.from_buffer(m)) for m in (src, dst)]
    assert p.register_memory(a, 2*n, "cpu:0") == 0
    assert d.register_memory(b, 2*n, "cpu:0") == 0
    local = tempfile.TemporaryFile(dir="/dev/shm")
    local.truncate(mmap.PAGESIZE)
    slot = mmap.mmap(local.fileno(), mmap.PAGESIZE)
    p.configure_l3_read_group(local.fileno(), 1, 16, [session])
    send = PdSignalLink(args.nic, args.gid, False)
    receive = PdSignalLink(args.nic, args.gid, True)
    send.connect(receive.descriptor())
    receive.connect(send.descriptor())
    remote = ctypes.c_uint64()
    pub = PdSignalPublisher(ctypes.addressof(remote))
    pub.add(send)
    p.register_pd_write_target(session, [(b, n)], 16, receive)
    try:
        assert p.transfer_sync_write(session, a+n, b+n, 65536) == 0
        assert p.pd_write_stats()["posted"] == 0
        for j in range(2):
            ctypes.memset(a, j+1, n)
            ctypes.memset(b, 0, n)
            initial = p.pd_write_stats()
            remote.value = j*4+3
            wait_until(lambda: p.pd_write_stats()["signaled"] == 1, "no signal")
            time.sleep(0.005)
            with ThreadPoolExecutor(1) as pool:
                task = pool.submit(p.transfer_sync_write, session, a, b, n)
                try:
                    wait_until(lambda: p.pd_write_stats()["remote_blocks"] >
                               initial["remote_blocks"], "no remote block")
                    slot[0:4] = (j+1).to_bytes(4, "little")
                    wait_until(lambda: p.pd_write_stats()["local_blocks"] >
                               initial["local_blocks"], "no local block")
                    if j == 0:
                        remote.value = 4
                    else:
                        slot[0:4] = bytes(4)
                    time.sleep(0.01)
                    assert not task.done() and p.pd_write_stats()["posted"] == initial["posted"]
                finally:
                    remote.value = j*4+4
                    slot[0:4] = bytes(4)
                assert task.result(timeout=5) == 0 and src[:n] == dst[:n]
            stats = p.pd_write_stats()
            assert stats["posted"] > initial["posted"] and 0 < stats["peak"] <= 16
            assert stats["outstanding"] == stats["timeouts"] == 0
            print("paired pause", j, stats, flush=True)
        assert p.transfer_sync_read(session, a+n, b+n, 65536) == 0
        assert p.l3_read_group_stats()["outstanding"] == 0
        assert pub.stats()["errors"] == 0
        print("PASS", pub.stats(), p.l3_read_group_stats())
    finally:
        pub.close()
        p.unregister_memory(a)
        d.unregister_memory(b)
        slot.close()
        local.close()


if __name__ == "__main__":
    main()
