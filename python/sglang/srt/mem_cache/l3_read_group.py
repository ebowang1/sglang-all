"""READ pause slots. One slot means a private page per engine; N means node-wide."""

import ctypes
import mmap
import os
import tempfile
from contextlib import contextmanager

_STRIDE = 64
_PATH = "SGLANG_L3_QOS_GROUP_PATH"


@contextmanager
def launch_group(args):
    ranks = int(os.environ["SGLANG_L3_QOS_LOCAL_RANKS"])
    # One slot is local to each worker, regardless of TP/DP placement.
    # Do not create a common file whose slot zero would alias across ranks.
    if ranks == 1:
        yield
        return
    if not 2 <= ranks <= 64 or args.tp_size != ranks * args.nnodes or args.pp_size != 1:
        raise ValueError("L3 READ group requires one TP shard per local rank and PP=1")
    if _PATH in os.environ:
        raise RuntimeError("L3 READ group already initialized")
    # Spawned workers reopen the parent descriptor. No named file survives exit.
    with tempfile.TemporaryFile(dir="/dev/shm") as shared:
        shared.truncate(mmap.PAGESIZE)
        os.environ[_PATH] = f"/proc/{os.getpid()}/fd/{shared.fileno()}"
        try:
            yield
        finally:
            os.environ.pop(_PATH, None)


class ReadGroup:
    def __init__(self, tp_rank, register):
        self.ranks = int(os.environ["SGLANG_L3_QOS_LOCAL_RANKS"])
        self.limit = int(os.getenv("MAX_OUTSTANDING_WQE", "16"))
        if not 1 <= self.limit <= 65535 or not 1 <= self.ranks <= 64:
            raise ValueError("invalid L3 READ group size or max_outstanding_wqe")
        if self.ranks == 1:
            # The CPU watcher, GPU marker and Mooncake submitters of this
            # worker use aliases of the same page. No peer maps this file.
            directory = "/dev/shm" if os.path.isdir("/dev/shm") else None
            self.file = tempfile.TemporaryFile(dir=directory)
            self.file.truncate(mmap.PAGESIZE)
        else:
            if _PATH not in os.environ:
                raise RuntimeError("L3 group requires the local launch_server parent")
            self.file = open(os.environ[_PATH], "r+b", buffering=0)
        self.mapping = mmap.mmap(self.file.fileno(), mmap.PAGESIZE)
        address = ctypes.addressof(ctypes.c_uint32.from_buffer(self.mapping))
        # The signal registry retains the mapping for the CUDA worker lifetime.
        base = register(address, mmap.PAGESIZE)
        offset = (tp_rank % self.ranks) * _STRIDE
        self.host_address = address + offset
        self.device_address = base + offset

    def attach(self, engine, targets):
        configure = getattr(engine, "configure_l3_read_group", None)
        if configure is None:
            raise RuntimeError("Rebuild Mooncake with configure_l3_read_group")
        configure(self.file.fileno(), self.ranks, self.limit, targets)
