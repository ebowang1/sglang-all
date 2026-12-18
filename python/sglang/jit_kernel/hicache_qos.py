"""Stream-ordered, rank-local pause/resume for CUDA HiCache SM copies."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.jit_kernel.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi import Module


@cache_once
def _marker_module() -> Module:
    return load_jit(
        "hicache_qos_marker",
        cuda_files=["hicache_qos.cuh"],
        cuda_wrappers=[
            ("write", "&hicache_qos::write"),
            ("write_pd", "&hicache_qos::write_pd"),
            ("probe_tick", "&hicache_qos::probe_tick"),
            ("register_read_group", "&hicache_qos::register_read_group"),
            ("write_read_group", "&hicache_qos::write_read_group"),
            ("mapped_host_address", "&hicache_qos::mapped_host_address"),
        ],
    )


@cache_once
def _copy_module(vec_bytes: int, unroll: int) -> Module:
    args = make_cpp_args(vec_bytes, unroll)
    return load_jit(
        "hicache_qos_copy_v2",
        *args,
        cuda_files=["hicache_qos.cuh"],
        cuda_wrappers=[
            ("one", f"&hicache_qos::copy<{args}, false>"),
            ("all_layers", f"&hicache_qos::copy<{args}, true>"),
        ],
    )


def _config(item_bytes: int, vectorized: bool) -> tuple[int, int, int]:
    if type(item_bytes) is not int or not (0 < item_bytes < 2**31):
        raise ValueError("HiCache item_bytes must be a positive int32 byte count")
    if type(vectorized) is not bool:
        raise TypeError("HiCache vectorized must be a bool")
    if item_bytes % (128 if vectorized else 8):
        raise ValueError("HiCache item must be 128B (vector) or 8B (warp) divisible")
    if not vectorized:
        return 0, 1, 8  # one runtime-sized specialization for the generic path
    # Match native HiCache's default subgroup width and register package size.
    unroll = 4 if item_bytes <= 512 else 2 if item_bytes <= 1024 else 1
    return item_bytes, unroll, 4 * unroll


class HiCacheQosSignal:
    """Own the pinned mapping and the CUDA anchor used to resolve the TVM stream.

    The controller keeps this object alive for the device's lifetime. As with
    the native HiCache API, the caller retains pools, pointer tables and index
    tensors until the copy-stream completion event. There is no CPU/device sync
    on the transfer/marker paths. A PAUSE lasting 5 s fails open for each stuck
    CTA's remaining work, not for subsequent launches or for the global signal.
    """

    def __init__(self, device):
        if isinstance(device, int):
            device = torch.device("cuda", device)
        device = torch.device(device)
        if device.type != "cuda" or torch.version.cuda is None:
            raise ValueError("HiCache QoS requires an NVIDIA CUDA device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.read_group = None
        self._read_epoch = 0
        self._read_armed = False
        with torch.cuda.device(device):
            self._marker = _marker_module()
            self._anchor = torch.empty(1, dtype=torch.uint8, device=device)
            # Initialized by the host *before* any launches on any stream.
            self._words = torch.zeros(
                2, dtype=torch.int32, device="cpu", pin_memory=True
            )
            self._address = self.mapped_host_address(self._words)

    @property
    def host_address(self) -> int:
        """Host virtual address watched by RDMA controllers.

        ``_address`` is the CUDA-visible alias and must not be dereferenced by
        a CPU thread. The watcher and the GPU marker intentionally use distinct
        aliases of the same pinned words.
        """
        return self._words.data_ptr()

    def mapped_host_address(self, tensor: torch.Tensor) -> int:
        """Return the device-visible address of the first byte of this CPU view."""
        if tensor.device.type != "cpu" or not tensor.numel():
            raise ValueError("Expected a nonempty pinned CPU tensor")
        with torch.cuda.device(self.device):
            return self._marker.mapped_host_address(self._anchor, tensor.data_ptr())

    def prepare_copy(self, *, item_bytes: int, vectorized: bool) -> None:
        """Optionally prebuild both copy directions during pool initialization."""
        size, unroll, _ = _config(item_bytes, vectorized)
        with torch.cuda.device(self.device):
            _copy_module(size, unroll)

    def bind_read_group(self, tp_rank):
        from sglang.srt.mem_cache.l3_read_group import ReadGroup

        with torch.cuda.device(self.device):
            if self.read_group is None:
                self.read_group = ReadGroup(
                    tp_rank,
                    lambda addr, size: self._marker.register_read_group(
                        self._anchor, addr, size
                    ),
                )

    def data_window_args(self, *, local_only=False):
        """Device aliases for native markers. A zero group disables native READ writes."""
        if self._read_armed:
            raise RuntimeError("Cannot mix early pause with a data window")
        if local_only:
            return self._address, 0, 1
        self._read_epoch = (self._read_epoch % 0xFFFFFFFF) + 1
        group = self.read_group.device_address if self.read_group is not None else 0
        return self._address, group, self._read_epoch

    def arm_reads(self):
        if self.read_group is None or self._read_armed:
            return
        # Distinguish adjacent windows even if no CPU sender saw the zero.
        self._read_epoch = (self._read_epoch % 0xFFFFFFFF) + 1
        with torch.cuda.device(self.device):
            self._marker.write_read_group(
                self._anchor, self.read_group.device_address, self._read_epoch
            )
        self._read_armed = True

    def release_reads(self):
        if not self._read_armed:
            return
        with torch.cuda.device(self.device):
            self._marker.write_read_group(
                self._anchor, self.read_group.device_address, 0
            )
        self._read_armed = False

    def write(self, paused: bool) -> None:
        if type(paused) is not bool:
            raise TypeError("HiCache pause marker must be a bool")
        with torch.cuda.device(self.device):
            if paused:
                self.arm_reads()
            try:
                self._marker.write(self._anchor, self._address, paused)
            finally:
                if not paused:
                    self.release_reads()

    def watchdog_triggered(self) -> bool:
        """Sticky diagnostic. Only read after synchronizing *both* copy streams."""
        return bool(self._words[1].item())

    def mark_demand(self, word, layer):
        word.record_stream(torch.cuda.current_stream(self.device))
        self._marker.write_read_group(self._anchor, word.data_ptr(), layer)

    def _metadata(self, tensor, dtypes, name):
        if (
            tensor.device != self.device
            or tensor.dtype not in dtypes
            or tensor.layout != torch.strided
            or tensor.ndim != 1
            or not tensor.is_contiguous()
            or tensor.data_ptr() % tensor.element_size()
        ):
            raise ValueError(
                f"{name} must be an aligned contiguous {dtypes} vector on {self.device}"
            )

    def _check_copy(self, src_indices, dst_indices, item_bytes, ss, ds, vectorized):
        size, unroll, align = _config(item_bytes, vectorized)
        for stride in (ss, ds):
            if (
                type(stride) is not int
                or not (item_bytes <= stride < 2**63)
                or stride % align
            ):
                raise ValueError(
                    f"HiCache byte strides must cover the item and be {align}B aligned"
                )
        for idx in (src_indices, dst_indices):
            self._metadata(idx, (torch.int32, torch.int64), "HiCache indices")
        if src_indices.numel() != dst_indices.numel():
            raise ValueError("HiCache source and destination index counts differ")
        return size, unroll, align

    def load_layer(
        self,
        *,
        src: torch.Tensor,
        dst: torch.Tensor,
        src_indices: torch.Tensor,
        dst_indices: torch.Tensor,
        item_bytes: int,
        src_stride_bytes: int,
        dst_stride_bytes: int,
        vectorized: bool,
    ) -> None:
        """Copy independent indexed rows of one pinned CPU layer into a CUDA layer.

        Treat views as base addresses with explicit byte strides; never flatten
        a page_first layer into a (potentially copied) contiguous intermediary.
        """
        ss, ds = src_stride_bytes, dst_stride_bytes
        size, unroll, align = self._check_copy(
            src_indices, dst_indices, item_bytes, ss, ds, vectorized
        )
        if (
            src.device.type != "cpu"
            or dst.device != self.device
            or src.dtype != dst.dtype
        ):
            raise ValueError("HiCache expects matching CPU source / CUDA target dtypes")
        if src.layout != torch.strided or dst.layout != torch.strided:
            raise ValueError("HiCache layers must have strided storage")
        if not src_indices.numel():
            return

        def capacity(tensor, stride):
            # Storage-relative bounds also work for non-contiguous slices whose
            # logical nbytes are smaller than the span of their physical rows.
            offset = tensor.storage_offset() * tensor.element_size()
            remaining = tensor.untyped_storage().nbytes() - offset
            if not tensor.numel() or remaining < item_bytes:
                raise ValueError("HiCache layer storage is too small for one item")
            max_row = (remaining - item_bytes) // stride
            if tensor.ndim >= 2 and tensor.stride(0) * tensor.element_size() == stride:
                max_row = min(max_row, tensor.size(0) - 1)
            return max_row

        src_max, dst_max = capacity(src, ss), capacity(dst, ds)
        with torch.cuda.device(self.device):
            sp, dp = self.mapped_host_address(src), dst.data_ptr()
            if (sp | dp) % align:
                raise ValueError(f"HiCache layer addresses must be {align}B aligned")
            _copy_module(size, unroll).one(
                src_indices,
                dst_indices,
                self._address,
                sp,
                dp,
                1,
                item_bytes,
                ss,
                ds,
                src_max,
                dst_max,
                *getattr(self, "pd_demand", (0, 0)),
            )

    def offload_all(
        self,
        *,
        src_ptrs: torch.Tensor,
        dst_ptrs: torch.Tensor,
        src_indices: torch.Tensor,
        dst_indices: torch.Tensor,
        item_bytes: int,
        src_stride_bytes: int,
        dst_stride_bytes: int,
        vectorized: bool,
    ) -> None:
        """Copy indexed rows for every layer in two CUDA uint64 address tables.

        Table entries are GPU-accessible pool addresses, not opaque CPU pointers;
        use mapped_host_address() when building the pinned side. Allocation sizes
        are not encoded in these tables: the owning pool must provide valid row
        indices. Null/misaligned entries are rejected on-device before dereference.
        """
        ss, ds = src_stride_bytes, dst_stride_bytes
        size, unroll, _ = self._check_copy(
            src_indices, dst_indices, item_bytes, ss, ds, vectorized
        )
        for table in (src_ptrs, dst_ptrs):
            self._metadata(table, (torch.uint64,), "HiCache pointer table")
        layers = src_ptrs.numel()
        if layers != dst_ptrs.numel():
            raise ValueError("HiCache source and destination layer counts differ")
        if not layers or not src_indices.numel():
            return
        # Protect offset arithmetic. Unlike single-layer tensors there is no
        # backing storage metadata available for pointers inside a device table.
        limit = 2**63 - item_bytes
        with torch.cuda.device(self.device):
            _copy_module(size, unroll).all_layers(
                src_indices,
                dst_indices,
                self._address,
                src_ptrs.data_ptr(),
                dst_ptrs.data_ptr(),
                layers,
                item_bytes,
                ss,
                ds,
                limit // ss,
                limit // ds,
                0, 0,
            )
