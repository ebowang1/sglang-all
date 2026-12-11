"""Exercise the host-pool and Normal DeepEP routes without allocating CUDA memory."""

import __future__
import abc
import ast
import importlib
import importlib.util
import logging
import sys
import threading
import unittest
from contextlib import ExitStack
from enum import Enum
from functools import wraps
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock, patch

import numpy as np


_PYTHON = Path(__file__).resolve().parents[3] / "python"
_HAVE_SERVING = all(importlib.util.find_spec(pkg) for pkg in ("torch", "sglang"))
_STORAGE = "sglang.srt.mem_cache.hicache_storage"


def _load(name, definitions, **dependencies):
    if _HAVE_SERVING:
        return importlib.import_module(name)
    # Only the import graph needs CUDA/PyTorch. On a source-only checkout execute
    # whole production definitions unchanged, not copies or assertions about ASTs.
    path = _PYTHON.joinpath(*name.split(".")).with_suffix(".py")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tree.body = [n for n in tree.body if getattr(n, "name", None) in definitions]
    module = ModuleType(name)
    module.__dict__.update(dependencies, logger=logging.getLogger(name))
    code = compile(tree, str(path), "exec", __future__.annotations.compiler_flag)
    with patch.dict(sys.modules, {name: module}):
        exec(code, vars(module))
    return module


storage = _load(_STORAGE, {"PoolName"}, Enum=Enum)
PoolName = storage.PoolName
_DevMLA = type("MLATokenToKVPool", (), {})
host = _load(
    "sglang.srt.mem_cache.memory_pool_host",
    {
        "synchronized",
        "HostKVCache",
        "HiSparseHostPoolMixin",
        "HostPoolGroup",
        "MLATokenToKVPoolHost",
        "DSAIndexerPoolHost",
        "_PrefillEpQosCopy",
        "bind_prefill_ep_qos",
    },
    abc=abc,
    wraps=wraps,
    threading=threading,
    MLATokenToKVPool=_DevMLA,
    DSATokenToKVPool=type("DSATokenToKVPool", (_DevMLA,), {}),
)
controller = _load("sglang.srt.managers.cache_controller", {"HiCacheController"})


class Tensor(np.ndarray):
    """NumPy supplies real view offsets, element sizes, reshape and strides."""

    def __array_finalize__(self, source):
        self._location = getattr(source, "_location", "cpu")

    @property
    def device(self):
        return SimpleNamespace(type=self._location)

    @property
    def is_cuda(self):
        return self._location == "cuda"

    def is_pinned(self):
        return not self.is_cuda

    def is_contiguous(self):
        return self.flags.c_contiguous

    def element_size(self):
        return self.itemsize

    def stride(self, dim):
        return self.strides[dim] // self.itemsize

    def data_ptr(self):
        return self.ctypes.data

    def unbind(self, dim):
        return tuple(self.swapaxes(0, dim))

    def numel(self):
        return self.size

    def transpose(self, dim0, dim1):
        return self.swapaxes(dim0, dim1)


def tensor(values, *, device="cpu", dtype=None):
    result = np.asarray(values, dtype=dtype).view(Tensor)
    result._location = getattr(device, "type", device)
    return result


def alloc(shape, *, dtype, device="cpu", **kwargs):
    return tensor(np.empty(shape, dtype=dtype), device=device)


def entry(name, pool, anchor=False):
    return SimpleNamespace(
        name=name,
        host_pool=pool,
        device_pool=pool.device_pool,
        layer_mapper=lambda i: i,
        is_primary_index_anchor=anchor,
    )


PAGE = 64
LAYERS = 3
MAPPED_OFFSET = 1 << 36  # Mapped device VA intentionally differs from the pinned CPU VA.


class TestPoolRouting(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        if not _HAVE_SERVING:
            stack.enter_context(patch.dict(sys.modules, {_STORAGE: storage}))
        torch = SimpleNamespace(
            tensor=tensor,
            zeros=alloc,
            arange=np.arange,
            uint64=np.dtype("uint64"),
            uint8=np.dtype("uint8"),
            int64=np.dtype("int64"),
        )
        stack.enter_context(
            patch.multiple(
                host,
                create=True,
                torch=torch,
                psutil=SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=1 << 40)),
                HICACHE_HOST_MEMORY_RESERVE_BYTES=0,
                get_allocator_from_storage=Mock(),
                ALLOC_MEMORY_FUNCS={"cuda": alloc},
                _is_cuda=True,
                can_use_hicache_jit_kernel=lambda element_size: element_size % 128 == 0,
            )
        )
        stack.enter_context(
            patch.object(
                host.DSATokenToKVPool, "index_k_with_scale_buffer_dtype", torch.uint8, create=True
            )
        )
        self.signal = Mock()
        self.signal.mapped_host_address.side_effect = (
            lambda buf: buf.data_ptr() + MAPPED_OFFSET
        )
        # Non-monotonic, non-identical host and device pages catch direction swaps.
        self.hidx = self.indices(7, 1)
        self.didx = self.indices(2, 4)

    @staticmethod
    def indices(*pages):
        return tensor([p * PAGE + i for p in pages for i in range(PAGE)], device="cuda")

    def pools(self, layout="page_first", jit=False, dsa=True):
        # Skip device allocations only. Run both actual host constructors (including
        # their layout-specific data_refs) and the actual HostPoolGroup transfer loops.
        cls = host.DSATokenToKVPool if dsa else host.MLATokenToKVPool
        dev = object.__new__(cls)
        dev.size, dev.device, dev.layer_num = 6 * PAGE, "cuda", LAYERS
        dev.start_layer, dev.end_layer = 0, LAYERS - 1
        dev.kv_lora_rank, dev.qk_rope_head_dim = 60, (4 if jit else 8)
        dev.store_dtype = np.dtype("uint16")
        dev.kv_buffer = [
            alloc(
                (dev.size + PAGE, 1, dev.kv_lora_rank + dev.qk_rope_head_dim),
                dtype=dev.store_dtype,
                device="cuda",
            )
            for _ in range(LAYERS)
        ]
        dev.data_ptrs = tensor(
            [x.data_ptr() for x in dev.kv_buffer], device="cuda", dtype=np.uint64
        )
        kv = host.MLATokenToKVPoolHost(dev, 2, 0, PAGE, layout)
        if not dsa:
            return dev, kv, None, kv
        dev.index_head_dim = dev.quant_block_size = 128
        dev.index_k_with_scale_buffer = [
            alloc((7, PAGE * 132), dtype=np.uint8, device="cuda") for _ in range(LAYERS)
        ]
        idx = host.DSAIndexerPoolHost(dev, kv, layout)
        group = host.HostPoolGroup(
            [entry(PoolName.KV, kv, True), entry(PoolName.INDEXER, idx)]
        )
        return dev, kv, idx, group

    def transfer(self, dev, group):
        sidecar = SimpleNamespace(
            name=PoolName.INDEXER, host_indices=self.hidx, device_indices=self.didx
        )
        group.load_to_device_per_layer(dev, self.hidx, self.didx, 2, "kernel", [sidecar])
        group.backup_from_device_all_layer(dev, self.hidx, self.didx, "kernel", [sidecar])

    def test_group_routes_both_directions_through_one_slot(self):
        for layout in ("layer_first", "page_first"):
            for jit in (False, True):
                with self.subTest(layout=layout, jit=jit):
                    self.signal.reset_mock()
                    dev, kv, idx, group = self.pools(layout, jit)
                    host.bind_prefill_ep_qos(group, dev, "kernel", self.signal)
                    self.transfer(dev, group)
                    self.assertEqual(self.signal.load_layer.call_count, 2)
                    self.assertEqual(self.signal.offload_all.call_count, 2)
                    self.check_endpoint(
                        0, layout, kv.kv_buffer, dev.kv_buffer, dev.data_ptrs,
                        128 if jit else 136, self.hidx, self.didx, jit,
                    )
                    self.check_endpoint(
                        1, layout, idx.index_k_with_scale_buffer,
                        dev.index_k_with_scale_buffer, idx.index_k_device_ptrs,
                        PAGE * 132, [7, 1], [2, 4], False,
                    )

    def check_endpoint(self, i, layout, buf, layers, ptrs, width, hidx, didx, vector):
        load = self.signal.load_layer.call_args_list[i].kwargs
        save = self.signal.offload_all.call_args_list[i].kwargs
        row_stride = width * (1 if layout == "layer_first" else LAYERS)
        layer_step = width * (buf.shape[1] if layout == "layer_first" else 1)
        self.assertEqual(load["src"].data_ptr(), buf.data_ptr() + 2 * layer_step)
        self.assertIs(load["dst"], layers[2])
        self.assertIs(save["src_ptrs"], ptrs)
        np.testing.assert_array_equal(
            save["dst_ptrs"],
            [buf.data_ptr() + MAPPED_OFFSET + k * layer_step for k in range(LAYERS)],
        )
        for args, src, dst, src_stride, dst_stride in (
            (load, hidx, didx, row_stride, width),
            (save, didx, hidx, width, row_stride),
        ):
            self.assertEqual(args["item_bytes"], width)
            self.assertEqual(args["vectorized"], vector)
            self.assertEqual(args["src_stride_bytes"], src_stride)
            self.assertEqual(args["dst_stride_bytes"], dst_stride)
            np.testing.assert_array_equal(args["src_indices"], src)
            np.testing.assert_array_equal(args["dst_indices"], dst)

    def test_unbound_group_uses_native_page_first_kernels(self):
        dev, kv, idx, group = self.pools()
        with (
            patch.object(host, "transfer_kv_per_layer_mla_pf_lf", create=True) as load,
            patch.object(host, "transfer_kv_all_layer_mla_lf_pf", create=True) as save,
        ):
            self.transfer(dev, group)
        self.assertEqual(load.call_count, 2)
        self.assertEqual(save.call_count, 2)
        endpoints = [(kv.kv_buffer, self.hidx), (idx.index_k_with_scale_buffer, [7, 1])]
        for i, (buf, indices) in enumerate(endpoints):
            h2d = load.call_args_list[i].kwargs
            d2h = save.call_args_list[i].kwargs
            self.assertIs(h2d["src"], buf)
            self.assertIs(d2h["dst"], buf)
            np.testing.assert_array_equal(h2d["src_indices"], indices)
            np.testing.assert_array_equal(d2h["dst_indices"], indices)

    def test_rejects_uncovered_or_foreign_endpoints_before_publishing(self):
        dev, kv, idx, group = self.pools()
        other = self.pools()[0]
        for name in (PoolName.MAMBA, PoolName.DRAFT, PoolName.INDEXER):
            with self.subTest(extra=name), self.assertRaises(ValueError):
                stack = host.HostPoolGroup([*group.entries, entry(name, kv)])
                host.bind_prefill_ep_qos(stack, dev, "kernel", self.signal)
        for stack, backend in ((kv, "kernel"), (group, "direct")):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                host.bind_prefill_ep_qos(stack, dev, backend, self.signal)
        for target in (group.entries[1], idx):
            with patch.object(target, "device_pool", other), self.assertRaises(ValueError):
                host.bind_prefill_ep_qos(group, dev, "kernel", self.signal)
        with patch.object(idx, "indexer_page_stride_size", 17), self.assertRaises(ValueError):
            host.bind_prefill_ep_qos(group, dev, "kernel", self.signal)
        self.assertIsNone(kv._prefill_ep_qos)
        self.assertIsNone(idx._prefill_ep_qos)
        # A rejected group must remain usable for a subsequent valid binding.
        host.bind_prefill_ep_qos(group, dev, "kernel", self.signal)
        with self.assertRaises(ValueError):
            idx.load_to_device_per_layer(dev, self.hidx[:-1], self.didx[:-1], 1, "kernel")
        self.signal.load_layer.assert_not_called()

    def test_bound_standalone_mla_cannot_be_rerouted(self):
        dev, kv, _, _ = self.pools(dsa=False)
        host.bind_prefill_ep_qos(kv, dev, "kernel", self.signal)
        for endpoint, backend in ((dev, "direct"), (self.pools(dsa=False)[0], "kernel")):
            with self.assertRaises(ValueError):
                kv.load_to_device_per_layer(endpoint, self.hidx, self.didx, 1, backend)
            with self.assertRaises(ValueError):
                kv.backup_from_device_all_layer(endpoint, self.hidx, self.didx, backend)
        self.signal.load_layer.assert_not_called()
        self.signal.offload_all.assert_not_called()

    def test_late_draft_registration_is_rejected_only_when_bound(self):
        ctrl = object.__new__(controller.HiCacheController)
        ctrl.has_draft = ctrl.enable_storage = False
        ctrl._prefill_ep_qos_signal = self.signal
        dev, kv, _, _ = self.pools(dsa=False)
        with self.assertRaisesRegex(ValueError, "draft"):
            ctrl.set_draft_kv_pool(dev, kv)
        self.assertFalse(ctrl.has_draft)
        ctrl._prefill_ep_qos_signal = None
        ctrl.set_draft_kv_pool(dev, kv)
        self.assertIs(ctrl.mem_pool_host_draft, kv)
        self.assertTrue(ctrl.has_draft)


ep = _load(
    "sglang.srt.layers.moe.token_dispatcher.deepep",
    {"_DeepEPDispatcherImplNormal", "DeepEPNormalDispatchOutput"},
    _DeepEPDispatcherImplBase=object,
    NamedTuple=NamedTuple,
)


class TestNormalDispatcher(unittest.TestCase):
    def test_only_active_async_dispatch_and_combine_take_completion_window(self):
        for async_finish, has_signal in ((False, True), (True, False), (True, True)):
            with self.subTest(async_finish=async_finish, has_signal=has_signal):
                ops = Mock()
                wrapped = async_finish and has_signal
                # The policy's stream ordering is tested separately. Replace only
                # that boundary; execute the real dispatch/combine cores and unpacking.
                def submit(signal, previous, capture, operation, *args):
                    self.assertIs(signal, ops.signal)
                    self.assertIs(previous, ops.previous)
                    return operation(*args, capture())

                ops.run.side_effect = submit
                buf = ops.buffer
                buf.get_dispatch_layout.return_value = (2, 3, 4, True, ops.layout_event)
                buf.dispatch.return_value = (
                    "received", "ids", "weights", [4], ops.handle, ops.dispatched,
                )
                buf.combine.return_value = ("combined", None, ops.combined)
                dispatcher = object.__new__(ep._DeepEPDispatcherImplNormal)
                dispatcher.async_finish = async_finish
                dispatcher.num_experts = 1
                dispatcher._get_buffer = lambda: buf
                ops.active.return_value = ops.signal if has_signal else None
                prior = ops.previous if async_finish else None
                with patch.multiple(
                    ep,
                    create=True,
                    Buffer=ops.Buffer,
                    active_signal=ops.active,
                    run_with_completion=ops.run,
                    deep_gemm_wrapper=SimpleNamespace(ENABLE_JIT_DEEPGEMM=False),
                    DeepEPConfig=ops.config,
                    get_global_expert_distribution_recorder=ops.recorder,
                    _deepep_precompile_tp_barrier=ops.barrier,
                ):
                    result = dispatcher.dispatch_b("sent", "ids", "weights", prior)
                    self.assertEqual(result.hidden_states, "received")
                    self.assertIs(dispatcher.handle, ops.handle)
                    self.assertEqual(dispatcher.combine_b("expert_out", prior), "combined")
                self.assertEqual(ops.run.call_count, 2 if wrapped else 0)
                event = ops.Buffer.capture.return_value if wrapped else prior
                layout_args = buf.get_dispatch_layout.call_args.kwargs
                self.assertIs(layout_args["previous_event"], event)
                self.assertIs(buf.combine.call_args.kwargs["previous_event"], event)
                native_waits = int(async_finish and not wrapped)
                for completion in (ops.dispatched, ops.combined):
                    self.assertEqual(completion.current_stream_wait.call_count, native_waits)
                self.assertIsNone(dispatcher.handle)


if __name__ == "__main__":
    unittest.main()
