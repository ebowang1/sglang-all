"""Exercise the NIC H2D arm's routing and staged copies without RDMA hardware.

The NIC is replaced by a fake engine that copies staged rows into its receive
buffer, so these tests lock the *arm wiring*: which pool route is taken, in what
order the three copies run, that D2H stays native, and that unsupported stacks
fail closed. They do not measure RDMA bandwidth.
"""

import ast
import logging
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

_PYTHON = Path(__file__).resolve().parents[3] / "python"


class Tensor(np.ndarray):
    """NumPy stands in for the host views; only row slicing is exercised."""

    @property
    def device(self):
        return types.SimpleNamespace(type="cpu")

    def is_pinned(self):
        return True

    def is_contiguous(self):
        return self.flags.c_contiguous

    def element_size(self):
        return self.itemsize

    def stride(self, dim):
        return self.strides[dim]

    def unbind(self, dim):
        return tuple(self.swapaxes(0, dim))

    def numel(self):
        return self.size

    def to(self, dtype=None, non_blocking=False):
        return np.asarray(self, dtype=dtype).view(Tensor)

    def data_ptr(self):
        return self.ctypes.data


class FakeIndexSelect:
    """Records ``out=`` writes so ordering can be asserted."""

    def __init__(self, log):
        self.log = log

    def __call__(self, source, dim, index, out=None):
        self.log.append(("host_select", int(index.shape[0])))
        rows = np.asarray(source)[np.asarray(index)]
        out[:] = rows
        return out


class FakeEngine:
    """Stands in for IBGather: gather copies staged rows into the recv buffer."""

    def __init__(self, staging, log):
        self.staging = staging
        self.log = log
        self.device_name = "mlx5_bond_4"
        self.num_max_fetch_entries = staging.shape[0]

    def host_storage(self):
        return self.staging

    def gather_write_host_indices(self, indices, coalesce=False, max_sge_per_wr=30):
        self.log.append(("nic_write", int(indices.shape[0]), coalesce, max_sge_per_wr))
        # The NIC writes recv[i] = staging[indices[i]]; here indices are 0..n-1.
        return self.staging[np.asarray(indices)]

    def read_recv(self, count):
        self.log.append(("read_recv", count))
        return self.staging[:count].copy().view(Tensor)

    def destroy(self):
        self.log.append(("destroy",))


class FakeDeviceLayer(np.ndarray):
    LOG = None

    def index_copy_(self, dim, index, source):
        if FakeDeviceLayer.LOG is not None:
            FakeDeviceLayer.LOG.append(("device_copy", int(index.shape[0])))
        np.asarray(self)[np.asarray(index)] = np.asarray(source)
        return self

    @property
    def is_contiguous(self):
        return True

    def element_size(self):
        return self.itemsize

    def stride(self, dim):
        return self.strides[dim]


def _idx(values):
    return np.asarray(list(values), dtype=np.int64).view(Tensor)


def _device_layer(rows, width, fill):
    return np.full((rows, width), fill, dtype=np.uint8).view(FakeDeviceLayer)


def _load_nic_module(engine_factory):
    """Load nic_h2d with a stubbed ``hnd`` package and a stubbed torch module.

    The stubs are installed into ``sys.modules`` for the whole test process:
    ``NicH2dPlan.load_layer`` imports ``hnd.dualpath`` and ``torch`` at call time,
    not at module load time.
    """
    path = _PYTHON / "sglang/srt/mem_cache/nic_h2d.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    module = types.ModuleType("sglang.srt.mem_cache.nic_h2d")

    fake_dualpath = types.ModuleType("hnd.dualpath")
    fake_dualpath.NicWriteGatherPath = engine_factory
    fake_hnd = types.ModuleType("hnd")
    fake_hnd.dualpath = fake_dualpath

    fake_torch = types.ModuleType("torch")
    fake_torch.int32 = np.int32
    fake_torch.int64 = np.int64
    fake_torch.uint8 = np.uint8
    fake_torch.empty = lambda shape, dtype=None, pin_memory=False: np.empty(
        shape, dtype=dtype
    ).view(Tensor)
    fake_torch.index_select = FakeIndexSelect(MODULE_LOG)
    fake_torch.arange = lambda n, dtype=None: np.arange(n, dtype=dtype)
    fake_torch.cuda = types.SimpleNamespace(device=lambda index: _nullcontext())

    module.__dict__["torch"] = fake_torch
    sys.modules.update(
        {"hnd": fake_hnd, "hnd.dualpath": fake_dualpath, "torch": fake_torch}
    )
    code = compile(tree, str(path), "exec")
    exec(code, module.__dict__)
    return module


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


MODULE_LOG = []


def _fake_read_recv(count, log):
    log.append(("read_recv", count))
    return np.zeros((count, 64), dtype=np.uint8).view(Tensor)


def _fake_path_factory(**kwargs):
    log = kwargs.pop("_log")
    staging = np.empty(kwargs["source"].shape, dtype=np.uint8).view(Tensor)
    engine = FakeEngine(staging, log)
    return types.SimpleNamespace(
        engine=engine,
        host_storage=lambda: staging,
        write_gather_cpu_host=lambda idx: log.append(("write", int(idx.shape[0]))),
        read_recv=lambda n: engine.read_recv(n),
        close=lambda: log.append(("close",)),
        kwargs=kwargs,
    )


class TestValidateConfig(unittest.TestCase):
    def setUp(self):
        self.mod = _load_nic_module(_fake_path_factory)

    def base(self, **over):
        args = types.SimpleNamespace(
            hicache_nic_h2d=True,
            enable_prefill_ep_qos=False,
            device="cuda",
            enable_hierarchical_cache=True,
            disable_radix_cache=False,
            hicache_io_backend="kernel",
            hicache_mem_layout="layer_first",
            hicache_nic_max_fetch=8192,
            hicache_nic_num_qps=64,
            hicache_nic_qp_depth=64,
            hicache_nic_traffic_class=0,
            speculative_algorithm=None,
        )
        for key, value in over.items():
            setattr(args, key, value)
        return args

    def test_disabled_accepts_anything(self):
        self.mod.validate_config(
            types.SimpleNamespace(hicache_nic_h2d=False, enable_prefill_ep_qos=True)
        )

    def test_rejects_qos_arm_combination(self):
        with self.assertRaisesRegex(ValueError, "separate arms"):
            self.mod.validate_config(self.base(enable_prefill_ep_qos=True))

    def test_rejects_non_kernel_backend(self):
        with self.assertRaisesRegex(ValueError, "kernel"):
            self.mod.validate_config(self.base(hicache_io_backend="direct"))

    def test_rejects_draft_pools(self):
        with self.assertRaisesRegex(ValueError, "draft"):
            self.mod.validate_config(self.base(speculative_algorithm="EAGLE"))

    def test_rejects_missing_hnd_extension(self):
        with patch("importlib.util.find_spec", return_value=None):
            with self.assertRaisesRegex(ValueError, "HND extension"):
                self.mod.validate_config(self.base())

    def test_accepts_supported_stack(self):
        with patch("importlib.util.find_spec", return_value=object()):
            self.mod.validate_config(self.base(hicache_nic_traffic_class=160))

    def test_rejects_invalid_traffic_class(self):
        for value in (-1, 256):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "traffic-class"):
                    self.mod.validate_config(self.base(hicache_nic_traffic_class=value))


class TestPlanOrder(unittest.TestCase):
    def setUp(self):
        MODULE_LOG.clear()
        self.mod = _load_nic_module(lambda **kw: _fake_path_factory(**dict(kw, _log=MODULE_LOG)))

    def _plan(self):
        FakeDeviceLayer.LOG = MODULE_LOG
        layers = [np.zeros((16, 64), dtype=np.uint8).view(Tensor) for _ in range(2)]
        devices = [_device_layer(16, 64, 7) for _ in range(2)]
        pool = types.SimpleNamespace(layout="layer_first")
        device_pool = object()
        plan = self.mod.NicH2dPlan(
            pool, device_pool, 64, layers, devices,
            max_fetch_entries=8, num_qps=1, qp_queue_depth=4, device_name="mlx5_bond_4",
        )
        return plan, layers, devices, device_pool

    def test_three_copies_run_in_order(self):
        plan, _, _, device_pool = self._plan()
        host_idx = _idx([0, 1])
        dev_idx = _idx([3, 5])
        plan.load_layer(device_pool, host_idx, dev_idx, 0, "kernel")
        kinds = [entry[0] for entry in MODULE_LOG]
        self.assertEqual(kinds[0], "host_select")
        self.assertEqual(kinds[1], "write")
        self.assertEqual(kinds[2], "read_recv")
        self.assertEqual(kinds[3], "device_copy")
        self.assertIsNotNone(plan.stats()["staging_s"])

    def test_offload_is_rejected_not_silently_native(self):
        plan, _, _, device_pool = self._plan()
        with self.assertRaisesRegex(NotImplementedError, "D2H"):
            plan.offload_all(device_pool, _idx([0]), _idx([0]), "kernel")

    def test_oversized_batch_fails_before_touching_nic(self):
        plan, _, _, device_pool = self._plan()
        with self.assertRaisesRegex(ValueError, "exceeds the engine"):
            plan.load_layer(device_pool, _idx(range(9)), _idx(range(9)), 0, "kernel")
        self.assertEqual(MODULE_LOG, [])

    def test_foreign_pool_is_rejected(self):
        plan, _, _, device_pool = self._plan()
        with self.assertRaisesRegex(ValueError, "reroute"):
            plan.load_layer(object(), _idx([0]), _idx([0]), 0, "kernel")


class TestPageFirstPlan(unittest.TestCase):
    def test_strided_byte_rows_and_traffic_class(self):
        MODULE_LOG.clear()
        mod = _load_nic_module(lambda **kw: _fake_path_factory(**dict(kw, _log=MODULE_LOG)))
        pool = type("MLATokenToKVPoolHost", (), {})()
        pool.layout = "page_first"
        pool.kv_buffer = np.arange(8 * 2 * 4, dtype=np.uint8).reshape(8, 2, 1, 4).view(Tensor)
        pool.token_stride_size = 4
        device_pool = types.SimpleNamespace(kv_buffer=[
            np.zeros((8, 1, 4), dtype=np.uint8).view(FakeDeviceLayer) for _ in range(2)
        ])
        plan = mod._plan_for_pool(
            pool, device_pool, max_fetch_entries=8, num_qps=1,
            qp_queue_depth=4, device_name="mlx5_bond_4", traffic_class=160,
        )
        self.assertEqual(plan.host_layers[0].shape, (8, 4))
        self.assertEqual(plan.host_layers[0].stride(0), 8)
        self.assertEqual(plan.path.kwargs["traffic_class"], 160)
        plan.load_layer(device_pool, _idx([0, 1]), _idx([3, 5]), 0, "kernel")
        expected = np.asarray(pool.kv_buffer)[[0, 1], 0, 0, :]
        actual = np.asarray(device_pool.kv_buffer[0]).reshape(8, 4)[[3, 5]]
        np.testing.assert_array_equal(actual, expected)
        plan.close()


if __name__ == "__main__":
    unittest.main()
