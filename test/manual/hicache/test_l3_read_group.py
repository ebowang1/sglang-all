"""CPU-only regression tests for mixed DeepEP and node-local L3 READ gates."""

import ast
import contextlib
import ctypes
import importlib.util
import mmap
import os
import tempfile
import unittest
from enum import IntEnum, auto
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3] / "python/sglang"
SRT = ROOT / "srt"


def load(name):
    path = SRT / "mem_cache" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def methods(path, names, **deps):
    tree = ast.parse(path.read_text(encoding="utf8"))
    tree.body = [
        fn for fn in ast.walk(tree)
        if isinstance(fn, ast.FunctionDef) and fn.name in names
    ]
    assert len(tree.body) == len(names)
    exec(compile(tree, str(path), "exec"), deps)
    return NS(**{name: deps[name] for name in names})


qos = load("prefill_ep_qos")
groups = load("l3_read_group")


class Mode(IntEnum):
    EXTEND = auto()
    MIXED = auto()
    DECODE = auto()
    IDLE = auto()
    VERIFY = auto()


class TestMixed(unittest.TestCase):
    def test_global_evidence(self):
        e, m, d, i, v = Mode
        for modes in [(d, e, e, i), (d, e, i, i), (e, i), (d, m), (m,)]:
            self.assertTrue(qos.eligible_ep_collective(list(map(int, modes)), Mode))
        for modes in [(), (d, i), (i,), (e, v), (m, 999)]:
            self.assertFalse(qos.eligible_ep_collective(modes, Mode))

    def test_scope_all_participants_capture_and_missing_gather(self):
        caps = Mock(return_value=False)
        scope = methods(
            SRT / "model_executor/model_runner.py",
            ["_prefill_ep_qos_scope"],
            ForwardBatch=object, ForwardMode=Mode, contextlib=contextlib,
            envs=NS(SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE=NS(get=lambda: False)),
            get_is_capture_mode=caps,
            torch=NS(cuda=NS(is_current_stream_capturing=lambda: False)),
            prefill_forward_scope=lambda device: contextlib.nullcontext(device),
        )._prefill_ep_qos_scope
        runner = NS(dp_size=4, is_draft_worker=False, server_args=NS(
            enable_prefill_ep_qos=True, enable_hicache_l3_rdma_qos=True,
            enable_pd_rdma_qos=False, enable_two_batch_overlap=False))
        batch = NS(forward_mode=Mode.EXTEND, input_ids=NS(device="fake"),
                   ep_qos_eligible=True)
        for local in (Mode.DECODE, Mode.EXTEND, Mode.IDLE, Mode.MIXED):
            batch._original_forward_mode = local
            with scope(runner, batch) as value:
                self.assertEqual(value, "fake")
        batch._original_forward_mode = Mode.VERIFY
        with scope(runner, batch) as value:
            self.assertIsNone(value)
        batch._original_forward_mode = Mode.DECODE
        for batch.ep_qos_eligible, caps.return_value in [(False, False), (True, True)]:
            with scope(runner, batch) as value:
                self.assertIsNone(value)

    def test_decode_path_enters_scope(self):
        tree = ast.parse((SRT / "model_executor/model_runner.py").read_text("utf8"))
        for fn in ("forward_decode", "forward_extend", "forward_idle"):
            method = next(x for x in ast.walk(tree)
                          if isinstance(x, ast.FunctionDef) and x.name == fn)
            self.assertTrue(any(isinstance(n, ast.Attribute) and
                                n.attr == "_prefill_ep_qos_scope" for n in ast.walk(method)))


class TestReadGroup(unittest.TestCase):
    def test_rank_local_pause_and_resume_are_private_in_both_directions(self):
        # Exercise the actual descriptor layout used by the Mooncake binding.
        with patch.dict(os.environ, {
            "SGLANG_L3_QOS_LOCAL_RANKS": "1",
            "MAX_OUTSTANDING_WQE": "16",
            groups._PATH: "must-not-be-opened",
        }), groups.launch_group(NS(tp_size=16, nnodes=2, pp_size=1)):
            workers, readers = [], []
            for rank in (8, 9):
                group = groups.ReadGroup(rank, lambda addr, size: addr)
                self.addCleanup(group.file.close)
                self.addCleanup(group.mapping.close)
                workers.append(ctypes.c_uint32.from_address(group.device_address))
                self.assertEqual(group.device_address, group.host_address)

                def configure(fd, slots, limit, agents):
                    self.assertEqual((slots, limit, agents), (1, 16, ["a:1", "b:2"]))
                    view = mmap.mmap(fd, mmap.PAGESIZE, access=mmap.ACCESS_READ)
                    self.addCleanup(view.close)
                    readers.append(view)

                group.attach(NS(configure_l3_read_group=configure), ["a:1", "b:2"])

            for idx, epoch, expected in [
                (0, 1, [1, 0]), (1, 2, [1, 2]), (0, 0, [0, 2]),
                (0, 3, [3, 2]), (1, 0, [3, 0]), (0, 0, [0, 0]),
            ]:
                workers[idx].value = epoch
                self.assertEqual([int.from_bytes(x[:4], "little") for x in readers], expected)

    def test_slots_share_page_but_not_owner(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        tmp = folder.name
        with patch.dict(os.environ, {
            groups._PATH: str(Path(tmp) / "page"),
            "SGLANG_L3_QOS_LOCAL_RANKS": "8",
            "MAX_OUTSTANDING_WQE": "24",
        }):
            Path(os.environ[groups._PATH]).write_bytes(bytes(mmap.PAGESIZE))
            rank0 = groups.ReadGroup(8, lambda addr, size: addr)
            rank7 = groups.ReadGroup(15, lambda addr, size: addr)
            for r in (rank0, rank7):
                self.addCleanup(r.file.close)
                self.addCleanup(r.mapping.close)
            self.assertEqual(rank7.host_address, rank7.device_address)
            ctypes.c_uint32.from_address(rank7.device_address).value = 1
            self.assertEqual(rank0.mapping[7 * 64], 1)
            self.assertEqual(rank0.mapping[0], 0)
            engine = Mock()
            rank0.attach(engine, ["a", "b"])
            engine.configure_l3_read_group.assert_called_once_with(
                rank0.file.fileno(), 8, 24, ["a", "b"]
            )
            with self.assertRaises(RuntimeError):
                rank7.attach(object(), ["a"])

    def test_host_alias_and_gpu_alias_are_distinct(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        file = Path(folder.name) / "page"
        file.write_bytes(bytes(mmap.PAGESIZE))
        with patch.dict(os.environ, {groups._PATH: str(file),
                                     "SGLANG_L3_QOS_LOCAL_RANKS": "8"}):
            r = groups.ReadGroup(11, lambda addr, size: addr + 4096)
        self.addCleanup(r.file.close)
        self.addCleanup(r.mapping.close)
        base = ctypes.addressof(ctypes.c_uint32.from_buffer(r.mapping))
        self.assertEqual(r.host_address, base + 3 * 64)
        self.assertEqual(r.device_address, r.host_address + 4096)

    def test_bad_config(self):
        with patch.dict(os.environ, {"SGLANG_L3_QOS_LOCAL_RANKS": "8"}):
            for value in ("0", "-1", "65536", "oops"):
                with patch.dict(os.environ, {"MAX_OUTSTANDING_WQE": value}):
                    with self.assertRaises(ValueError):
                        groups.ReadGroup(0, None)
            with self.assertRaises(ValueError):
                with groups.launch_group(NS(tp_size=8, nnodes=2, pp_size=1)):
                    self.fail("incomplete membership")

    def test_native_local_binding_does_not_touch_read_slot(self):
        fn = methods(ROOT / "jit_kernel/hicache_qos.py", ["data_window_args"])
        sig = NS(_read_armed=False, _read_epoch=0, _address=101,
                 read_group=NS(device_address=202))
        self.assertEqual(fn.data_window_args(sig, local_only=True), (101, 0, 1))
        self.assertEqual(sig._read_epoch, 0)
        self.assertEqual(fn.data_window_args(sig), (101, 202, 1))

    def test_early_arm_duplicate_marker_and_error_cleanup(self):
        writes = []
        cuda = NS(device=lambda dev: contextlib.nullcontext())
        impl = methods(ROOT / "jit_kernel/hicache_qos.py",
                       ["arm_reads", "release_reads", "write"], torch=NS(cuda=cuda))
        cls = type("Signal", (), vars(impl))
        sig = cls()
        sig._marker = NS(
            write_read_group=lambda _, addr, val: writes.append(("rdma", val)),
            write=lambda _, addr, val: writes.append(("local", val)),
        )
        sig._anchor = sig._address = sig.device = 0
        sig._read_epoch = 0
        sig._read_armed = False
        sig.read_group = NS(device_address=42)
        with patch.object(qos, "registered_signal", return_value=sig):
            with qos.prefill_forward_scope(0):
                sig.arm_reads()
                with qos.communication_window(sig):
                    writes.append(("ep", True))
            with self.assertRaisesRegex(RuntimeError, "hook"):
                with qos.prefill_forward_scope(0):
                    sig.arm_reads()
                    raise RuntimeError("hook")
        self.assertEqual(writes, [
            ("rdma", 1), ("local", True), ("ep", True), ("local", False),
            ("rdma", 0), ("rdma", 2), ("rdma", 0),
        ])


if __name__ == "__main__":
    unittest.main()
