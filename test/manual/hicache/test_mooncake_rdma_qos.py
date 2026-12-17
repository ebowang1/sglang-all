"""Dependency-free tests for Mooncake shared-engine and Host registration QoS."""

import ast
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


_ROOT = Path(__file__).resolve().parents[3]
_MOONCAKE_PATH = (
    _ROOT
    / "python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py"
)


class FakeTensor:
    def data_ptr(self):
        return 1234

    def numel(self):
        return 8

    def element_size(self):
        return 4


class TestMooncakeRdmaQos(unittest.TestCase):
    def setUp(self):
        self.server_args = SimpleNamespace(enable_hicache_l3_rdma_qos=False)
        self.shared_device = None
        self.shared_engine = SimpleNamespace(
            get_ib_device=lambda: self.shared_device,
            get_session_id=lambda: "shared-host:1234",
            get_engine=lambda: "shared-engine",
        )
        self.created_stores = []
        self._load_module()

    def _load_module(self):
        created_stores = self.created_stores

        class FakeMooncakeDistributedStore:
            def __init__(self):
                self.setup_calls = []
                self.warmup_value = None
                created_stores.append(self)

            def setup(self, *args, **kwargs):
                self.setup_calls.append((args, kwargs))
                return 0

            def put(self, key, value):
                self.warmup_value = value
                return 0

            def is_exist(self, key):
                return 1

            def get(self, key):
                return self.warmup_value

        class FakeHiCacheStorage:
            def register_mem_pool_host(self, mem_pool_host):
                self.mem_pool_host = mem_pool_host

        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = FakeTensor
        fake_torch.dtype = object
        fake_torch.uint8 = object()

        mooncake = types.ModuleType("mooncake")
        mooncake_store = types.ModuleType("mooncake.store")
        mooncake_store.MooncakeDistributedStore = FakeMooncakeDistributedStore

        hicache_storage = types.ModuleType("sglang.srt.mem_cache.hicache_storage")
        hicache_storage.HiCacheStorage = FakeHiCacheStorage
        hicache_storage.HiCacheStorageConfig = object
        hicache_storage.HiCacheStorageExtraInfo = object
        hicache_storage.PoolHitPolicy = object
        hicache_storage.PoolName = SimpleNamespace(
            KV="kv",
            DRAFT="draft",
            MAMBA="mamba",
            INDEXER="indexer",
            DEEPSEEK_V4_C4="deepseek_v4_c4",
            DEEPSEEK_V4_C4_INDEXER="deepseek_v4_c4_indexer",
            DEEPSEEK_V4_C128="deepseek_v4_c128",
            DEEPSEEK_V4_C4_STATE="deepseek_v4_c4_state",
            DEEPSEEK_V4_C4_INDEXER_STATE="deepseek_v4_c4_indexer_state",
            DEEPSEEK_V4_C128_STATE="deepseek_v4_c128_state",
            SWA="swa",
        )
        hicache_storage.PoolTransfer = object
        hicache_storage.PoolTransferResult = object

        memory_pool_host = types.ModuleType("sglang.srt.mem_cache.memory_pool_host")
        memory_pool_host.HostKVCache = type("HostKVCache", (), {})
        memory_pool_host.HostTensorAllocator = type("HostTensorAllocator", (), {})
        memory_pool_host.MLATokenToKVPoolHost = type("MLATokenToKVPoolHost", (), {})

        environ = types.ModuleType("sglang.srt.environ")
        environ.envs = SimpleNamespace()
        metrics = types.ModuleType("sglang.srt.observability.metrics_collector")
        metrics.StorageMetrics = object
        server_args = types.ModuleType("sglang.srt.server_args")
        server_args.get_global_server_args = lambda: self.server_args
        parallel_state = types.ModuleType("sglang.srt.distributed.parallel_state")
        parallel_state.get_mooncake_transfer_engine = lambda: self.shared_engine
        l3_qos = types.ModuleType("sglang.srt.mem_cache.l3_rdma_qos")
        l3_qos.register_engine = lambda *args, **kwargs: setattr(
            self, "registered_engine", (args, kwargs)
        )

        l3_qos.register_limit_only = lambda *args: setattr(self, "limit_args", args)
        modules = {
            "torch": fake_torch,
            "requests": types.ModuleType("requests"),
            "mooncake": mooncake,
            "mooncake.store": mooncake_store,
            "sglang.srt.environ": environ,
            "sglang.srt.mem_cache.hicache_storage": hicache_storage,
            "sglang.srt.mem_cache.memory_pool_host": memory_pool_host,
            "sglang.srt.observability.metrics_collector": metrics,
            "sglang.srt.server_args": server_args,
            "sglang.srt.distributed.parallel_state": parallel_state,
            "sglang.srt.mem_cache.l3_rdma_qos": l3_qos,
        }
        self.module_patcher = patch.dict("sys.modules", modules)
        self.module_patcher.start()
        self.addCleanup(self.module_patcher.stop)

        module_name = "_mooncake_store_rdma_qos_test"
        spec = importlib.util.spec_from_file_location(module_name, _MOONCAKE_PATH)
        self.mc = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = self.mc
        spec.loader.exec_module(self.mc)

    def _make_store(self, device_name="", metadata_server="P2PHANDSHAKE", protocol="rdma", extra_config=None):
        config = self.mc.MooncakeStoreConfig(
            local_hostname="local-host",
            metadata_server=metadata_server,
            global_segment_size=1024,
            protocol=protocol,
            device_name=device_name,
            master_server_address="127.0.0.1:50051",
            master_metrics_port=9000,
            check_server=False,
            standalone_storage=False,
            client_server_address="127.0.0.1:50052",
        )
        storage_config = SimpleNamespace(
            extra_config=extra_config or {},
            tp_size=1,
            tp_rank=0,
            is_mla_model=False,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            enable_storage_metrics=False,
            should_split_heads=False,
        )
        with patch.object(self.mc.MooncakeStore, "_load_config", return_value=config):
            return self.mc.MooncakeStore(storage_config)

    def test_empty_device_and_none_shared_device_are_equivalent(self):
        self.server_args.enable_hicache_l3_rdma_qos = True
        for configured_device, shared_device in (("", None), (None, "")):
            with self.subTest(
                configured_device=configured_device, shared_device=shared_device
            ):
                self.shared_device = shared_device
                self._make_store(device_name=configured_device)
                args, _ = self.created_stores[-1].setup_calls[0]
                self.assertEqual(args[0], "shared-host:1234")
                self.assertEqual(args[7], "shared-engine")

    def test_non_p2p_or_non_rdma_does_not_reuse_shared_engine(self):
        self.shared_device = None
        for metadata_server, protocol in (
            ("P2PHANDSHAKE", "tcp"),
            ("http://metadata", "rdma"),
        ):
            with self.subTest(metadata_server=metadata_server, protocol=protocol):
                self._make_store(
                    metadata_server=metadata_server,
                    protocol=protocol,
                )
                args, _ = self.created_stores[-1].setup_calls[0]
                self.assertEqual(args[0], "local-host")
                self.assertIsNone(args[7])

    def test_common_read_budget_independent_of_pause(self):
        agents = ["store-a:1234", "store-b:1234"]
        extra = {"rdma_qos_targets": agents, "l3_read_wqe_limit": 16}
        self.shared_engine.gpu_id = 0
        self.shared_engine.engine = SimpleNamespace(
            l3_read_group_stats=lambda: {"max_outstanding_wqe": 16}
        )
        self._make_store(extra_config=extra)
        self.assertEqual(self.limit_args, (self.shared_engine, agents, 16))
        self.assertFalse(hasattr(self, "registered_engine"))
        del self.limit_args
        self.server_args.enable_hicache_l3_rdma_qos = True
        self._make_store(extra_config=extra)
        self.assertFalse(hasattr(self, "limit_args"))
        self.assertEqual(self.registered_engine[0][1], agents)
        self.shared_engine.engine.l3_read_group_stats = lambda: {"max_outstanding_wqe": 24}
        for enabled in (False, True):
            self.server_args.enable_hicache_l3_rdma_qos = enabled
            with self.assertRaisesRegex(RuntimeError, "limit 16, got 24"):
                self._make_store(extra_config=extra)

    def test_wrong_slot_count_is_rejected_before_storage_setup(self):
        import os

        with patch.dict(os.environ, {"SGLANG_L3_QOS_LOCAL_RANKS": "8"}):
            with self.assertRaisesRegex(ValueError, "slot count"):
                self._make_store(extra_config={
                    "l3_read_wqe_limit": 16, "l3_read_pause_slots": 1,
                    "rdma_qos_targets": ["a:1", "b:2"],
                })
        self.assertFalse(self.created_stores[-1].setup_calls)

    def test_budget_without_shared_engine_fails_even_on_default(self):
        self.shared_engine = None
        with self.assertRaisesRegex(RuntimeError, "shared Mooncake transfer engine"):
            self._make_store(extra_config={"l3_read_wqe_limit": 16})

    def test_qos_rejects_missing_or_mismatched_shared_engine(self):
        self.server_args.enable_hicache_l3_rdma_qos = True
        self.shared_engine = None
        with self.assertRaisesRegex(RuntimeError, "shared Mooncake transfer engine"):
            self._make_store()
        self.assertEqual(self.created_stores[-1].setup_calls, [])

        self.shared_engine = SimpleNamespace(
            get_ib_device=lambda: "mlx5_1",
            get_session_id=lambda: "shared-host:1234",
            get_engine=lambda: "shared-engine",
        )
        with self.assertRaisesRegex(RuntimeError, "matching IB device"):
            self._make_store(device_name="mlx5_0")
        self.assertEqual(self.created_stores[-1].setup_calls, [])

    def test_qos_registers_shared_engine_after_store_warmup(self):
        self.server_args.enable_hicache_l3_rdma_qos = True
        targets = ["store-a:1234", "store-b:1234"]
        self._make_store(
            extra_config={
                "rdma_qos_targets": targets,
                "rdma_qos_local_dev": "cpu:0",
                "rdma_qos_remote_dev": "cpu:0",
            }
        )
        args, kwargs = self.registered_engine
        self.assertIs(args[0], self.shared_engine)
        self.assertEqual(args[1], targets)
        self.assertEqual(kwargs["local_dev"], "cpu:0")
        self.assertEqual(kwargs["remote_dev"], "cpu:0")
        self.assertEqual(kwargs["direction"], "read")

    def test_qos_forwards_all_direction(self):
        self.server_args.enable_hicache_l3_rdma_qos = True
        self._make_store(
            extra_config={
                "rdma_qos_targets": ["store-a:1234"],
                "rdma_qos_direction": "all",
            }
        )
        _, kwargs = self.registered_engine
        self.assertEqual(kwargs["direction"], "all")

    def test_host_buffer_registration_passes_explicit_cpu_location(self):
        base = self.mc.MooncakeBaseStore()

        class ModernStore:
            def __init__(self):
                self.calls = []

            def register_buffer(self, ptr, size, location):
                self.calls.append((ptr, size, location))
                return 0

        base.store = ModernStore()
        base.register_buffer(FakeTensor())
        self.assertEqual(base.store.calls, [(1234, 32, "cpu:0")])

    def test_non_qos_can_fall_back_to_legacy_two_argument_registration(self):
        base = self.mc.MooncakeBaseStore()

        class LegacyStore:
            def __init__(self):
                self.calls = []

            def register_buffer(self, *args):
                self.calls.append(args)
                if len(args) == 3:
                    raise TypeError("legacy API takes two arguments")
                return 0

        base.store = LegacyStore()
        base.register_buffer(FakeTensor())
        self.assertEqual(
            base.store.calls,
            [(1234, 32, "cpu:0"), (1234, 32)],
        )

    def test_qos_does_not_fall_back_to_legacy_two_argument_registration(self):
        self.server_args.enable_hicache_l3_rdma_qos = True
        base = self.mc.MooncakeBaseStore()

        class LegacyStore:
            def __init__(self):
                self.calls = []

            def register_buffer(self, *args):
                self.calls.append(args)
                raise TypeError("legacy API takes two arguments")

        base.store = LegacyStore()
        with self.assertRaisesRegex(RuntimeError, "location"):
            base.register_buffer(FakeTensor())
        self.assertEqual(base.store.calls, [(1234, 32, "cpu:0")])


class TestL3RdmaWatcherLifecycle(unittest.TestCase):
    def setUp(self):
        class FakeEngine:
            def __init__(self):
                self.active = False
                self.register_calls = []
                self.unregister_calls = 0

            def register_pause_rules(self, *args):
                self.register_calls.append(args)
                self.active = True
                return 0

            def unregister_pause_signal(self):
                self.unregister_calls += 1
                self.active = False
                return 0

            def pause_watcher_errors(self):
                return 0

        self.FakeEngine = FakeEngine
        self.prefill_qos = types.ModuleType(
            "sglang.srt.mem_cache.prefill_ep_qos"
        )
        self.prefill_qos.registered_signal = lambda gpu_id: SimpleNamespace(
            host_address=1000 + gpu_id
        )
        self.module_patcher = patch.dict(
            "sys.modules",
            {"sglang.srt.mem_cache.prefill_ep_qos": self.prefill_qos},
        )
        self.module_patcher.start()
        self.addCleanup(self.module_patcher.stop)

        module_name = "_l3_rdma_qos_lifecycle_test"
        spec = importlib.util.spec_from_file_location(
            module_name, _ROOT / "python/sglang/srt/mem_cache/l3_rdma_qos.py"
        )
        self.l3 = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = self.l3
        spec.loader.exec_module(self.l3)
        self.addCleanup(self.l3._unregister_all)

    def _shared_engine(self, engine):
        return SimpleNamespace(gpu_id=0, engine=engine)

    def test_early_watcher_reads_own_host_slot(self):
        import os

        engine = self.FakeEngine()
        group = SimpleNamespace(host_address=456, device_address=789)
        self.prefill_qos.registered_signal = lambda _: SimpleNamespace(
            host_address=123, read_group=group
        )
        shared = self._shared_engine(engine)
        rules = [("cpu:0", "store:1", "cpu:0", "read")]
        with patch.dict(os.environ, {"QOS_EP_WINDOW": "early_read"}):
            self.l3.register_engine_rules_for_owner(shared, "l3", rules)
            self.assertEqual(engine.register_calls, [(456, rules, 10)])
            with self.assertRaisesRegex(ValueError, "colocated"):
                self.l3.register_engine_rules_for_owner(shared, "pd", rules)
        self.assertEqual(len(engine.register_calls), 1)

    def test_limit_only_has_zero_slots_and_no_watcher(self):
        import mmap
        import os

        engine = self.FakeEngine()
        shared = self._shared_engine(engine)
        def configure(fd, count, limit, targets):
            self.assertEqual((count, limit, targets), (8, 16, ["a:1", "b:2"]))
            self.view = mmap.mmap(fd, mmap.PAGESIZE, access=mmap.ACCESS_READ)
            self.addCleanup(self.view.close)

        engine.configure_l3_read_group = configure
        engine.l3_read_group_stats = lambda: {"max_outstanding_wqe": 16}
        with patch.dict(os.environ, {"SGLANG_L3_QOS_LOCAL_RANKS": "8"}):
            self.l3.register_limit_only(shared, ["a:1", "b:2"], 16)
            self.assertEqual(self.view[:512], bytes(512))
            self.assertEqual(self.l3.read_group_snapshot()[0]["max_outstanding_wqe"], 16)
            self.assertFalse(engine.active)
            self.assertEqual(engine.register_calls, [])
            with self.assertRaises(ValueError):
                self.l3.register_limit_only(shared, [], 16)
            with self.assertRaises(ValueError):
                self.l3.register_limit_only(shared, ["a:1"], 0)

    def test_same_engine_reregistration_keeps_new_watcher_active(self):
        engine = self.FakeEngine()
        shared = self._shared_engine(engine)
        self.l3.register_engine(shared, ["store-a:1234"])
        self.l3.register_engine(shared, ["store-b:1234"])

        self.assertEqual(engine.unregister_calls, 0)
        self.assertTrue(engine.active)
        self.assertEqual(len(engine.register_calls), 2)
        self.assertEqual(
            engine.register_calls[-1][1],
            [("cpu:0", "store-b:1234", "cpu:0", "read")],
        )
        self.assertIs(self.l3._engines[0], shared)

    def test_replacing_engine_unregisters_only_the_old_watcher(self):
        old_engine = self.FakeEngine()
        new_engine = self.FakeEngine()
        self.l3.register_engine(self._shared_engine(old_engine), ["store-a:1234"])
        new_shared = self._shared_engine(new_engine)
        self.l3.register_engine(new_shared, ["store-b:1234"])

        self.assertEqual(old_engine.unregister_calls, 1)
        self.assertFalse(old_engine.active)
        self.assertEqual(new_engine.unregister_calls, 0)
        self.assertTrue(new_engine.active)
        self.assertIs(self.l3._engines[0], new_shared)

    def test_mixed_rules_keep_target_media_and_direction(self):
        engine = self.FakeEngine()
        rules = [
            ("cpu:0", "store-a:1234", "cpu:1", "all"),
            ("cuda:0", "decode-a:2345", "cuda:0", "write"),
        ]
        self.l3.register_engine_rules(self._shared_engine(engine), rules)

        self.assertEqual(engine.register_calls, [(1000, rules)])
        self.assertTrue(engine.active)

    def test_invalid_direction_is_rejected_before_registration(self):
        engine = self.FakeEngine()
        with self.assertRaisesRegex(ValueError, "read, write, or all"):
            self.l3.register_engine(
                self._shared_engine(engine),
                ["store-a:1234"],
                direction="invalid",
            )
        self.assertEqual(engine.register_calls, [])

    def test_l3_and_pd_rule_groups_merge_and_clear(self):
        engine = self.FakeEngine()
        shared = self._shared_engine(engine)
        self.l3.register_engine(shared, ["store-a:1234"])
        self.l3.register_engine_rules_for_owner(
            shared,
            "pd",
            [("cuda:0", "decode-a:2345", "cuda:0", "write")],
        )
        self.assertEqual(
            engine.register_calls[-1][1],
            [
                ("cpu:0", "store-a:1234", "cpu:0", "read"),
                ("cuda:0", "decode-a:2345", "cuda:0", "write"),
            ],
        )

        self.l3.register_engine_rules_for_owner(shared, "pd", [])
        self.assertEqual(
            engine.register_calls[-1][1],
            [("cpu:0", "store-a:1234", "cpu:0", "read")],
        )
        self.l3.register_engine_rules_for_owner(shared, "l3", [])
        self.assertEqual(engine.unregister_calls, 1)
        self.assertNotIn(0, self.l3._engines)

    def _load_pd_module(self):
        module_name = "_pd_rdma_qos_test"
        spec = importlib.util.spec_from_file_location(
            module_name, _ROOT / "python/sglang/srt/mem_cache/pd_rdma_qos.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        with patch.dict(
            "sys.modules",
            {
                "sglang": types.ModuleType("sglang"),
                "sglang.srt": types.ModuleType("sglang.srt"),
                "sglang.srt.mem_cache": types.ModuleType("sglang.srt.mem_cache"),
                "sglang.srt.mem_cache.l3_rdma_qos": self.l3,
            },
        ):
            spec.loader.exec_module(module)
        return module

    def test_dynamic_pd_targets_accumulate_and_deduplicate(self):
        with patch.dict(
            "sys.modules",
            {"sglang.srt.mem_cache.l3_rdma_qos": self.l3},
        ):
            pd = self._load_pd_module()
            engine = self.FakeEngine()
            shared = self._shared_engine(engine)
            pd.register_target(shared, "decode-a:2345", "cuda:0")
            pd.register_target(shared, "decode-b:3456", "cpu:1")
            self.assertEqual(
                engine.register_calls[-1][1],
                [
                    ("cuda:0", "decode-a:2345", "cuda:0", "write"),
                    ("cuda:0", "decode-b:3456", "cpu:1", "write"),
                ],
            )
            call_count = len(engine.register_calls)
            pd.register_target(shared, "decode-a:2345", "cuda:0")
            self.assertEqual(len(engine.register_calls), call_count)
            pd.clear_targets(shared)
            self.assertEqual(engine.unregister_calls, 1)

    def test_pd_validate_config(self):
        pd = self._load_pd_module()
        pd.validate_config(SimpleNamespace(enable_pd_rdma_qos=False))
        args = SimpleNamespace(
            enable_pd_rdma_qos=True,
            device="cuda",
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            moe_a2a_backend="deepep",
            deepep_mode="auto",
            enable_pdmux=False,
            enable_two_batch_overlap=False,
            enable_single_batch_overlap=False,
            speculative_algorithm=None,
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(backend="disabled")
            ),
        )
        pd.validate_config(args)
        args.disaggregation_mode = "decode"
        with self.assertRaisesRegex(ValueError, "disaggregation-mode prefill"):
            pd.validate_config(args)

    def test_decode_registration_gpu_id_is_backward_compatible(self):
        tree = ast.parse(
            (_ROOT / "python/sglang/srt/disaggregation/mooncake/conn.py")
            .read_text(encoding="utf-8")
        )
        cls = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "KVArgsRegisterInfo"
        )
        method = next(
            node for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "from_zmq"
        )
        keyword = next(
            keyword
            for call in ast.walk(method)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "cls"
            for keyword in call.keywords
            if keyword.arg == "dst_gpu_id"
        )
        expression = ast.fix_missing_locations(ast.Expression(keyword.value))
        for msg, expected in (([b""] * 14, -1), ([b""] * 14 + [b"3"], 3)):
            actual = eval(compile(expression, "<decode-gpu-id>", "eval"), {"msg": msg})
            self.assertEqual(actual, expected)


class TestServerArgsDeclaration(unittest.TestCase):
    def test_l3_rdma_qos_field_and_cli_flag_are_declared_without_imports(self):
        tree = ast.parse(
            (_ROOT / "python/sglang/srt/server_args.py").read_text(encoding="utf-8")
        )
        server_args = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "ServerArgs"
        )
        fields = {
            node.target.id: node.value
            for node in server_args.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        }
        self.assertIs(fields["enable_hicache_l3_rdma_qos"].value, False)

        cli_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--enable-hicache-l3-rdma-qos"
        ]
        self.assertEqual(len(cli_calls), 1)
        actions = {
            keyword.arg: keyword.value.value
            for keyword in cli_calls[0].keywords
            if keyword.arg == "action" and isinstance(keyword.value, ast.Constant)
        }
        self.assertEqual(actions, {"action": "store_true"})
        self.assertIs(fields["enable_pd_rdma_qos"].value, False)
        pd_cli_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--enable-pd-rdma-qos"
        ]
        self.assertEqual(len(pd_cli_calls), 1)


class TestDpAttentionL3Window(unittest.TestCase):
    def test_l3_only_also_collects_global_pure_prefill_evidence(self):
        tree = ast.parse(
            (_ROOT / "python/sglang/srt/managers/scheduler_components/dp_attn.py")
            .read_text(encoding="utf-8")
        )
        sync_call = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "prepare_mlp_sync_batch_raw"
        )
        keyword = next(
            item for item in sync_call.keywords if item.arg == "enable_prefill_ep_qos"
        )
        expression = ast.fix_missing_locations(ast.Expression(keyword.value))
        for sm_enabled, l3_enabled, pd_enabled, expected in (
            (False, False, False, False),
            (True, False, False, True),
            (False, True, False, True),
            (True, True, False, True),
            (False, False, True, True),
            (True, False, True, True),
            (False, True, True, True),
            (True, True, True, True),
        ):
            with self.subTest(sm_enabled=sm_enabled, l3_enabled=l3_enabled, pd_enabled=pd_enabled):
                scope = {
                    "self": SimpleNamespace(
                        server_args=SimpleNamespace(
                            enable_prefill_ep_qos=sm_enabled,
                            enable_hicache_l3_rdma_qos=l3_enabled,
                            enable_pd_rdma_qos=pd_enabled,
                        )
                    )
                }
                actual = eval(compile(expression, "<dp-attn-qos>", "eval"), scope)
                self.assertIs(actual, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
