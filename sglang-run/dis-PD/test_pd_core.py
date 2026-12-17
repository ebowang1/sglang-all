"""CPU tests for the PD core. No remote service, weights, CUDA or verbs."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import pd_config as c
import pd_ctl as ctl
import pd_qos_pilot as pilot
import test_pd_p0 as fixtures

SRT = c.REPO / "python/sglang/srt"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, SRT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pd = load("pd_signal", "disaggregation/pd_signal.py")
l3 = load("l3", "mem_cache/l3_rdma_qos.py")


class Link:
    def __init__(self, device, gid, receiver):
        self.receiver = receiver
        self.other = None

    def descriptor(self):
        return [int(self.receiver)]

    def connect(self, values):
        assert values == [int(not self.receiver)]
        self.other = values


class Engine:
    def __init__(self):
        self.calls = []
        self.groups = []

    def register_pd_write_target(self, *args):
        self.calls.append(args)

    def register_pause_rules(self, *args):
        self.groups.append(args)
        return 0

    def unregister_pause_signal(self):
        pass


def make_links(role, remote=True):
    engine = NS(engine=Engine(), get_ib_device=lambda: "mlx5_bond_4")
    args = NS(enable_pd_remote_signal=remote, disaggregation_mode=role, pd_write_wqe_limit=16)
    return pd.SessionLinks(NS(engine=engine, server_args=args), Link, NS(publisher=set()))


class TestCore(unittest.TestCase):
    def test_register_and_repeated_offer(self):
        p = make_links("prefill")
        d = make_links("decode")
        offer, ready = d.offer(dict(rank_ip="p", rank_port=12), [128, 256])
        reg = NS(mooncake_session_id="d:10", dst_kv_ptrs=[4, 1024])
        response = p.accept(reg, offer)
        self.assertEqual(response, p.accept(reg, offer))
        self.assertFalse(ready.is_set())
        d.finish(response)
        d.finish(response)
        self.assertTrue(ready.is_set())
        self.assertEqual(len(d.window.publisher), 1)
        self.assertEqual(len(p.engine.calls), 1)
        self.assertEqual(p.engine.calls[0][:3], ("d:10", [(4,128), (1024,256)], 16))
        reg.dst_kv_ptrs[0] = 8
        with self.assertRaises(ValueError):
            p.accept(reg, offer)

    def test_session_isolation(self):
        p = make_links("prefill")
        for i in (1, 2):
            d = make_links("decode")
            msg, ready = d.offer(dict(rank_ip="p", rank_port=i), [1024])
            d.finish(p.accept(NS(mooncake_session_id=f"d:{i}", dst_kv_ptrs=[100]), msg))
            self.assertTrue(ready.is_set())
        self.assertNotEqual(p.engine.calls[0][-1], p.engine.calls[1][-1])

    def test_limit_only(self):
        p, d = make_links("prefill",False), make_links("decode",False)
        offer, ready = d.offer(dict(rank_ip="p", rank_port=1), [128])
        info = NS(mooncake_session_id="d:1", dst_kv_ptrs=[900])
        d.finish(p.accept(info, offer))
        self.assertTrue(ready.is_set())
        self.assertIsNone(p.engine.calls[0][-1])
        with self.assertRaises(ValueError):
            make_links("prefill").accept(info, offer)
        with self.assertRaises(ValueError):
            p.accept(info, None)

    def test_combined(self):
        writes = []
        w = pd.MergedWindow(writes.append, 3, 1)
        w.attention(1)
        self.assertFalse(writes)
        for _ in range(3):
            w.attention(3)
            w.dispatch()
            self.assertTrue(w.active)
            self.assertTrue(writes[-1])
            w.complete()
        self.assertEqual(writes, [True,False]*3)
        self.assertEqual(w.fallbacks, 0)

    def test_abort_and_padding(self):
        writes = []
        w = pd.MergedWindow(writes.append, 3, 1)
        with patch.object(pd,"_decode",w), self.assertRaises(RuntimeError):
            with pd.forward_guard():
                w.dispatch()
                w.attention(3)
        self.assertEqual((w.fallbacks, w.aborts), (1,1))
        self.assertEqual(writes, [True,False])

    def test_marker_placement(self):
        path = SRT / "layers/moe/token_dispatcher/deepep.py"
        klass = next(n for n in ast.parse(path.read_text(encoding="utf8")).body
                     if isinstance(n, ast.ClassDef) and n.name == "_DeepEPDispatcherImplLowLatency")
        functions = {n.name: ast.unparse(n) for n in klass.body if isinstance(n,ast.FunctionDef)}
        self.assertLess(functions["dispatch_a"].index("window.dispatch()"),
                        functions["dispatch_a"].index("self._dispatch_core("))
        self.assertNotIn("window.complete", functions["dispatch_b"] + functions["combine_a"])
        end = functions["combine_b"]
        self.assertGreater(end.index("window.complete()"),end.index("event.current_stream_wait()"))
        backend=(SRT/"layers/attention/dsa_backend.py").read_text(encoding="utf8")
        point=backend.index("self.pd_ep_window.attention(")
        self.assertLess(backend.index("self.hisparse_coordinator.swap_in_selected_pages"),point)
        self.assertLess(point,backend.index("self._forward_flashmla_sparse(",point))

    def test_early_read_with_put_and_pd(self):
        e = Engine()
        shared = NS(gpu_id=0, engine=e)
        group = NS(host_address=456, ranks=1, limit=16, attach=lambda eng, targets: None)
        fake=types.ModuleType("sglang.srt.mem_cache.prefill_ep_qos")
        fake.registered_signal=lambda _: NS(host_address=123,read_group=group)
        self.addCleanup(l3._unregister_all)
        with patch.dict(os.environ,QOS_EP_WINDOW="early_read"), patch.dict(sys.modules,{fake.__name__:fake}):
            l3.register_engine(shared,["storeA","storeB"],direction="all")
            pd_rules=[("cuda:0","D","cuda:1","write")]
            l3.register_engine_rules_for_owner(shared,"pd",pd_rules)
            addr, rules, poll = e.groups[-1]
            self.assertEqual((addr, poll), (456,10))
            self.assertEqual([r[-1] for r in rules],["all","all","write"])
            with self.assertRaises(ValueError):
                l3.register_engine_rules_for_owner(shared,"pd",[("cuda:0","storeA","cuda:1","write")])
            self.assertEqual(len(e.groups),2)
            l3.register_engine_rules_for_owner(shared,"pd",[])
            self.assertEqual(len(e.groups[-1][1]),2)

    def test_plans(self):
        for full in (False, True):
            with patch.multiple(c, FULL=full, BOUNDED=True, READ_LIMIT=16, WRITE_LIMIT=16), \
                    patch.dict(os.environ,PD_STORE_AGENTS="29.209.104.16:16666,29.209.105.143:16777"):
                for node,(role,_) in c.WORKERS.items():
                    env,args=ctl.plan(node,role,"example")
                    self.assertNotIn("--enable-pd-rdma-credit",args)
                    self.assertIn("--pd-write-wqe-limit",args)
                    self.assertEqual("--enable-pd-remote-signal" in args,full)
                    if role=="prefill":
                        self.assertEqual(env["QOS_EP_WINDOW"],"early_read")
                        storage=json.loads(args[args.index("--hicache-storage-backend-extra-config")+1])
                        self.assertEqual(storage["rdma_qos_direction"],"all" if full else "read")
                        self.assertEqual(storage["l3_read_wqe_limit"],16)
                        self.assertEqual("--enable-pd-rdma-qos" in args,full)
                    else:
                        self.assertNotIn("--enable-pd-rdma-qos",args)
                        self.assertIn("low_latency",args)

    def test_bad_agents(self):
        with patch.dict(os.environ,PD_STORE_AGENTS="29.209.104.16:51051,29.209.105.143:18180"):
            with self.assertRaises(ValueError):
                c.store_agents()

    def test_storage_uses_release_paths(self):
        with patch.multiple(c, MASTER_BIN="/release/bin/mooncake_master",
                            LIB_DIRS="/release/lib", LIB_ROOTS="/release/pkg"):
            env, cmd = ctl.plan("16", "master", "test")
            self.assertEqual(cmd[0], c.MASTER_BIN)
            self.assertEqual(env["LD_LIBRARY_PATH"].split(os.pathsep)[0], c.LIB_DIRS)
            for node in c.STORES:
                env, _ = ctl.plan(node, "store", "test")
                self.assertEqual(env["PYTHONPATH"], c.LIB_ROOTS)
                self.assertEqual(env["LD_LIBRARY_PATH"].split(os.pathsep)[0], c.LIB_DIRS)

    def test_missing_or_skipped_signal(self):
        def scores(value,skipped=0):
            return {"signals":{"prefill":[dict(posted=value,sessions=1,signaled=1,local_blocks=0,
                     remote_blocks=value,observations=value)],
                    "decode":[dict(registered=1,targets=1,attention_sites=1,
                                   marker=4*value,sent=value,skipped=skipped)]}}
        with patch.object(c,"FULL",True):
            report={"barriers":[scores(1),scores(2)]}
            pilot.verify_signals(report)
            self.assertTrue(report["signal_evidence"]["remote_effect_observed"])
            with self.assertRaises(ValueError):
                pilot.verify_signals({"barriers":[scores(1),scores(2,1)]})

    def test_validate_exclusive_arms(self):
        args = NS(enable_pd_remote_signal=True, pd_write_wqe_limit=16,
                  disaggregation_mode="decode", disaggregation_transfer_backend="mooncake",
                  device="cuda", enable_pd_rdma_credit=False, enable_hisparse=False,
                  enable_pdmux=False, enable_two_batch_overlap=False, enable_single_batch_overlap=False,
                  speculative_algorithm=None, pp_size=1, moe_a2a_backend="deepep",
                  attention_backend="dsa", deepep_mode="low_latency", enable_pd_rdma_qos=False,
                  enable_hierarchical_cache=False, enable_torch_compile=False)
        pd.validate_config(args)
        for key in ("enable_pd_rdma_credit", "enable_hisparse", "enable_pd_rdma_qos"):
            with patch.object(args, key, True), self.assertRaises(ValueError):
                pd.validate_config(args)
        with patch.object(args, "pd_write_wqe_limit", 0), self.assertRaises(ValueError):
            pd.validate_config(args)


class Paired(unittest.TestCase):
    setUp = fixtures.Loopback.setUp

    def test_bounded_and_full(self):
        original = self.f.info

        def info(role):
            raw = original(role)
            p = role == "prefill"
            for st in [raw] + raw["internal_states"]:
                st["extra_metric_labels"]["pd_native"] = "7" * 64
                st.update(enable_pd_remote_signal=c.FULL, pd_write_wqe_limit=16,
                          deepep_mode="auto" if p else "low_latency",
                          enable_prefill_ep_qos=p and c.FULL, enable_pd_rdma_qos=p and c.FULL,
                          enable_hicache_l3_rdma_qos=p and c.FULL)
                n = len(self.f.events[0])
                if p:
                    st.update(hicache_storage_backend_extra_config=c.storage_config(),
                        pd_read_group=[dict(peak_reserved=16,max_outstanding_wqe=16,
                                            watchdog_timeouts=0,watcher_errors=0)],
                        pd_watcher_errors=0, pd_signal=dict(limit=16,peak=16,posted=n+1,
                            outstanding=0,sessions=1,signaled=1,observations=n,
                            local_blocks=n,remote_blocks=n,self_errors=0,timeouts=0))
                else:
                    st["pd_signal"] = dict(targets=1,registered=1,marker=n*4,attention_sites=1,
                                           sent=n,errors=0,skipped=0,aborts=0,self_errors=0)
            return raw

        self.f.info = info
        with patch.dict(os.environ,PD_STORE_AGENTS="29.209.104.16:16888,29.209.105.143:16999"), \
                patch.multiple(c,BOUNDED=True,READ_LIMIT=16,WRITE_LIMIT=16):
            path = c.ROOT / c.batch_id() / "238"
            with patch.multiple(c,ARM="bounded",FULL=False):
                self.assertEqual(pilot.main(["--run","--input-len","65536"]),0)
                base = json.loads((path/"bounded.json").read_text())
            self.assertEqual(base["status"],"passed")
            # Different cold batch, same workload and native libraries.
            base["batch"] = "baseline"
            ref = path/"reference.json"
            ref.write_text(json.dumps(base))
            self.f.events = [[] for _ in range(4)]
            self.f.puts = 0
            with patch.multiple(c,ARM="full",FULL=True):
                rc = pilot.main(["--run","--input-len","65536","--paired-bounded",str(ref)])
            result = json.loads((path/"full.json").read_text())
            self.assertEqual(rc,0,result.get("failure_reason"))
            self.assertEqual(result["pair_fingerprint"], base["pair_fingerprint"])
            self.assertTrue(result["signal_evidence"]["remote_effect_observed"])
            self.assertEqual(self.f.flushes, ["prefill","prefill"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
