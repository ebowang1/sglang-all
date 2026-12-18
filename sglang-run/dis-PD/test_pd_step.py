"""Offline contracts for passive Decode timing with an actual 16/16 budget."""
import contextlib
import copy
import json
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import pd_config as c
import pd_step_test as step
from test_pd_core import pd


class TestStepPair(unittest.TestCase):
    def test_pix_table_uses_nic_legend(self):
        # GPU0's closest RDMA device is NIC34, not NIC0.
        lines=["GPU0 GPU1 GPU2 GPU3 GPU4 GPU5 GPU6 GPU7 NIC0 " +
               " ".join(f"NIC{34+i}" for i in range(8))+" CPU Affinity"]
        for i in range(8):
            distances=["PIX" if h==c.GPU_HCAS[str(i)] else "SYS" for h in c.HCAS]
            lines.append(f"GPU{i} "+"X "*9+" ".join(distances)+" 0-24")
        lines += [f"NIC{34+i}: {h}" for i,h in enumerate(c.HCAS)]
        table="\n".join(lines)
        self.assertEqual(c.check_pix(table),c.GPU_HCAS)
        self.assertEqual(c.check_pix("\t\033[4m" + table.replace("Affinity", "Affinity\033[0m")),
                         c.GPU_HCAS)
        for bad in (table.replace("PIX","SYS",1),table.replace("NIC34:", "NIC58:"),
                    table.replace("PIX SYS","PIX PIX",1)):
            with self.assertRaises(ValueError):
                c.check_pix(bad)

    def test_clock_only_has_no_publisher(self):
        events=[]
        probe=NS(init=lambda *args: None, tick=events.append)
        torch=NS(cuda=NS(device=lambda _:contextlib.nullcontext()))
        jit=NS(_marker_module=lambda:object())
        with patch.dict(sys.modules, {"torch":torch,"sglang.jit_kernel.hicache_qos":jit,
                                      "mooncake.engine":None}), \
             patch.multiple(pd,create=True,_PROBE=True,pd_probe=probe,_decode=None):
            window=pd.initialize_decode(0,NS(first_k_dense_replace=3,moe_layer_freq=1),remote=False)
            window.attention(2)
            window.attention(3)
            window.dispatch()
            window.complete()
            self.assertEqual(events,[10,11,17,18])
            self.assertFalse(hasattr(window,"publisher"))

    def test_layout_and_limits(self):
        def run(arm,args,**kw):
            env=dict(os.environ,PD_ARM=arm,PD_MAIN="1",PD_STEP_PROBE="1",PD_MAIN_TRACE="0",
                     PD_READ_WQE="16",PD_STORE_AGENTS="29.209.104.16:16888,29.209.105.143:16999")
            env.update(kw)
            return subprocess.run([sys.executable,"-X","utf8","-B",*args],cwd=c.HERE,env=env,
                                  text=True,capture_output=True)
        left=run("bounded",["pd_step_test.py"])
        right=run("full",["pd_step_test.py","--width-ms","0"])
        self.assertEqual(left.returncode,0,left.stderr)
        self.assertEqual(json.loads(left.stdout),json.loads(right.stdout))
        for arm in ("bounded", "full"):
            depths = dict(PD_READ_WQE="24", PD_WRITE_WQE="24")
            point = run(arm, ["pd_step_test.py", "--width-ms", "0"], **depths)
            self.assertEqual(point.returncode, 0, point.stderr)
            self.assertEqual(json.loads(point.stdout), json.loads(left.stdout))
            plan = run(arm, ["pd_ctl.py", "plan", "238"], **depths)
            env, args = json.loads(plan.stdout)["prefill"]
            self.assertEqual(args[args.index("--pd-write-wqe-limit")+1], "24")
            self.assertEqual(env["MAX_OUTSTANDING_WQE"], "24")
            self.assertEqual(json.loads(args[args.index(
                "--hicache-storage-backend-extra-config")+1])["l3_read_wqe_limit"], 24)
        self.assertNotEqual(run("bounded", ["pd_step_test.py"], PD_WRITE_WQE="24").returncode, 0)
        for arm in ("bounded","full"):
            for node,role in (("238","prefill"),("16","decode")):
                env,argv=json.loads(run(arm,["pd_ctl.py","plan",node]).stdout)[role]
                self.assertIn("SGLANG_PD_STEP_DIR",env)
                self.assertEqual(argv[argv.index("--pd-write-wqe-limit")+1],"16")
                self.assertEqual("--enable-pd-remote-signal" in argv,arm=="full")
                if role=="prefill":
                    self.assertEqual("--enable-prefill-ep-qos" in argv,arm=="full")
                    storage=json.loads(argv[argv.index("--hicache-storage-backend-extra-config")+1])
                    self.assertEqual(storage["l3_read_wqe_limit"],16)
        for arm in ("bounded","full"):
            for node, role in (("238","prefill"),("88","prefill"),("16","decode"),("143","decode")):
                plan=json.loads(run(arm,["pd_ctl.py","plan",node],PD_GPU_AFFINITY="1").stdout)
                env,argv=plan[role]
                self.assertEqual(json.loads(env["SGLANG_PD_GPU_HCAS"]),c.GPU_HCAS)
                self.assertEqual(env["MC_ENABLE_DEST_DEVICE_AFFINITY"],"1")
                self.assertEqual(json.loads(argv[argv.index("--disaggregation-ib-device")+1]),c.GPU_HCAS)
                if role=="prefill":
                    store=json.loads(argv[argv.index("--hicache-storage-backend-extra-config")+1])
                    self.assertEqual(json.loads(store["device_name"]),c.GPU_HCAS)
                    self.assertEqual(store["rdma_qos_remote_dev"],"*")
                    self.assertEqual(store["l3_read_wqe_limit"],16)
                else:
                    self.assertEqual(plan["store"][0]["MOONCAKE_DEVICE"],",".join(c.HCAS))
        self.assertNotEqual(run("bounded",["pd_step_test.py","--width-ms","1"]).returncode,0)
        self.assertNotEqual(run("bounded",["pd_step_test.py"],PD_READ_WQE="12").returncode,0)

    def test_reject_wrong_evidence(self):
        left=dict(arm="bounded",batch="l",status="diagnostic_only",stage="complete",
                  settings={},workload={},width_ms=0,delay_ms=5100,pair_fingerprint="same",
                  wave=dict(passed=8),signal_evidence=dict(posted=4,local_blocks=0,remote_blocks=0),
                  **{r:dict(capacities=[1000]*4) for r in c.API})
        right=copy.deepcopy(dict(left,batch="r",arm="full"))
        step.pair(left,right)
        self.assertIn("paired_bounded_sha256",right)
        for k,v in [("width_ms",2000),("pair_fingerprint","other"),("batch","l")]:
            with self.assertRaises(ValueError):
                step.pair(left,dict(right,**{k:v}))


if __name__=="__main__":
    unittest.main()
