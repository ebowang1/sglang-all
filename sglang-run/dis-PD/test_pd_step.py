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
