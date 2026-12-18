"""Node-local PD launcher. No remote shell, wildcard kill or shared PID files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import pd_config as c
from pd_workload import require


def fingerprint():
    root = c.REPO / "python/sglang"
    require((root / "srt/server_args.py").is_file(), "not an SGLang checkout")
    h = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.suffix in {".py", ".h", ".hpp", ".cu", ".cuh", ".cpp", ".cc", ".c", ".inl"} and path.is_file():
            h.update(path.relative_to(root).as_posix().encode() + b"\0")
            h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def components(node):
    return (["master"] if node == "16" else []) + (["store"] if node in c.STORES else []) + [
        c.WORKERS[node][0]] + (["router"] if node == "238" else [])


def plan(node, part, batch, build="DRY_RUN", model_hash="DRY_RUN", native="DRY_RUN"):
    require(part in components(node), f"{part} does not belong to {node}")
    py = str(c.VENV / "bin/python")
    tag = {"qos_build": build, "pd_batch": batch, "pd_config": c.CONFIG_ID,
           "pd_scripts": c.SCRIPT_ID, "pd_model": model_hash}
    if c.BOUNDED or c.MAIN:
        tag["pd_native"] = native
    env = {"PD_BATCH": batch, "PD_COMPONENT": part, "PYTHONDONTWRITEBYTECODE": "1"}
    if part == "master":
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (c.LIB_DIRS, "/usr/local/lib")))
        return env, [c.MASTER_BIN, f"--rpc_port={c.MASTER_PORT}",
                     f"--metrics_port={c.METRICS_PORT}", "--default_kv_lease_ttl=600000",
                     "--default_kv_soft_pin_ttl=3600000", "--enable_http_metadata_server=false",
                     "--enable_metric_reporting=false", "--logtostderr=true"]
    if part == "store":
        site = c.VENV / "lib/python3.12/site-packages"
        env.update(MOONCAKE_LOCAL_HOSTNAME=f"{c.IP[node]}:{c.SEG_PORT}",
                   MOONCAKE_TE_META_DATA_SERVER="P2PHANDSHAKE", MOONCAKE_PROTOCOL="rdma",
                   MOONCAKE_DEVICE=c.STORE_IB, MOONCAKE_MASTER=c.MASTER,
                   MOONCAKE_GLOBAL_SEGMENT_SIZE=str(c.STORE_BYTES), MOONCAKE_LOCAL_BUFFER_SIZE="0",
                   LD_LIBRARY_PATH=os.pathsep.join(filter(None, (
                       c.LIB_DIRS, "/usr/local/lib", str(site / "mooncake"),
                       str(site / "mooncake_transfer_engine.libs")))))
        if c.LIB_ROOTS:
            env["PYTHONPATH"] = c.LIB_ROOTS
        return env, [py, "-m", "mooncake.mooncake_store_service", "--port", str(c.STORE_PORT),
                     "--max-wait-time", "60"]
    if part == "router":
        return env, [py, str(c.HERE / "pd_router.py"), "--serve", batch]
    rank = c.WORKERS[node][1]
    devices = list(c.HCAS)
    if c.AFFINITY:
        # Ask Mooncake to prefer the same named peer HCA for the host Store.
        # Each worker still creates just one local RDMA context.
        env.update(SGLANG_PD_GPU_HCAS=c.WORKER_IB, MC_ENABLE_DEST_DEVICE_AFFINITY="1")
    env.update(PYTHONPATH=os.pathsep.join(filter(None, (str(c.REPO / "python"), c.LIB_ROOTS))),
               LD_PRELOAD="/usr/local/nvshmem/lib/libnvshmem_host.so.3",
               # Only bond1 routes TCP bootstrap between these hosts. The other
               # bonds are RoCE data paths and must not be auto-selected here.
               NCCL_SOCKET_IFNAME="=bond1", GLOO_SOCKET_IFNAME="bond1",
               NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME="bond1",
               NVSHMEM_ENABLE_NIC_PE_MAPPING="0", NVSHMEM_HCA_LIST=",".join(d+":1" for d in devices),
               NCCL_IB_HCA=",".join(devices), NVSHMEM_IB_GID_INDEX="3", NCCL_IB_GID_INDEX="3",
               SGLANG_NUMA_BIND_V2=c.NUMA, MC_LOG_RDMA_READ_TIMING="0",
               SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT="600",
               SGLANG_DISAGGREGATION_WAITING_TIMEOUT="600")
    args = [py, "-m", "sglang.launch_server", "--model-path", c.MODEL, "--trust-remote-code",
            "--tp-size", "16", "--dp-size", "4", "--ep-size", "16", "--enable-dp-attention",
            "--moe-a2a-backend", "deepep", "--deepep-mode",
            "low_latency" if (c.BOUNDED or c.MAIN) and part == "decode" else "auto",
            "--attention-backend", "dsa",
            "--nnodes", "2", "--node-rank", str(rank),
            "--dist-init-addr", f"{c.HEAD[part]}:{c.DIST}", "--disaggregation-mode", part,
            "--disaggregation-transfer-backend", "mooncake", "--disaggregation-ib-device", c.WORKER_IB,
            "--disaggregation-bootstrap-port", str(c.BOOT), "--kv-cache-dtype", c.KV,
            "--page-size", "64", "--mem-fraction-static", str(c.MEM[part]),
            "--enable-metrics", "--enable-request-time-stats-logging", "--enable-cache-report",
            "--extra-metric-labels", json.dumps(tag, separators=(",", ":")),
            "--max-running-requests", "128", "--host", "0.0.0.0", "--port", str(c.PORT[part])]
    if c.LIB_DIRS:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (c.LIB_DIRS, os.getenv("LD_LIBRARY_PATH"))))
    if c.MAIN:
        args += ["--stream-interval", "1"]
        env.update(SGLANG_PD_MAIN="1", RDMAV_FORK_SAFE="1")
        if c.PROBE:
            env["SGLANG_PD_STEP_DIR"] = str(c.ROOT / batch / node)
            if c.P_TRACE and part == "prefill":
                env["SGLANG_PD_PREFILL_TRACE"] = "1"
        if c.TRACE:
            out = c.ROOT / batch / node
            env["SGLANG_PD_TIMELINE"] = "1"
            args = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none",
                    "--cpuctxsw=none", "--capture-range=cudaProfilerApi",
                    "--capture-range-end=stop", "--cuda-graph-trace=node",
                    "--output="+str(out/"measure"), *args]
    if c.BOUNDED:
        env.update(RDMAV_FORK_SAFE="1", PD_SIGNAL_GID=str(c.GID))
        args += ["--pd-write-wqe-limit", str(c.WRITE_LIMIT)]
        if c.FULL:
            args.append("--enable-pd-remote-signal")
        if part == "prefill":
            if c.PREFIX != "off":
                env.update(SGLANG_PD_PREFIX_MODE=c.PREFIX,
                           SGLANG_PD_PREFIX_PAGES=str(c.PREFIX_PAGES),
                           SGLANG_PD_MAX_BLOCK_US=str(c.MAX_BLOCK_US),
                           SGLANG_PD_CACHE_POLICY=c.CACHE_POLICY if c.FULL else "off")
            env.update(QOS_EP_WINDOW="early_read", SGLANG_L3_QOS_LOCAL_RANKS="1",
                       MAX_OUTSTANDING_WQE=str(c.READ_LIMIT))
            if c.FULL:
                args += ["--enable-prefill-ep-qos", "--enable-hicache-l3-rdma-qos",
                         "--enable-pd-rdma-qos"]
    if part == "prefill":
        env.update(SGLANG_HICACHE_MOONCAKE_REUSE_TE="1", SGLANG_HICACHE_PREFETCH_DIAG="1")
        args += ["--cuda-graph-backend-prefill", "disabled", "--chunked-prefill-size", "16384",
                 "--enable-hierarchical-cache", "--hicache-ratio", str(c.RATIO),
                 "--hicache-io-backend", "kernel", "--hicache-mem-layout", "page_first",
                 "--hicache-write-policy", "write_through", "--hicache-storage-backend", "mooncake",
                 "--hicache-storage-prefetch-policy", "wait_complete", "--mooncake-ib-device", c.WORKER_IB,
                 "--hicache-storage-backend-extra-config", json.dumps(c.storage_config(), separators=(",", ":"))]
    return env, args


def output(*args):
    return subprocess.check_output(args, text=True, timeout=20)


def local_check(node, part=None):
    import resource
    import socket
    with socket.socket() as s:
        s.bind((c.IP[node], 0))
    role = c.WORKERS[node][0]
    ports = {"master": [c.MASTER_PORT, c.METRICS_PORT], "store": [c.STORE_PORT, c.SEG_PORT],
             "router": [c.ROUTER_PORT], role: [c.PORT[role], c.DIST, c.BOOT]}
    wanted = {p for key in ([part] if part else components(node)) for p in ports[key]}
    # Also refuse to launch during the co-located experiment.
    wanted.update([30000, 30001, 5000, 8000, 8998, 50051, 9003, 18080, 12345])
    listening = {int(line.split()[3].rsplit(":", 1)[1])
                 for line in output("ss", "-H", "-ltn").splitlines()}
    require(not wanted & listening, f"occupied ports {sorted(wanted & listening)}")
    names = output("nvidia-smi", "--query-gpu=name", "--format=csv,noheader").splitlines()
    require(len(names) == 8 and all("H20" in n for n in names), "expected eight H20s")
    if part != "router":
        require(not output("nvidia-smi", "--query-compute-apps=pid",
                           "--format=csv,noheader,nounits").strip(), "GPU busy")
    if node == "16":
        require(os.access(c.MASTER_BIN, os.X_OK), f"missing master: {c.MASTER_BIN}")
    cfg = Path(c.MODEL) / "config.json"
    model = json.loads(cfg.read_text())
    require(c.ARCH in model["architectures"], "wrong model architecture")
    require((c.VENV / "bin/python").is_file(), "missing PD Python environment")
    require(Path("/usr/local/nvshmem/lib/libnvshmem_host.so.3").is_file(), "NVSHMEM missing")
    if c.AFFINITY:
        c.check_pix(output("nvidia-smi", "topo", "-m"))
    for card in (c.HCAS if c.AFFINITY else {c.IB, *c.HCAS}):
        state = Path("/sys/class/infiniband") / card / "ports/1/state"
        require(state.is_file() and "ACTIVE" in state.read_text(), f"IB port not active: {card}")
        if c.AFFINITY:
            gid = state.parent / "gids" / str(c.GID)
            require(gid.is_file() and int(gid.read_text().strip().replace(":", ""), 16),
                    f"missing GID on {card}")
            require((state.parent / "counters/port_xmit_data").is_file(), f"no counter for {card}")
    # Report the actual runtime extension, not just the Mooncake source version.
    probe = "import mooncake.engine as m; import json; paths = dict(engine=m.__file__); "
    if c.BOUNDED or c.MAIN:
        probe += ("from mooncake.engine import PdSignalLink, PdSignalPublisher; "
                  "getattr(m.TransferEngine, 'register_pd_write_target'); "
                  "getattr(m.TransferEngine, 'configure_l3_read_group'); "
                  "import torch, deep_ep_cpp as d, mooncake.store as store; "
                  "getattr(d, 'set_data_window'); "
                  "paths.update(deep=d.__file__, store=store.__file__); ")
    if c.PREFIX != "off":
        probe += ("from mooncake.engine import PdFlow, PdWriteTarget; "
                  "getattr(PdFlow, 'set_urgent_waiter'); "
                  "getattr(m.TransferEngine, 'set_pd_read_urgent'); ")
    probe_env = dict(os.environ, PYTHONPATH=c.LIB_ROOTS)
    probe_env["LD_PRELOAD"] = "/usr/local/nvshmem/lib/libnvshmem_host.so.3"
    if c.LIB_DIRS:
        probe_env["LD_LIBRARY_PATH"] = c.LIB_DIRS + ":" + probe_env.get("LD_LIBRARY_PATH", "")
    paths = json.loads(subprocess.check_output(
        [str(c.VENV / "bin/python"), "-B", "-c", probe + "print(json.dumps(paths))"],
        text=True, timeout=60, env=probe_env).strip().splitlines()[-1])
    if c.TRACE:
        output("nsys", "--version")
    hashes = {name: c.file_sha(Path(path)) for name, path in paths.items()}
    available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))) * 1024
    reserve = int(os.getenv("PD_HOST_RESERVE_GIB", "32")) * c.GIB
    need = c.STORE_BYTES if node in c.STORES and part in (None, "store", "master") else 0
    require(reserve > 0 and available >= need + reserve, "insufficient Host memory incl. reserve")
    if part not in ("router", "master"):
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    return dict(node=node, build=fingerprint(), model_config=c.file_sha(cfg),
                engine=paths["engine"], engine_sha256=hashes["engine"],
                libraries=paths, library_hashes=hashes, native=c.digest(hashes),
                context=model.get("max_position_embeddings"), free_bytes=available,
                memlock=resource.getrlimit(resource.RLIMIT_MEMLOCK), config=c.CONFIG_ID,
                scripts=c.SCRIPT_ID)


def identity(pid):
    # /proc/PID/stat field 22, independent of spaces in the process name.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return dict(pid=pid, pgid=int(fields[2]), started=fields[19],
                boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip())


def owned(state, batch, part):
    pid = state["pid"]
    require(type(pid) is int and pid > 1 and pid == state["pgid"], "invalid group")
    require(identity(pid) == state, "reused process or group")
    env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    require(f"PD_BATCH={batch}".encode() in env and f"PD_COMPONENT={part}".encode() in env,
            "process does not belong to this batch")


def start(node, part, batch, path):
    info = local_check(node, part)
    if part in c.API:
        from pd_preflight import master
        master("before-launch", drained=False)
    if part == "decode":
        # The Store on this host must be one we own, not a stale pool.
        owned(json.loads((path.parent / "store.pid").read_text()), batch, "store")
        if node == "16":
            owned(json.loads((path.parent / "master.pid").read_text()), batch, "master")
    extra, argv = plan(node, part, batch, info["build"], info["model_config"], info["native"])
    # Do not inherit either experiment's QoS, TC, cache, model or proxy overrides.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("MC_", "MOONCAKE_", "SGLANG_", "NVSHMEM_", "NCCL_",
                                "HICACHE_", "RDMA_QOS_", "NIC_", "QOS_EP_WINDOW", "MAX_OUTSTANDING_WQE"))
           and not k.lower().endswith("_proxy") and k not in ("LD_PRELOAD", "PYTHONPATH")}
    env.update(extra)
    env["SPT_NOENV"] = "1"  # setproctitle must preserve the batch ownership markers.
    env["PATH"] = str(c.VENV / "bin") + ":" + env["PATH"]
    path.parent.mkdir(parents=True, exist_ok=True)
    c.save(path.with_suffix(".plan.json"), dict(info=info, overrides=extra, argv=argv))
    with path.open("x") as handle, path.with_suffix(".log").open("xb") as log:
        proc = subprocess.Popen(argv, cwd=c.REPO, env=env, start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            state = identity(proc.pid)
            json.dump(state, handle)
            handle.flush()
            time.sleep(0.5)
            require(proc.poll() is None, "early exit, inspect log")
            owned(state, batch, part)
        except BaseException:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
            raise
    print("launched", part, proc.pid, path.with_suffix(".log"))


def stop(batch, part, path):
    state = json.loads(path.read_text())
    owned(state, batch, part)
    os.killpg(state["pgid"], signal.SIGTERM)
    for _ in range(60):
        time.sleep(0.5)
        try:
            os.killpg(state["pgid"], 0)
        except ProcessLookupError:
            print("stopped", part)
            return
    raise RuntimeError("group still present after TERM; inspect this batch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "preflight", "start", "status", "stop", "pool"])
    p.add_argument("node", choices=c.IP)
    p.add_argument("part", nargs="?", choices=["prefill", "decode", "router", "master", "store"])
    a = p.parse_args()
    if a.action == "plan":
        print(json.dumps({k: plan(a.node, k, "preview") for k in components(a.node)}, indent=2))
        return
    if a.action == "preflight":
        print(json.dumps(local_check(a.node), indent=2))
        return
    if a.action == "pool":
        from pd_preflight import master
        print(json.dumps(master("pool"), indent=2))
        return
    require(a.part in components(a.node), "wrong node/component")
    batch = c.batch_id()
    path = c.ROOT / batch / a.node / (a.part + ".pid")
    if a.action == "start":
        start(a.node, a.part, batch, path)
    elif a.action == "stop":
        stop(batch, a.part, path)
    else:
        state = json.loads(path.read_text())
        owned(state, batch, a.part)
        print("running", a.part, state["pid"], path.with_suffix(".log"))


if __name__ == "__main__":
    main()
