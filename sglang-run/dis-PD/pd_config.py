"""Private ports and explicit PD-only settings for the four-host Default pilot."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from urllib.request import build_opener, ProxyHandler, Request

from pd_workload import require, encoded, digest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TOPOLOGY = "pd-disagg-p238-88_d16-143_l3-16-143"
IP = {"238": "29.209.115.238", "88": "29.209.114.88",
      "16": "29.209.104.16", "143": "29.209.105.143"}
WORKERS = {"238": ("prefill", 0), "88": ("prefill", 1),
           "16": ("decode", 0), "143": ("decode", 1)}
HEAD = {"prefill": IP["238"], "decode": IP["16"]}
PORT = {"prefill": 31000, "decode": 31001}
BOOT, DIST, ROUTER_PORT = 8999, 5100, 8100
MASTER_PORT, METRICS_PORT, STORE_PORT, SEG_PORT = 51051, 19103, 18180, 12445
MASTER = f"{IP['16']}:{MASTER_PORT}"
STORES = ("16", "143")
METRICS = f"http://{IP['16']}:{METRICS_PORT}/metrics"
ROUTER = f"http://127.0.0.1:{ROUTER_PORT}"
API = {role: f"http://{host}:{PORT[role]}" for role, host in HEAD.items()}
GIB = 1024**3
STORE_BYTES = int(os.getenv("PD_STORE_GIB", "256")) * GIB
require(STORE_BYTES > 0, "invalid PD_STORE_GIB")
IB = os.getenv("PD_IB", "mlx5_bond_1")
AFFINITY = os.getenv("PD_GPU_AFFINITY", "0") == "1"
HCAS = tuple(f"mlx5_bond_{n}" for n in range(1, 9))
# Local CUDA IDs, not global TP ranks. pd_ctl checks each host against topo -m.
GPU_HCAS = {str(g): f"mlx5_bond_{n}" for g, n in enumerate((1, 4, 3, 2, 7, 6, 8, 5))}
WORKER_IB = json.dumps(GPU_HCAS, separators=(",", ":")) if AFFINITY else IB
STORE_IB = ",".join(HCAS) if AFFINITY else IB


def check_pix(table):
    # Some nvidia-smi versions underline the headers even when piped.
    table = re.sub(r"\x1b\[[0-9;]*m", "", table)
    lines = [line.split() for line in table.splitlines() if line.strip()]
    head = next((row for row in lines if row[0] == "GPU0" and "NIC0" in row), [])
    mapping = {row[1]: row[0][:-1] for row in lines
               if len(row) == 2 and re.fullmatch(r"NIC[0-9]+:", row[0])}
    require(head and all(mapping.get(n) in head for n in HCAS), "missing RDMA bond topology")
    measured = {}
    for row in lines:
        if not re.fullmatch(r"GPU[0-7]", row[0]) or row == head:
            continue
        nearby = [h for h in HCAS if row[1+head.index(mapping[h])] == "PIX"]
        require(len(nearby)==1, f"{row[0]} must have exactly one PIX bond: {nearby}")
        measured[row[0][3:]] = nearby[0]
    require(measured == GPU_HCAS, f"unexpected GPU to NIC topology: {measured}")
    return measured
MODEL = os.getenv("PD_MODEL", "/data/models/GLM-5-FP8")
ARCH = os.getenv("PD_ARCH", "GlmMoeDsaForCausalLM")
RATIO = float(os.getenv("PD_RATIO", "2"))
NUMA = os.getenv("PD_NUMA_V2", "0")
MEM = {"prefill": float(os.getenv("PD_P_MEM", "0.75")),
       "decode": float(os.getenv("PD_D_MEM", "0.85"))}
require(1 <= RATIO <= 16 and NUMA in ("0", "1") and all(0 < v < 1 for v in MEM.values()),
        "invalid PD cache configuration")
ROOT = Path(os.getenv("PD_RESULTS", "/vllm-workspace/qos-results")) / TOPOLOGY
VENV = Path(os.getenv("PD_VENV", "/vllm-workspace/.sglang_venv"))
KV = os.getenv("PD_KV_DTYPE", "fp8_e4m3")
ARM = os.getenv("PD_ARM", "default")
require(ARM in ("default", "bounded", "full"), "invalid PD_ARM")
FULL = ARM == "full"
MAIN = os.getenv("PD_MAIN", "0") == "1"
TRACE = os.getenv("PD_MAIN_TRACE", "0") == "1"
PROBE = os.getenv("PD_STEP_PROBE", "0") == "1"
P_TRACE = PROBE and os.getenv("PD_PREFILL_TRACE", "1") == "1"
require(not PROBE or (MAIN and ARM in ("bounded", "full") and not TRACE),
        "step probe requires main bounded/full without nsys")
require(not TRACE or MAIN, "PD_MAIN_TRACE requires PD_MAIN=1")
require(not MAIN or PROBE or ARM in ("default", "full"), "PD_MAIN compares native default with full")
BOUNDED = ARM != "default"
PREFIX = os.getenv("PD_PREFIX_MODE", "off")
PREFIX_PAGES = int(os.getenv("PD_PREFIX_PAGES", "64"))
MAX_BLOCK_US = int(os.getenv("PD_MAX_BLOCK_US", "50000"))
CACHE_POLICY = os.getenv("PD_CACHE_POLICY", "off")
require(PREFIX in ("off", "early", "selective") and 1 <= PREFIX_PAGES <= 4096
        and 1 <= MAX_BLOCK_US <= 1000000 and (PREFIX == "off" or BOUNDED),
        "invalid PD prefix policy or baseline")
require(CACHE_POLICY in ("off", "l3", "h2d", "both")
        and (CACHE_POLICY == "off" or PREFIX == "selective"),
        "adaptive cache requires selective PD")
READ_LIMIT = int(os.getenv("PD_READ_WQE", "16")) if BOUNDED else 0
WRITE_LIMIT = int(os.getenv("PD_WRITE_WQE", "16")) if BOUNDED else 0
GID = int(os.getenv("PD_SIGNAL_GID", "3"))
require(not BOUNDED or (1 <= READ_LIMIT <= 65535 and 1 <= WRITE_LIMIT <= 65535
                        and 0 <= GID <= 255), "invalid PD signaling settings")
LIB_ROOTS = os.getenv("PD_PYTHON_ROOTS", "")
LIB_DIRS = os.getenv("PD_LIBRARY_DIRS", "")
MASTER_BIN = os.getenv("PD_MASTER_BIN", "/usr/local/bin/mooncake_master")
require(PurePosixPath(MASTER_BIN).is_absolute(), "PD_MASTER_BIN must be an absolute Linux path")


def store_agents():
    targets = [s.strip() for s in os.getenv("PD_STORE_AGENTS", "").split(",") if s.strip()]
    require(len(targets) == len(STORES), "set PD_STORE_AGENTS from both fresh handshake logs")
    for node, endpoint in zip(STORES, targets):
        ip, sep, port = endpoint.rpartition(":")
        require(ip == IP[node] and sep and port.isdigit() and 0 < int(port) < 65536
                and int(port) not in (MASTER_PORT, METRICS_PORT, STORE_PORT, SEG_PORT),
                "expected TransferEngine agent for Store "+node)
    return targets


def storage_config():
    if not BOUNDED:
        return L3
    return dict(L3, rdma_qos_targets=store_agents(), rdma_qos_direction="all" if FULL else "read",
                rdma_qos_local_dev="cpu:0", rdma_qos_remote_dev="*" if AFFINITY else "cpu:1",
                l3_read_pause_slots=1, l3_read_wqe_limit=READ_LIMIT)
L3 = dict(master_server_address=MASTER, master_metrics_port=METRICS_PORT,
          device_name=WORKER_IB, metadata_server="P2PHANDSHAKE", protocol="rdma",
          global_segment_size=0, check_server=True)
SETTINGS = dict(topology=TOPOLOGY, api=API, store_bytes=STORE_BYTES, storage=L3,
                model=MODEL, arch=ARCH, dtype=KV, ratio=RATIO, numa=NUMA, mem=MEM)
SETTINGS.update(read_limit=READ_LIMIT, write_limit=WRITE_LIMIT, signal_gid=GID,
                python_roots=LIB_ROOTS, library_dirs=LIB_DIRS, master_bin=MASTER_BIN)
if MAIN:
    require(ARCH == "GlmMoeDsaForCausalLM", "PD_MAIN requires GLM-5")
    require(not BOUNDED or (READ_LIMIT == WRITE_LIMIT and READ_LIMIT in ((16, 24) if PROBE else (16,))), "PD_MAIN needs matching READ/WRITE limits (16 or 24 for probes, otherwise 16)")
    SETTINGS.update(experiment="glm64k-burst/v1", trace=TRACE, stream_interval=1)
if PROBE:
    SETTINGS.update(step_probe=True, prefill_trace=P_TRACE)
if PREFIX != "off":
    SETTINGS.update(prefix_mode=PREFIX, prefix_pages=PREFIX_PAGES,
                    max_block_us=MAX_BLOCK_US, cache_policy=CACHE_POLICY,
                    pd_gate="no-progress-v2")
if AFFINITY:
    SETTINGS.update(gpu_hcas=GPU_HCAS, store_hcas=STORE_IB, match_peer_hca=True)
CONFIG_ID = digest([SETTINGS, ARM])
SCRIPT_ID = digest({f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in sorted(HERE.glob("pd_*.py"))})


def batch_id(value=None):
    value = value or os.getenv("PD_BATCH", "")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value),
            "set PD_BATCH to a new unique alphanumeric batch name")
    return value


def request(url, body=None, timeout=30):
    # Never send cluster requests via workstation proxy settings.
    req = Request(url, encoded(body) if body is not None else None,
                  headers={"Content-Type": "application/json"})
    return build_opener(ProxyHandler({})).open(req, timeout=timeout)


def get(url, body=None, timeout=30):
    with request(url, body, timeout) as response:
        return json.load(response)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
