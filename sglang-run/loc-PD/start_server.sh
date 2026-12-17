#!/usr/bin/env bash
# GLM-5 双机共置：bash start_server.sh <node_rank>，不会终止其他服务。
# 配对实验（前台运行）：HEAD_ADDR=29.209.115.238 bash start_server.sh <node_rank> default|uniq
# PRINT_ONLY=1 只检查计算参数，不启动服务或探测 GPU。
set -euo pipefail

fail() { printf '[start] %s\n' "$*" >&2; exit 2; }
NODE_RANK="${1:?usage: bash start_server.sh 0|1 [default|static|uniq|hnd|rdma|both]}"
[[ $# -le 2 && "$NODE_RANK" =~ ^[01]$ ]] || fail 'expected node-rank 0 or 1 and optional experiment arm'
arm="${2:-}"
case "$arm" in ''|default|static|uniq|hnd|rdma|both) ;; *) fail 'arm must be default, static, uniq, hnd, rdma or both';; esac
export QOS_EP_WINDOW="${QOS_EP_WINDOW:-outer}"
case "$QOS_EP_WINDOW" in
    outer|data|early_read) ;;
    *) fail 'QOS_EP_WINDOW must be outer, data or early_read' ;;
esac
cache_source="${CACHE_SOURCE:-host}"
case "$cache_source" in host|storage) ;; *) fail 'CACHE_SOURCE must be host or storage';; esac
if [[ "$arm" == rdma || "$arm" == both || "$arm" == static ]]; then
    [[ "$cache_source" == storage ]] || fail "$arm requires CACHE_SOURCE=storage"
fi
if [[ "$arm" == static ]]; then
    : "${NCCL_IB_TC:?static requires NCCL_IB_TC}"
    : "${NVSHMEM_IB_TRAFFIC_CLASS:?static requires NVSHMEM_IB_TRAFFIC_CLASS}"
    : "${MC_IB_TC:?static requires MC_IB_TC}"
    for tc_value in "$NCCL_IB_TC" "$NVSHMEM_IB_TRAFFIC_CLASS" "$MC_IB_TC"; do
        [[ "$tc_value" =~ ^[0-9]+$ && "$tc_value" -le 255 ]] || fail 'static TC values must be integers in [0,255]'
    done
fi
[[ -z "$arm" || -n "${HEAD_ADDR:-}" ]] || fail 'set HEAD_ADDR explicitly and identically on both pilot nodes'
HEAD_ADDR="${HEAD_ADDR:-29.209.104.16}"
MODEL="${MODEL:-/data/models/GLM-5-FP8}"
PORT="${PORT:-30000}"; DIST_PORT="${DIST_PORT:-5000}"
MEM_FRACTION="${MEM_FRACTION:-0.60}"; HICACHE_RATIO="${HICACHE_RATIO:-2}"
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)

server_args=(
    --model-path "$MODEL" --trust-remote-code
    --tp 16 --dp 4 --enable-dp-attention --ep-size 16 --moe-a2a-backend deepep
    --attention-backend dsa --nnodes 2 --node-rank "$NODE_RANK"
    --dist-init-addr "$HEAD_ADDR:$DIST_PORT"
    --enable-hierarchical-cache --hicache-ratio "$HICACHE_RATIO" --hicache-io-backend kernel
    --page-size 64 --mem-fraction-static "$MEM_FRACTION" --chunked-prefill-size 16384
    --enable-metrics --enable-cache-report --enable-request-time-stats-logging
    --max-running-requests 128 --host 0.0.0.0 --port "$PORT"
)
if [[ -n "${PREFILL_MAX_REQUESTS:-}" ]]; then
    [[ "$PREFILL_MAX_REQUESTS" =~ ^[1-9][0-9]*$ ]] || fail 'PREFILL_MAX_REQUESTS must be positive'
    server_args+=(--prefill-max-requests "$PREFILL_MAX_REQUESTS")
fi
if [[ -n "$arm" ]]; then
    server_args+=(--deepep-mode auto --cuda-graph-backend-prefill disabled
                  --hicache-mem-layout layer_first --hicache-write-policy write_through)
    case "$arm" in
        uniq) server_args+=(--enable-prefill-ep-qos);;
        rdma) server_args+=(--enable-hicache-l3-rdma-qos);;
        both) server_args+=(--enable-prefill-ep-qos --enable-hicache-l3-rdma-qos);;
        hnd)  server_args+=(--hicache-nic-h2d
                            --hicache-nic-num-qps "${NIC_QPS:-64}"
                            --hicache-nic-qp-depth "${NIC_QP_DEPTH:-64}"
                            --hicache-nic-max-fetch "${NIC_MAX_FETCH:-8192}"
                            --hicache-nic-traffic-class "${NIC_TRAFFIC_CLASS:-160}")
              # Per-GPU NIC selection is the default (mlx5_bond_<gpu+1>); a single
              # explicit device would be wrong for 16 TP ranks. Set NIC_DEVICE only
              # to force one, after checking `nvidia-smi topo -m`.
              if [[ -n "${NIC_DEVICE:-}" ]]; then
                  server_args+=(--hicache-nic-device "$NIC_DEVICE")
              fi;;
    esac
fi
if [[ "$cache_source" == storage ]]; then
    [[ -n "$arm" ]] || fail 'storage mode requires an explicit arm'
    : "${MOONCAKE_MASTER:?set MOONCAKE_MASTER to host:port}"
    export MOONCAKE_PROTOCOL="${MOONCAKE_PROTOCOL:-rdma}"
    export RDMA_QOS_DIRECTION="${RDMA_QOS_DIRECTION:-read}"
    case "$RDMA_QOS_DIRECTION" in
        read|write|all) ;;
        *) fail 'RDMA_QOS_DIRECTION must be read, write or all';;
    esac
    if [[ "$arm" == rdma || "$arm" == both ]]; then
        : "${RDMA_QOS_TARGETS:?set comma-separated TransferEngine agents}"
        if [[ "$QOS_EP_WINDOW" == early_read ]]; then
            [[ "$MOONCAKE_PROTOCOL" == rdma && "$RDMA_QOS_DIRECTION" == read ]] || fail 'early_read requires RDMA READ'
        fi
    fi
    # Control the READ budget independently of the pause flags. Each new
    # Store launch has new handshake ports, including on the baseline.
    if [[ "$MOONCAKE_PROTOCOL" == rdma && "$RDMA_QOS_DIRECTION" == read ]]; then
        : "${RDMA_QOS_TARGETS:?supply Store handshake agents for the shared READ budget}"
        export MAX_OUTSTANDING_WQE="${MAX_OUTSTANDING_WQE:-16}"
        [[ "$MAX_OUTSTANDING_WQE" =~ ^[1-9][0-9]{0,4}$ ]] && (( MAX_OUTSTANDING_WQE <= 65535 )) || fail 'invalid MAX_OUTSTANDING_WQE'
        # This is the number of READ signal slots visible to one engine,
        # independent of the eight participating TP ranks on this host.
        export SGLANG_L3_QOS_LOCAL_RANKS="${SGLANG_L3_QOS_LOCAL_RANKS:-1}"
        case "$SGLANG_L3_QOS_LOCAL_RANKS" in
            1|8) ;;
            *) fail 'expected one rank-local slot or eight node-wide slots' ;;
        esac
        export SGLANG_HICACHE_MOONCAKE_REUSE_TE=1
        printf '[start] L3 READ slots=%s max_outstanding_wqe=%s per engine\n' \
            "$SGLANG_L3_QOS_LOCAL_RANKS" "$MAX_OUTSTANDING_WQE"
    fi
    PYTHON_BIN="${PYTHON_BIN:-python3}"
    extra_config=$("$PYTHON_BIN" - "$NODE_RANK" <<'PY'
import json
import os
import sys

cfg = {
    "master_server_address": os.environ["MOONCAKE_MASTER"],
    "local_hostname": os.environ.get("MOONCAKE_LOCAL_HOSTNAME", "glm5-rank" + sys.argv[1]),
    "metadata_server": os.environ.get("MOONCAKE_METADATA_SERVER", "P2PHANDSHAKE"),
    "global_segment_size": os.environ.get("MOONCAKE_GLOBAL_SEGMENT_SIZE", "0"),
    "protocol": os.environ.get("MOONCAKE_PROTOCOL", "rdma"),
    "device_name": os.environ.get("MOONCAKE_DEVICE_NAME", ""),
    "master_metrics_port": int(os.environ.get("MOONCAKE_MASTER_METRICS_PORT", "9003")),
    "check_server": os.environ.get("MOONCAKE_CHECK_SERVER", "true").lower() == "true",
}
targets = [item.strip() for item in os.environ.get("RDMA_QOS_TARGETS", "").split(",") if item.strip()]
if cfg["protocol"] == "rdma" and os.environ["RDMA_QOS_DIRECTION"] == "read":
    if not targets or len(targets) != len(set(targets)):
        raise SystemExit("expected distinct L3 READ target agents")
    cfg["l3_read_wqe_limit"] = int(os.environ["MAX_OUTSTANDING_WQE"])
    cfg["l3_read_pause_slots"] = int(os.environ["SGLANG_L3_QOS_LOCAL_RANKS"])
if targets:
    cfg["rdma_qos_targets"] = targets
    cfg["rdma_qos_local_dev"] = os.environ.get("RDMA_QOS_LOCAL_DEV", "cpu:0")
    cfg["rdma_qos_remote_dev"] = os.environ.get("RDMA_QOS_REMOTE_DEV", "cpu:0")
    cfg["rdma_qos_direction"] = os.environ.get("RDMA_QOS_DIRECTION", "read")
print(json.dumps(cfg, separators=(",", ":")))
PY
    )
    server_args+=(--hicache-storage-backend mooncake
                  --hicache-storage-prefetch-policy "${HICACHE_STORAGE_PREFETCH_POLICY:-wait_complete}"
                  --hicache-storage-backend-extra-config "$extra_config")
    if [[ -n "${MOONCAKE_DEVICE_NAME:-}" ]]; then
        server_args+=(--mooncake-ib-device "$MOONCAKE_DEVICE_NAME")
    fi
fi
if [[ ${PRINT_ONLY:-0} == 1 ]]; then
    # Safe offline inspection: does not load CUDA, start processes, or create logs.
    printf '%q ' python -m sglang.launch_server "${server_args[@]}"; printf '\n'; exit 0
fi

unset http_proxy https_proxy ftp_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY all_proxy ALL_PROXY || true
cd /vllm-workspace
source .sglang_venv/bin/activate
export LD_PRELOAD=/usr/local/nvshmem/lib/libnvshmem_host.so.3
export NVSHMEM_ENABLE_NIC_PE_MAPPING=0
export NVSHMEM_HCA_LIST=mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1
unset NVSHMEM_HCA_PE_MAPPING || true
export NVSHMEM_IB_GID_INDEX=3

if [[ -n "$arm" ]]; then
    # Large Host KV pools may exceed the image's 64-KiB memlock limit. Opt in
    # explicitly for this process tree; do not change the container's config.
    if [[ "${UNLIMITED_MEMLOCK:-0}" == 1 ]]; then
        ulimit -l unlimited || fail 'cannot raise memlock for this launch'
    fi
    # Fail closed. This check does not replace a reservation on both hosts.
    gpu_inventory=$(nvidia-smi --query-gpu=name --format=csv,noheader) || fail 'GPU inventory unavailable'
    mapfile -t gpu_names <<< "$gpu_inventory"
    [[ ${#gpu_names[@]} == 8 ]] || fail 'expected eight visible H20 GPUs on this host'
    for name in "${gpu_names[@]}"; do [[ $name == *H20* ]] || fail 'unexpected GPU model'; done
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) || fail 'GPU occupancy unavailable'
    [[ -z "${apps//[[:space:]]/}" ]] || fail 'GPU compute clients present; no processes were stopped'
    [[ -r "$MODEL/config.json" ]] || fail "missing $MODEL/config.json"
    export PYTHONPATH="$repo/python${PYTHONPATH:+:$PYTHONPATH}"
    if [[ "$QOS_EP_WINDOW" == data || "$QOS_EP_WINDOW" == early_read ]]; then
        python -c 'import torch,deep_ep_cpp as d; print("[start] data window extension",d.__file__); getattr(d,"set_data_window")(0,0,0)'
    fi
    build=$(python - "$repo/python/sglang" <<'PY'
import hashlib
import importlib.util
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
spec = importlib.util.find_spec('sglang')
if not spec or not spec.origin or Path(spec.origin).resolve().parent != root:
    raise SystemExit('wrong sglang import path')
for name in ('srt/mem_cache/prefill_ep_qos.py', 'jit_kernel/hicache_qos.py', 'jit_kernel/csrc/hicache_qos.cuh'):
    if not (root / name).is_file():
        raise SystemExit(f'missing pilot source: {name}')
exts = {'.py', '.h', '.hpp', '.c', '.cc', '.cpp', '.cuh', '.cu', '.inl'}
h = hashlib.sha256()
for p in sorted(root.rglob('*')):
    if p.is_file() and p.suffix in exts:
        h.update(p.relative_to(root).as_posix().encode() + b'\0')
        h.update(hashlib.sha256(p.read_bytes()).digest())
print(h.hexdigest())
PY
    )
    server_args+=(--extra-metric-labels "{\"qos_build\":\"$build\",\"qos_ep_window\":\"$QOS_EP_WINDOW\"}")
    printf '[start] arm=%s rank=%s source=%s source_fingerprint=%s\n' "$arm" "$NODE_RANK" "$repo" "$build"
    # One stable file per arm and node. Keep the previous run so a failed
    # attempt stays readable after an immediate relaunch.
    LOG="${LOG:-/tmp/glm5-${arm}-rank${NODE_RANK}.log}"
    [[ ! -e "$LOG" ]] || mv -f -- "$LOG" "$LOG.prev"
    set -o noclobber
else
    LOG="${LOG:-/tmp/glm5.log}"
fi

listeners=$(ss -H -ltn "( sport = :$PORT or sport = :$DIST_PORT )") || fail 'cannot check local listener ports'
[[ -z "$listeners" ]] || fail "port $PORT or $DIST_PORT in use; leaving existing services alone"
printf '[start] node_rank=%s head=%s mem_fraction=%s hicache_ratio=%s log=%s\n' "$NODE_RANK" "$HEAD_ADDR" "$MEM_FRACTION" "$HICACHE_RATIO" "$LOG"
if [[ -n "$arm" ]]; then
    # Background launch in its own session/process group. The PID file records
    # the group leader so stop_server.sh can end exactly this launch and nothing
    # else on a shared machine. The launcher returns immediately.
    PIDFILE="${PIDFILE:-/tmp/glm5-${arm}-rank${NODE_RANK}.pid}"
    launch=(python -m sglang.launch_server "${server_args[@]}")
    if [[ "${NSYS:-0}" == 1 ]]; then
        # Only the /start_profile(CUDA_PROFILER) window is captured; startup and
        # DeepGEMM JIT stay out of the report. No CPU/Python sampling.
        NSYS_OUT="${NSYS_OUT:-/tmp/nsys-${arm}-rank${NODE_RANK}}"
        command -v nsys >/dev/null || fail 'NSYS=1 requires nsys in PATH'
        launch=(nsys profile --trace=cuda,nvtx
                --capture-range=cudaProfilerApi --capture-range-end=stop
                --sample=none --cpuctxsw=none --python-sampling=false
                --output="$NSYS_OUT" --force-overwrite=true
                "${launch[@]}")
        printf '[start] nsys bounded output=%s.nsys-rep\n' "$NSYS_OUT"
    fi
    setsid "${launch[@]}" > "$LOG" 2>&1 < /dev/null &
    leader=$!
    printf '%s\n' "$leader" >| "$PIDFILE"
    printf '[start] launched pgid=%s pidfile=%s log=%s\n' "$leader" "$PIDFILE" "$LOG"
    printf '[start] stop with: bash sglang-run/loc-PD/stop_server.sh %s %s\n' "$NODE_RANK" "$arm"
else
    nohup python -m sglang.launch_server "${server_args[@]}" > "$LOG" 2>&1 &
    printf '[start] launched pid=%s; log=%s\n' "$!" "$LOG"
fi
