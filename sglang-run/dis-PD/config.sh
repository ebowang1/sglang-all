# Sourced only inside the PD launch wrappers. No global or co-location options.
PD_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export PD_VENV="${PD_VENV:-/vllm-workspace/.sglang_venv}"
export PD_STORE_GIB="${PD_STORE_GIB:-256}"
export PD_RATIO="${PD_RATIO:-2}"
export PD_NUMA_V2="${PD_NUMA_V2:-0}"
PD_PY="${PD_VENV}/bin/python"
