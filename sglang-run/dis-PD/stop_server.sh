#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/config.sh"
exec "$PD_PY" -B "$PD_DIR/pd_ctl.py" stop "${1:?node}" "${2:?component}"
