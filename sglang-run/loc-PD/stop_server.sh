#!/usr/bin/env bash
# Stop exactly the server that start_server.sh launched on this node.
#
#   bash stop_server.sh <node_rank 0|1> <default|uniq|hnd|rdma|both>
#
# It signals the recorded process group, never `pkill -f sglang`, so another
# user's SGLang job on a shared machine is left alone. SIGTERM first, SIGKILL
# only for what is still alive after the grace period.
set -uo pipefail

fail() { printf '[stop] %s\n' "$*" >&2; exit 2; }
NODE_RANK="${1:?usage: bash stop_server.sh 0|1 default|uniq|hnd|rdma|both}"
ARM="${2:?usage: bash stop_server.sh 0|1 default|uniq|hnd|rdma|both}"
[[ "$NODE_RANK" =~ ^[01]$ ]] || fail 'node rank must be 0 or 1'
case "$ARM" in default|uniq|hnd|rdma|both) ;; *) fail 'arm must be default, uniq, hnd, rdma or both';; esac
PIDFILE="${PIDFILE:-/tmp/glm5-${ARM}-rank${NODE_RANK}.pid}"
GRACE="${GRACE:-20}"

[[ -r "$PIDFILE" ]] || fail "no pidfile $PIDFILE; nothing launched by start_server.sh to stop"
leader=$(<"$PIDFILE")
[[ "$leader" =~ ^[0-9]+$ ]] || fail "pidfile $PIDFILE does not hold a process id"

# The recorded id must still be our launcher's group leader, not a recycled pid.
if ! kill -0 "$leader" 2>/dev/null; then
    printf '[stop] group %s already gone; removing stale pidfile\n' "$leader"
    rm -f -- "$PIDFILE"
    exit 0
fi
cmd=$(ps -o args= -p "$leader" 2>/dev/null || true)
[[ "$cmd" == *sglang.launch_server* ]] || fail "pid $leader is not an sglang launcher ($cmd); refusing to signal"
pgid=$(ps -o pgid= -p "$leader" | tr -d ' ')
[[ "$pgid" == "$leader" ]] || fail "pid $leader is not a process-group leader (pgid=$pgid); refusing to signal"

printf '[stop] SIGTERM -> process group %s (%s rank%s)\n' "$pgid" "$ARM" "$NODE_RANK"
kill -TERM -- "-$pgid" 2>/dev/null || true
for _ in $(seq 1 "$GRACE"); do
    kill -0 -- "-$pgid" 2>/dev/null || break
    sleep 1
done
if kill -0 -- "-$pgid" 2>/dev/null; then
    printf '[stop] still alive after %ss; SIGKILL -> group %s\n' "$GRACE" "$pgid"
    kill -KILL -- "-$pgid" 2>/dev/null || true
    sleep 2
fi
if kill -0 -- "-$pgid" 2>/dev/null; then
    fail "group $pgid did not exit; inspect with: ps -o pid,ppid,pgid,etime,cmd -g $pgid"
fi
rm -f -- "$PIDFILE"

apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -c . || true)
printf '[stop] done. GPU compute processes remaining on this node: %s\n' "${apps:-0}"
[[ "${apps:-0}" == 0 ]] || printf '[stop] note: remaining GPU processes may belong to someone else; check before killing.\n'
