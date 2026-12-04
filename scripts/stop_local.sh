#!/usr/bin/env bash
# 停止 scripts/run_local.sh 启动的三个本地进程。
set -euo pipefail
RUN_DIR="${SCT_RUN_DIR:-/tmp/sct-local}"
for name in coordinator worker0 worker1; do
  pidfile="$RUN_DIR/$name.pid"
  if [ -f "$pidfile" ]; then
    pid="$(cat "$pidfile")"
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.2; done
      kill -9 "$pid" 2>/dev/null || true
      echo "stopped $name (pid $pid)"
    fi
    rm -f "$pidfile"
  fi
done
