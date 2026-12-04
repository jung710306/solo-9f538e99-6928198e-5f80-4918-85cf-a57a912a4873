#!/usr/bin/env bash
# 非 Docker 方式在本机启动三个独立进程（协调端 + worker0 + worker1）。
# 用于没有 Docker 守护进程的环境做实测；交付的标准启动方式仍是 docker compose up --build。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="${SCT_RUN_DIR:-/tmp/sct-local}"
mkdir -p "$RUN_DIR"

# 选择带依赖的解释器：优先项目/临时虚拟环境，其次 PATH 中的 python3。
if [ -x "${SCT_PYTHON:-/tmp/venv-sensor/bin/python}" ]; then
  PY="${SCT_PYTHON:-/tmp/venv-sensor/bin/python}"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import fastapi, uvicorn, numpy, httpx" 2>/dev/null; then
  PY="python3"
else
  echo "找不到含 fastapi/uvicorn/numpy/httpx 的 Python。请先: uv venv && uv pip install -r requirements.txt" >&2
  exit 1
fi
echo "使用解释器: $PY"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

start() {
  local name="$1" module="$2" port="$3"
  local env_prefix="$4"
  # shellcheck disable=SC2086
  env $env_prefix \
    nohup "$PY" -m uvicorn "$module" --host 127.0.0.1 --port "$port" \
    >"$RUN_DIR/$name.log" 2>&1 &
  echo $! >"$RUN_DIR/$name.pid"
  echo "started $name (pid $(cat "$RUN_DIR/$name.pid")) on http://127.0.0.1:$port  log=$RUN_DIR/$name.log"
}

# 若已在运行则先停掉旧实例
"$ROOT/scripts/stop_local.sh" >/dev/null 2>&1 || true

start worker0 app.worker:app 8011 "SCT_WORKER_ID=0 SCT_DIMS=64"
start worker1 app.worker:app 8012 "SCT_WORKER_ID=1 SCT_DIMS=64"
start coordinator app.coordinator:app 8000 \
  "SCT_WORKER0_URL=http://127.0.0.1:8011 SCT_WORKER1_URL=http://127.0.0.1:8012 SCT_LR=0.02 SCT_DEFAULT_CAP=1250"

echo
echo "等待健康检查..."
for i in $(seq 1 40); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 \
     && curl -fsS http://127.0.0.1:8011/health >/dev/null 2>&1 \
     && curl -fsS http://127.0.0.1:8012/health >/dev/null 2>&1; then
    echo "全部就绪："
    echo "  协调端 /docs : http://127.0.0.1:8000/docs"
    echo "  worker0 /docs: http://127.0.0.1:8011/docs"
    echo "  worker1 /docs: http://127.0.0.1:8012/docs"
    echo "自测: $PY $ROOT/scripts/selftest.py"
    exit 0
  fi
  sleep 0.5
done
echo "启动超时，最近日志：" >&2
tail -n 30 "$RUN_DIR"/coordinator.log "$RUN_DIR"/worker0.log "$RUN_DIR"/worker1.log >&2 || true
exit 1
