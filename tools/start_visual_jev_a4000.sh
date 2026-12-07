#!/usr/bin/env bash
set -Eeuo pipefail

SERVER_HOST=${VISUAL_JEV_SERVER_HOST:-AnyaCoder@10.126.56.7}
SERVER_ROOT=${VISUAL_JEV_SERVER_ROOT:-/data/AnyaCoder/tensorrt_lab/visual_jev}
APP_DIR=${VISUAL_JEV_APP_DIR:-$SERVER_ROOT/perception/visual_jev}
MODEL_DIR=${VISUAL_JEV_MODEL_DIR:-$SERVER_ROOT/models/visual_jev_4b_onnx}
NODE=${VISUAL_JEV_NODE:-$APP_DIR/runtime/bin/node}
PYTHON=${VISUAL_JEV_PYTHON:-/data/AnyaCoder/miniconda3/envs/implicitcue/bin/python3}
PLUGIN=${VISUAL_JEV_TRT_PLUGIN:-$SERVER_ROOT/build/trt-sm86/libvisual_jev_trt.so}
PORT=${VISUAL_JEV_PORT:-8771}
GPU=${VISUAL_JEV_GPU:-0}
HEALTH_HOST=${VISUAL_JEV_HOST:-10.126.56.7}
LOG_DIR=${VISUAL_JEV_LOG_DIR:-/tmp/scan_planner_logs}
PID_FILE=$LOG_DIR/visual_jev_a4000.pid
HEALTH_URL=${VISUAL_JEV_HEALTH_URL:-http://$HEALTH_HOST:$PORT/health}
SSH_OPTS=(
  -o BatchMode=yes
  -o StrictHostKeyChecking=accept-new
  -o ConnectTimeout=8
)

remote_stop() {
  ssh "${SSH_OPTS[@]}" "$SERVER_HOST" bash -s -- "$PID_FILE" "$PORT" <<'REMOTE'
set -eu
pidfile=$1
port=$2
if [ -f "$pidfile" ]; then
  pid=$(cat "$pidfile")
  if [ -r "/proc/$pid/cmdline" ] &&
    tr '\0' ' ' <"/proc/$pid/cmdline" | grep -q 'visual_jev/server.mjs'; then
    kill -TERM "$pid"
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "Visual Jev PID $pid did not stop cleanly" >&2
      exit 1
    fi
  fi
  rm -f "$pidfile"
fi
if curl -fsS --max-time 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
  echo "Port $port is still serving an unmanaged Visual Jev process" >&2
  exit 1
fi
REMOTE
}

case "${1:-}" in
  --status)
    curl -fsS --noproxy '*' --max-time 5 "$HEALTH_URL"
    exit
    ;;
  --stop)
    remote_stop
    exit
    ;;
  "") ;;
  *)
    printf '用法: %s [--status|--stop]\n' "$0" >&2
    exit 2
    ;;
esac

health=$(curl -fsS --noproxy '*' --max-time 2 "$HEALTH_URL" 2>/dev/null || true)
if [[ $health == *'"ready":true'* &&
      $health == *'"backend":"tensorrt-w4a16-full-graph"'* ]]; then
  printf '%s\n' "$health"
  exit 0
fi
if [[ -n $health ]]; then
  remote_stop
fi

ssh "${SSH_OPTS[@]}" "$SERVER_HOST" \
  "test -x $(printf '%q' "$NODE") && \
   test -f $(printf '%q' "$APP_DIR/server.mjs") && \
   test -f $(printf '%q' "$MODEL_DIR/visual_jev_q4.engine") && \
   test -f $(printf '%q' "$MODEL_DIR/visual_jev_q4.json") && \
   test -f $(printf '%q' "$PLUGIN") && \
   $(printf '%q' "$PYTHON") -c 'import tensorrt'"
ssh "${SSH_OPTS[@]}" "$SERVER_HOST" \
  "mkdir -p $(printf '%q' "$LOG_DIR")"
ssh "${SSH_OPTS[@]}" "$SERVER_HOST" bash -s -- \
  "$APP_DIR" "$MODEL_DIR" "$NODE" "$PYTHON" "$PLUGIN" \
  "$PORT" "$GPU" "$LOG_DIR" "$PID_FILE" <<'REMOTE'
set -eu
app=$1
model=$2
node=$3
python=$4
plugin=$5
port=$6
gpu=$7
logs=$8
pidfile=$9
if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
  echo "Port $port was claimed while deploying Visual Jev" >&2
  exit 1
fi
cd "$app"
nohup env \
  CUDA_VISIBLE_DEVICES="$gpu" \
  VISUAL_JEV_MODEL_DIR="$model" \
  VISUAL_JEV_PORT="$port" \
  VISUAL_JEV_BIND=0.0.0.0 \
  VISUAL_JEV_TEXT_BACKEND=trt \
  VISUAL_JEV_TRT_PLUGIN="$plugin" \
  VISUAL_JEV_PYTHON="$python" \
  "$node" "$app/server.mjs" >"$logs/visual_jev_a4000.log" 2>&1 </dev/null &
printf '%s\n' "$!" >"$pidfile"
REMOTE

for ((i = 0; i < 180; ++i)); do
  health=$(curl -fsS --noproxy '*' --max-time 3 "$HEALTH_URL" 2>/dev/null || true)
  if [[ $health == *'"ready":true'* ]]; then
    if [[ $health != *'"backend":"tensorrt-w4a16-full-graph"'* ]]; then
      printf 'Visual Jev 后端错误: %s\n' "$health" >&2
      remote_stop || true
      exit 1
    fi
    printf '%s\n' "$health"
    exit 0
  fi
  sleep 1
done
ssh "${SSH_OPTS[@]}" "$SERVER_HOST" \
  "tail -n 80 $(printf '%q' "$LOG_DIR/visual_jev_a4000.log")" >&2
exit 1
