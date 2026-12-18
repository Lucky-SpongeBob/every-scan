#!/usr/bin/env bash
set -Eeuo pipefail

A4000_SSH_TARGET=${SCAN_PANORAMA_A4000_SSH_TARGET:-AnyaCoder@10.126.56.7}
GO2_SSH_TARGET=${SCAN_PANORAMA_INGEST_TUNNEL_SSH_TARGET:-${GO2_HOST:-unitree@${GO2_WIFI_HOST:-192.168.77.18}}}
A4000_STREAM_PORT=${SCAN_PANORAMA_SERVER_PORT:-9997}
A4000_STITCH_PORT=${SCAN_PANORAMA_INGEST_TUNNEL_SERVER_PORT:-9998}
LOCAL_STREAM_PORT=${SCAN_PANORAMA_STREAM_TUNNEL_PORT:-19997}
LOCAL_STITCH_PORT=${SCAN_PANORAMA_STITCH_TUNNEL_PORT:-19996}
GO2_INGEST_PORT=${SCAN_PANORAMA_INGEST_TUNNEL_PORT:-19998}
LOG_DIR=${SCAN_LOCAL_LOG_DIR:-/tmp/scan_planner_local_logs}
SOCKET_DIR=${SCAN_PANORAMA_TUNNEL_SOCKET_DIR:-$LOG_DIR}
A4000_SOCKET="$SOCKET_DIR/panorama-a4000.sock"
GO2_SOCKET="$SOCKET_DIR/panorama-go2.sock"

SSH_OPTIONS=(
  -o BatchMode=yes
  -o ExitOnForwardFailure=yes
  -o ServerAliveInterval=10
  -o ServerAliveCountMax=3
  -o TCPKeepAlive=yes
)

die() {
  printf '错误: %s\n' "$*" >&2
  exit 1
}

control_alive() {
  local socket=$1
  local target=$2
  [[ -S "$socket" ]] &&
    ssh -S "$socket" -O check "$target" >/dev/null 2>&1
}

stop_control() {
  local label=$1
  local socket=$2
  local target=$3
  if [[ -S "$socket" ]]; then
    ssh -S "$socket" -O exit "$target" >/dev/null 2>&1 || true
  fi
  rm -f "$socket"
  printf '  %s: 已停止\n' "$label"
}

start_a4000_tunnel() {
  if control_alive "$A4000_SOCKET" "$A4000_SSH_TARGET"; then
    printf '  A4000 转发: 已运行\n'
    return
  fi
  rm -f "$A4000_SOCKET"
  ssh \
    "${SSH_OPTIONS[@]}" \
    -M \
    -S "$A4000_SOCKET" \
    -E "$LOG_DIR/panorama_a4000_tunnel.log" \
    -fN \
    -L "127.0.0.1:$LOCAL_STREAM_PORT:127.0.0.1:$A4000_STREAM_PORT" \
    -L "127.0.0.1:$LOCAL_STITCH_PORT:127.0.0.1:$A4000_STITCH_PORT" \
    "$A4000_SSH_TARGET"
  control_alive "$A4000_SOCKET" "$A4000_SSH_TARGET" || \
    die "A4000 SSH 转发未保持运行"
  printf '  A4000 转发: %s:%s -> %s:%s\n' \
    "127.0.0.1" "$LOCAL_STREAM_PORT" \
    "$A4000_SSH_TARGET" "$A4000_STREAM_PORT"
}

start_go2_tunnel() {
  if control_alive "$GO2_SOCKET" "$GO2_SSH_TARGET"; then
    printf '  Go2 采集转发: 已运行\n'
    return
  fi
  rm -f "$GO2_SOCKET"
  ssh \
    "${SSH_OPTIONS[@]}" \
    -M \
    -S "$GO2_SOCKET" \
    -E "$LOG_DIR/panorama_go2_tunnel.log" \
    -fN \
    -R "127.0.0.1:$GO2_INGEST_PORT:127.0.0.1:$LOCAL_STITCH_PORT" \
    "$GO2_SSH_TARGET"
  control_alive "$GO2_SOCKET" "$GO2_SSH_TARGET" || \
    die "Go2 采集转发未保持运行"
  printf '  Go2 采集转发: %s:%s -> 工作站 127.0.0.1:%s\n' \
    "$GO2_SSH_TARGET" "$GO2_INGEST_PORT" "$LOCAL_STITCH_PORT"
}

mkdir -p "$LOG_DIR" "$SOCKET_DIR"

case "${1:-status}" in
  start)
    start_a4000_tunnel
    start_go2_tunnel
    ;;
  stop)
    stop_control "Go2 采集转发" "$GO2_SOCKET" "$GO2_SSH_TARGET"
    stop_control "A4000 转发" "$A4000_SOCKET" "$A4000_SSH_TARGET"
    ;;
  status)
    control_alive "$A4000_SOCKET" "$A4000_SSH_TARGET" || exit 1
    control_alive "$GO2_SOCKET" "$GO2_SSH_TARGET" || exit 1
    printf '全景双隧道运行正常\n'
    ;;
  *)
    printf '用法: %s [start|stop|status]\n' "$0" >&2
    exit 2
    ;;
esac
