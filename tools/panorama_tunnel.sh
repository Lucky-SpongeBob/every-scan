#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

A4000_SSH_TARGET=${SCAN_PANORAMA_A4000_SSH_TARGET:-AnyaCoder@10.126.56.7}
A4000_HOST=${A4000_SSH_TARGET#*@}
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
GO2_REMOTE_ROOT=${SCAN_REMOTE_ROOT:-/home/unitree/SCAN-Planner}
GO2_RELAY_SCRIPT="$GO2_REMOTE_ROOT/tools/panorama_udp_relay.py"
REMOTE_LOG_DIR=${SCAN_REMOTE_LOG_DIR:-/tmp/scan_planner_logs}
PYTHON_EXECUTABLE=${SCAN_PYTHON:-/usr/bin/python3}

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

local_ingest_relay_alive() {
  pgrep -f "[p]anorama_udp_relay.py tcp-to-udp .*--listen-port $LOCAL_STITCH_PORT" \
    >/dev/null 2>&1
}

remote_ingest_relay_alive() {
  ssh "${SSH_OPTIONS[@]}" "$GO2_SSH_TARGET" \
    "pgrep -f '[p]anorama_udp_relay.py udp-to-tcp .*--listen-port $GO2_INGEST_PORT' >/dev/null 2>&1"
}

start_ingest_relays() {
  if ! local_ingest_relay_alive; then
    setsid -f "$PYTHON_EXECUTABLE" \
      "$SCRIPT_DIR/panorama_udp_relay.py" tcp-to-udp \
      --listen-host 127.0.0.1 \
      --listen-port "$LOCAL_STITCH_PORT" \
      --remote-host "$A4000_HOST" \
      --remote-port "$A4000_STITCH_PORT" \
      >"$LOG_DIR/panorama_udp_receiver.log" 2>&1 </dev/null
  fi

  ssh "${SSH_OPTIONS[@]}" "$GO2_SSH_TARGET" \
    "mkdir -p $(printf '%q' "$REMOTE_LOG_DIR")"
  scp -q -o BatchMode=yes -o ConnectTimeout=5 \
    "$SCRIPT_DIR/panorama_udp_relay.py" \
    "$GO2_SSH_TARGET:$GO2_RELAY_SCRIPT"

  if ! remote_ingest_relay_alive; then
    ssh "${SSH_OPTIONS[@]}" "$GO2_SSH_TARGET" \
      "setsid -f $PYTHON_EXECUTABLE $(printf '%q' "$GO2_RELAY_SCRIPT") udp-to-tcp \
       --listen-host 127.0.0.1 --listen-port $GO2_INGEST_PORT \
       --connect-host 127.0.0.1 --connect-port $GO2_INGEST_PORT \
       >$(printf '%q' "$REMOTE_LOG_DIR/panorama_udp_client.log") 2>&1 </dev/null"
  fi

  for _ in {1..50}; do
    if local_ingest_relay_alive && remote_ingest_relay_alive; then
      printf '  UDP 跨 SSH 中继: Go2 %s -> 工作站 %s -> A4000 %s\n' \
        "$GO2_INGEST_PORT" "$LOCAL_STITCH_PORT" "$A4000_STITCH_PORT"
      return 0
    fi
    sleep 0.2
  done
  die "全景 UDP 跨 SSH 中继未启动"
}

stop_ingest_relays() {
  pids=$(pgrep -f \
    "[p]anorama_udp_relay.py tcp-to-udp .*--listen-port $LOCAL_STITCH_PORT" \
    2>/dev/null || true)
  if [[ -n "$pids" ]]; then
    kill $pids 2>/dev/null || true
  fi
  ssh "${SSH_OPTIONS[@]}" "$GO2_SSH_TARGET" \
    "pids=\$(pgrep -f '[p]anorama_udp_relay.py udp-to-tcp .*--listen-port $GO2_INGEST_PORT' || true); \
     test -z \"\$pids\" || kill \$pids" \
    >/dev/null 2>&1 || true
  printf '  UDP 跨 SSH 中继: 已停止\n'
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
    start_ingest_relays
    ;;
  stop)
    stop_ingest_relays
    stop_control "Go2 采集转发" "$GO2_SOCKET" "$GO2_SSH_TARGET"
    stop_control "A4000 转发" "$A4000_SOCKET" "$A4000_SSH_TARGET"
    ;;
  status)
    control_alive "$A4000_SOCKET" "$A4000_SSH_TARGET" || exit 1
    control_alive "$GO2_SOCKET" "$GO2_SSH_TARGET" || exit 1
    local_ingest_relay_alive || exit 1
    remote_ingest_relay_alive || exit 1
    printf '全景双隧道运行正常\n'
    ;;
  *)
    printf '用法: %s [start|stop|status]\n' "$0" >&2
    exit 2
    ;;
esac
