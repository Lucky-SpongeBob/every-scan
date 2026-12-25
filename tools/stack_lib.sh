#!/usr/bin/env bash
# Shared helpers for the Go2 stack launch scripts.

# Keep the Wi-Fi address in one place. Override GO2_HOST for an SSH alias and
# GO2_WIFI_HOST when the workstation uses the robot's direct hotspot instead.
GO2_WIFI_HOST=${GO2_WIFI_HOST:-192.168.76.1}
GO2_HOST=${GO2_HOST:-unitree@$GO2_WIFI_HOST}

wait_local_topic() {
  local topic=$1
  local timeout_s=$2
  local deadline=$((SECONDS + timeout_s))
  while (( SECONDS < deadline )); do
    if timeout 4 ros2 topic list --no-daemon --spin-time 1 2>/dev/null | grep -Fxq -- "$topic"; then
      return 0
    fi
    sleep 1
  done
  return 1
}

stop_local_pgids() {
  local label=$1
  local pattern=$2
  local quiet=${3:-}
  local ownpg
  ownpg=$(ps -o pgid= -p "$$" | tr -d ' ')
  local pgids=()

  mapfile -t pgids < <(
    ps -eo pid=,pgid=,args= | awk \
      -v own="$$" \
      -v ownpg="$ownpg" \
      -v pattern="$pattern" \
      '$1 != own && $2 != ownpg && $0 ~ pattern {print $2}' | sort -u
  )

  if ((${#pgids[@]} == 0)); then
    [[ "$quiet" == "quiet" ]] || printf '  %s: 无运行进程\n' "$label"
    return 0
  fi

  printf '  %s: PGID %s\n' "$label" "${pgids[*]}"
  local pgid
  for pgid in "${pgids[@]}"; do
    kill -TERM -- "-$pgid" 2>/dev/null || true
  done
  sleep 1
  for pgid in "${pgids[@]}"; do
    if kill -0 -- "-$pgid" 2>/dev/null; then
      printf '  %s: PGID %s 未退出，发送 SIGKILL\n' "$label" "$pgid"
      kill -KILL -- "-$pgid" 2>/dev/null || true
    fi
  done
}

# shellcheck disable=SC2034
front_camera_defaults() {
  CAMERA_ENABLE=${SCAN_CAMERA_ENABLE:-1}
  CAMERA_URL=${SCAN_CAMERA_URL:-http://$GO2_WIFI_HOST:8765/frame.jpg}
  CAMERA_FPS=${SCAN_CAMERA_FPS:-5}
  CAMERA_TOPIC=${SCAN_CAMERA_TOPIC:-/go2/front_camera/image_raw}
  CAMERA_COMPRESSED_TOPIC=$CAMERA_TOPIC/compressed
  case "$CAMERA_ENABLE" in
    1|true|on) CAMERA_ENABLED=1 ;;
    0|false|off) CAMERA_ENABLED=0 ;;
    *) CAMERA_ENABLED=0; return 1 ;;
  esac
}

front_camera_relay_running() {
  pgrep -f 'front_camera_relay\.py' >/dev/null 2>&1
}

front_camera_decoder_running() {
  pgrep -f 'image_transport[ /]republish.*front_camera/.*compressed' \
    >/dev/null 2>&1
}

front_camera_calibration_running() {
  pgrep -f 'go2_camera_calibration.*front_camera_calibration\.launch\.py' >/dev/null 2>&1
}

front_camera_overlay_running() {
  pgrep -f 'yolo_overlay_node( |$)' >/dev/null 2>&1
}

front_camera_start() {
  local local_ws=$1
  local python=$2
  local tools_dir=$3
  local log_dir=$4
  mkdir -p "$log_dir"

  if ! front_camera_calibration_running; then
    if ros2 pkg prefix go2_camera_calibration >/dev/null 2>&1; then
      printf '启动前相机标定接口...\n'
      setsid -f bash -c \
        "cd $(printf '%q' "$local_ws") && exec ros2 launch go2_camera_calibration front_camera_calibration.launch.py" \
        >"$log_dir/camera_calibration.log" 2>&1 </dev/null
    else
      printf '警告: go2_camera_calibration 未构建，CameraInfo 和相机静态 TF 不会发布\n' >&2
    fi
  fi

  if ! front_camera_decoder_running && ! front_camera_overlay_running; then
    printf '启动相机 C++ 解码...\n'
    setsid -f bash -c \
      "cd $(printf '%q' "$local_ws") && exec ros2 run image_transport republish compressed in/compressed:=$(printf '%q' "$CAMERA_COMPRESSED_TOPIC") raw out:=$(printf '%q' "$CAMERA_TOPIC")" \
      >"$log_dir/camera_decoder.log" 2>&1 </dev/null
  fi

  if ! front_camera_relay_running; then
    printf '启动工作站前置相机...\n'
    setsid -f bash -c \
      "cd $(printf '%q' "$local_ws") && exec $(printf '%q' "$python") $(printf '%q' "$tools_dir/front_camera_relay.py") --url $(printf '%q' "$CAMERA_URL") --fps $(printf '%q' "$CAMERA_FPS") --topic $(printf '%q' "$CAMERA_COMPRESSED_TOPIC")" \
      >"$log_dir/camera.log" 2>&1 </dev/null
  fi
}

front_camera_stop() {
  stop_local_pgids "Front camera calibration" \
    'go2_camera_calibration.*front_camera_calibration\.launch\.py'
  stop_local_pgids "Front camera" 'front_camera_relay\.py'
  stop_local_pgids "Front camera decoder" \
    'image_transport[ /]republish.*front_camera/.*compressed'
}

# shellcheck disable=SC2034
panorama_camera_defaults() {
  PANORAMA_ENABLE=${SCAN_PANORAMA_ENABLE:-1}
  # The stitched-frame stream goes directly from A4000 to the workstation.
  # Do not route it through an SSH local-forward: that adds another TCP queue
  # in front of the latency-sensitive panorama relay.
  PANORAMA_HOST=${SCAN_PANORAMA_HOST:-10.126.56.7}
  PANORAMA_PORT=${SCAN_PANORAMA_PORT:-9997}
  PANORAMA_TOPIC=${SCAN_PANORAMA_TOPIC:-/go2/panorama/image_raw}
  PANORAMA_COMPRESSED_TOPIC=$PANORAMA_TOPIC/compressed
  PANORAMA_TRANSPORT=${SCAN_PANORAMA_TRANSPORT:-auto}
  PANORAMA_MAX_WIDTH=${SCAN_PANORAMA_MAX_WIDTH:-1920}
  PANORAMA_MAX_SOURCE_AGE=${SCAN_PANORAMA_MAX_SOURCE_AGE:-1.0}
  PANORAMA_STREAM_TIMEOUT=${SCAN_PANORAMA_STREAM_TIMEOUT:-1.0}
  PANORAMA_RECONNECT_DELAY=${SCAN_PANORAMA_RECONNECT_DELAY:-0.25}
  PANORAMA_FALLBACK_HOST=${SCAN_PANORAMA_FALLBACK_HOST:-127.0.0.1}
  PANORAMA_FALLBACK_PORT=${SCAN_PANORAMA_FALLBACK_PORT:-${SCAN_PANORAMA_STREAM_TUNNEL_PORT:-19997}}
  case "$PANORAMA_ENABLE" in
    1|true|on) PANORAMA_ENABLED=1 ;;
    0|false|off) PANORAMA_ENABLED=0 ;;
    *) PANORAMA_ENABLED=0; return 1 ;;
  esac
}

panorama_camera_running() {
  panorama_camera_relay_running &&
    panorama_camera_decoder_running
}

panorama_camera_relay_running() {
  pgrep -f 'panorama_camera_relay\.py' >/dev/null 2>&1
}

panorama_camera_decoder_running() {
  pgrep -f 'image_transport[ /]republish.*panorama/.*compressed' \
    >/dev/null 2>&1
}

panorama_camera_start() {
  local local_ws=$1
  local python=$2
  local tools_dir=$3
  local log_dir=$4
  mkdir -p "$log_dir"
  if ! panorama_camera_relay_running; then
    printf '启动工作站全景相机中继...\n'
    setsid -f bash -c \
      "cd $(printf '%q' "$local_ws") && exec $(printf '%q' "$python") $(printf '%q' "$tools_dir/panorama_camera_relay.py") --host $(printf '%q' "$PANORAMA_HOST") --port $(printf '%q' "$PANORAMA_PORT") --transport $(printf '%q' "$PANORAMA_TRANSPORT") --fallback-host $(printf '%q' "$PANORAMA_FALLBACK_HOST") --fallback-port $(printf '%q' "$PANORAMA_FALLBACK_PORT") --raw-topic $(printf '%q' "$PANORAMA_TOPIC") --compressed-topic $(printf '%q' "$PANORAMA_COMPRESSED_TOPIC") --max-width $(printf '%q' "$PANORAMA_MAX_WIDTH") --max-source-age $(printf '%q' "$PANORAMA_MAX_SOURCE_AGE") --timeout $(printf '%q' "$PANORAMA_STREAM_TIMEOUT") --reconnect-delay $(printf '%q' "$PANORAMA_RECONNECT_DELAY") --compressed-passthrough" \
      >"$log_dir/panorama.log" 2>&1 </dev/null
  fi
  if ! panorama_camera_decoder_running; then
    printf '启动全景相机 C++ 解码...\n'
    setsid -f bash -c \
      "cd $(printf '%q' "$local_ws") && exec ros2 run image_transport republish compressed in/compressed:=$(printf '%q' "$PANORAMA_COMPRESSED_TOPIC") raw out:=$(printf '%q' "$PANORAMA_TOPIC")" \
      >"$log_dir/panorama_decoder.log" 2>&1 </dev/null
  fi
}

panorama_camera_stop() {
  stop_local_pgids "Panorama camera" 'panorama_camera_relay\.py'
  stop_local_pgids "Panorama camera decoder" \
    'image_transport[ /]republish.*panorama/.*compressed'
}

# shellcheck disable=SC2034
panorama_ingest_tunnel_defaults() {
  PANORAMA_INGEST_TUNNEL_ENABLE=${SCAN_PANORAMA_INGEST_TUNNEL_ENABLE:-1}
  PANORAMA_INGEST_TUNNEL_SERVER_PORT=${SCAN_PANORAMA_INGEST_TUNNEL_SERVER_PORT:-9998}
  PANORAMA_SERVER_PORT=${SCAN_PANORAMA_SERVER_PORT:-9997}
  PANORAMA_A4000_HOST=${SCAN_PANORAMA_DIRECT_HOST:-${SCAN_PANORAMA_HOST:-10.126.56.7}}
  case "$PANORAMA_INGEST_TUNNEL_ENABLE" in
    1|true|on) PANORAMA_INGEST_TUNNEL_ENABLED=1 ;;
    0|false|off) PANORAMA_INGEST_TUNNEL_ENABLED=0 ;;
    *) PANORAMA_INGEST_TUNNEL_ENABLED=0; return 1 ;;
  esac
}

panorama_ingest_tunnel_running() {
  local tools_dir
  tools_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
  GO2_HOST="$GO2_HOST" \
  SCAN_PANORAMA_DIRECT_HOST="$PANORAMA_A4000_HOST" \
  SCAN_PANORAMA_INGEST_TUNNEL_SERVER_PORT="$PANORAMA_INGEST_TUNNEL_SERVER_PORT" \
    bash "$tools_dir/panorama_tunnel.sh" status >/dev/null 2>&1
}

panorama_ingest_tunnel_start() {
  local log_dir=$1
  local tools_dir
  tools_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
  mkdir -p "$log_dir"
  if panorama_ingest_tunnel_running; then
    return
  fi
  GO2_HOST="$GO2_HOST" \
  SCAN_PANORAMA_DIRECT_HOST="$PANORAMA_A4000_HOST" \
  SCAN_PANORAMA_INGEST_TUNNEL_SERVER_PORT="$PANORAMA_INGEST_TUNNEL_SERVER_PORT" \
    bash "$tools_dir/panorama_tunnel.sh" start
  local deadline=$((SECONDS + 12))
  while (( SECONDS < deadline )); do
    if panorama_ingest_tunnel_running; then
      break
    fi
    sleep 1
  done
}

panorama_ingest_tunnel_stop() {
  local tools_dir
  tools_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
  GO2_HOST="$GO2_HOST" \
  SCAN_PANORAMA_DIRECT_HOST="$PANORAMA_A4000_HOST" \
  SCAN_PANORAMA_INGEST_TUNNEL_SERVER_PORT="$PANORAMA_INGEST_TUNNEL_SERVER_PORT" \
    bash "$tools_dir/panorama_tunnel.sh" stop
}
