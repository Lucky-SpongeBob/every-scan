#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/stack_lib.sh
source "$SCRIPT_DIR/stack_lib.sh"
LOCAL_WS=${SCAN_LOCAL_WS:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
LOCAL_LOG_DIR=${SCAN_LOCAL_LOG_DIR:-/tmp/scan_planner_local_logs}
LOCAL_DDS_CONFIG=${SCAN_LOCAL_DDS_CONFIG:-$HOME/.config/ros2/cyclonedds.xml}
BRIDGE_PORT=${SCAN_BRIDGE_PORT:-9000}
BRIDGE_CLIENT_TOPICS=${SCAN_BRIDGE_TOPICS:-rviz}
BRIDGE_LOG="$LOCAL_LOG_DIR/wifi_bridge.log"
PYTHON_EXECUTABLE=${SCAN_PYTHON:-/usr/bin/python3}

die() {
  printf '错误: %s\n' "$*" >&2
  exit 1
}

front_camera_defaults || die "SCAN_CAMERA_ENABLE 只能是 1/0: $CAMERA_ENABLE"
panorama_camera_defaults || die "SCAN_PANORAMA_ENABLE 只能是 1/0: $PANORAMA_ENABLE"
panorama_ingest_tunnel_defaults || \
  die "SCAN_PANORAMA_INGEST_TUNNEL_ENABLE 只能是 1/0: $PANORAMA_INGEST_TUNNEL_ENABLE"

bridge_running() {
  pgrep -f 'scan_wifi_bridge\.py --client' >/dev/null 2>&1
}

bridge_matches_topics() {
  pgrep -af 'scan_wifi_bridge\.py --client' 2>/dev/null |
    grep -Fq -- "--topics $BRIDGE_CLIENT_TOPICS"
}

start_bridge() {
  mkdir -p "$LOCAL_LOG_DIR"
  printf '启动本地 TCP 客户端...\n'
  setsid -f bash -c \
    "cd $(printf '%q' "$LOCAL_WS") && exec $(printf '%q' "$PYTHON_EXECUTABLE") $(printf '%q' "$SCRIPT_DIR/scan_wifi_bridge.py") --client --host $(printf '%q' "$GO2_WIFI_HOST") --port $(printf '%q' "$BRIDGE_PORT") --topics $(printf '%q' "$BRIDGE_CLIENT_TOPICS")" \
    >"$BRIDGE_LOG" 2>&1 </dev/null
}

wait_bridge_connected() {
  local deadline=$((SECONDS + 20))
  while (( SECONDS < deadline )); do
    if [[ -f "$BRIDGE_LOG" ]] && grep -Fq 'Wi-Fi timestamps' "$BRIDGE_LOG"; then
      return 0
    fi
    sleep 1
  done
  return 1
}

wait_world_body() {
  local timeout_s=$1
  local deadline=$((SECONDS + timeout_s))
  local tmp
  tmp=$(mktemp)
  while (( SECONDS < deadline )); do
    timeout 3 ros2 run tf2_ros tf2_echo world body >"$tmp" 2>/dev/null || true
    if grep -q 'Translation:' "$tmp"; then
      rm -f "$tmp"
      return 0
    fi
    sleep 1
  done
  rm -f "$tmp"
  return 1
}

flow_ready() {
  wait_local_topic /tf 8 && \
    wait_local_topic /LIO/clouds_lidar 8 && \
    wait_world_body 12
}

[[ -n "${DISPLAY:-}" ]] || die "当前终端没有 DISPLAY，无法打开 RViz"
[[ -f /opt/ros/foxy/setup.bash ]] || die "缺少 /opt/ros/foxy/setup.bash"
[[ -f "$LOCAL_WS/install/local_setup.bash" ]] || die "缺少 $LOCAL_WS/install/local_setup.bash"
[[ -f "$LOCAL_DDS_CONFIG" ]] || die "缺少 DDS 配置: $LOCAL_DDS_CONFIG"
grep -Fq -- 'name="lo"' "$LOCAL_DDS_CONFIG" || die "工作站 DDS 未绑定 lo: $LOCAL_DDS_CONFIG"

set +u
source /opt/ros/foxy/setup.bash
# shellcheck disable=SC1090
source "$LOCAL_WS/install/local_setup.bash"
set -u

[[ -x "$PYTHON_EXECUTABLE" ]] || die "找不到 ROS Python: $PYTHON_EXECUTABLE"
"$PYTHON_EXECUTABLE" -c 'import rclpy' >/dev/null 2>&1 || \
  die "$PYTHON_EXECUTABLE 无法导入 rclpy；不要用 Miniconda Python 启动 ROS"

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$LOCAL_DDS_CONFIG
export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH:-}
export VISUAL_JEV_HOST=${VISUAL_JEV_HOST:-10.126.56.7}
export VISUAL_JEV_PORT=${VISUAL_JEV_PORT:-8771}
export SCAN_CAMERA_URL="$CAMERA_URL"
ros2 daemon stop >/dev/null 2>&1 || true

[[ -f "$LOCAL_WS/install/scan_planner/share/scan_planner/rviz/default_real.rviz" ]] || \
  die "缺少 default_real.rviz，请先编译 scan_planner"

stop_local_pgids "旧 RViz" 'rviz2 .*default.*\.rviz|ros2 launch scan_planner rviz\.launch\.py' quiet
stop_local_pgids "旧 BEV 查看器" 'bev_viewer\.py' quiet

if bridge_running && ! bridge_matches_topics; then
  printf '本地 TCP 客户端话题配置已更新，正在重启客户端...\n'
  stop_local_pgids "本地 TCP 客户端" 'scan_wifi_bridge\.py --client'
fi

if ! bridge_running; then
  start_bridge
fi

if ! flow_ready; then
  printf '数据流未就绪，重启本地 TCP 客户端...\n'
  stop_local_pgids "本地 TCP 客户端" 'scan_wifi_bridge\.py --client'
  start_bridge
  wait_bridge_connected || {
    tail -n 80 "$BRIDGE_LOG" >&2 2>/dev/null || true
    die "本地 TCP 客户端未连上 Go2 的 $GO2_WIFI_HOST:$BRIDGE_PORT"
  }
  flow_ready || die "本地 TCP 客户端已连接，但数据流仍未恢复"
fi

if (( CAMERA_ENABLED == 1 )); then
  front_camera_start "$LOCAL_WS" "$PYTHON_EXECUTABLE" "$SCRIPT_DIR" "$LOCAL_LOG_DIR"
fi
if (( PANORAMA_ENABLED == 1 )); then
  if (( PANORAMA_INGEST_TUNNEL_ENABLED == 1 )); then
    panorama_ingest_tunnel_start "$LOCAL_LOG_DIR"
  fi
  if ! "$SCRIPT_DIR/configure_go2_panorama_sender.sh" --auto; then
    printf '警告: 无法配置 Insta360 发送端；全景画面可能不会刷新。\n' >&2
  fi
  panorama_camera_start \
    "$LOCAL_WS" "$PYTHON_EXECUTABLE" "$SCRIPT_DIR" "$LOCAL_LOG_DIR"
fi

printf 'TCP 客户端已就绪，打开 RViz。\n'
mkdir -p "$LOCAL_LOG_DIR"
setsid -f bash -c \
  "cd $(printf '%q' "$LOCAL_WS") && exec $(printf '%q' "$PYTHON_EXECUTABLE") $(printf '%q' "$SCRIPT_DIR/bev_viewer.py")" \
  >"$LOCAL_LOG_DIR/bev_viewer.log" 2>&1 </dev/null
sleep 1
RVIZ_LOG="$LOCAL_LOG_DIR/rviz.log"
setsid -f bash -c \
  "cd $(printf '%q' "$LOCAL_WS") && exec ros2 launch scan_planner rviz.launch.py rviz_config:=real" \
  >"$RVIZ_LOG" 2>&1 </dev/null
for _ in {1..20}; do
  if pgrep -f '/opt/ros/foxy/lib/rviz2/rviz2 -d .*default_real\.rviz' >/dev/null 2>&1; then
    printf 'RViz 已在独立会话启动，日志: %s\n' "$RVIZ_LOG"
    exit 0
  fi
  sleep 0.5
done
tail -n 80 "$RVIZ_LOG" >&2 2>/dev/null || true
die "RViz 未能保持运行"
