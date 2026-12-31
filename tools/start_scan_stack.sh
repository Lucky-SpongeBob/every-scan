#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
STOP_SCRIPT="$SCRIPT_DIR/stop_scan_stack.sh"
# shellcheck source=tools/stack_lib.sh
source "$SCRIPT_DIR/stack_lib.sh"

REMOTE_HOME=${SCAN_REMOTE_HOME:-/home/unitree}
REMOTE_ROOT=${SCAN_REMOTE_ROOT:-$REMOTE_HOME/SCAN-Planner}
REMOTE_GRAPH_WS=${SCAN_REMOTE_GRAPH_WS:-/unitree/module/graph_pid_ws}
REMOTE_FASTLIO_WS=${SCAN_REMOTE_FASTLIO_WS:-$REMOTE_HOME/fastlio_ws}
REMOTE_AUTONOMY_WS=${SCAN_REMOTE_AUTONOMY_WS:-$REMOTE_HOME/autonomy_stack_go2}
REMOTE_GO2_ROOT=${SCAN_REMOTE_GO2_ROOT:-$REMOTE_HOME/go2}
REMOTE_DDS_RUNTIME=${SCAN_REMOTE_DDS_RUNTIME:-$REMOTE_GO2_ROOT/runtime/dds-0.10.2}
REMOTE_L1_PYTHON=${SCAN_REMOTE_L1_PYTHON:-$REMOTE_DDS_RUNTIME/venv/bin/python}
REMOTE_LOG_DIR=${SCAN_REMOTE_LOG_DIR:-/tmp/scan_planner_logs}
LOCAL_LOG_DIR=${SCAN_LOCAL_LOG_DIR:-/tmp/scan_planner_local_logs}
LOCAL_WS=${SCAN_LOCAL_WS:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
ROS_DOMAIN_ID=${SCAN_ROS_DOMAIN_ID:-0}
NAVI_MODE=${SCAN_NAVI_MODE:-1}
KEYPOINTS_FILE=${SCAN_KEYPOINTS_FILE:-}
CLICKED_WAYPOINTS_ENABLE=${SCAN_CLICKED_WAYPOINTS_ENABLE:-auto}
CLICKED_WAYPOINTS_FILE=${SCAN_CLICKED_WAYPOINTS_FILE:-$LOCAL_WS/maps/clicked_waypoints.yaml}
CLICKED_WAYPOINTS_Z=${SCAN_CLICKED_WAYPOINTS_Z:-0.4}
CLICKED_WAYPOINTS_DRIVE=${SCAN_CLICKED_WAYPOINTS_DRIVE:-0}
YOLO_ENABLE=${SCAN_YOLO_ENABLE:-1}
SEMANTIC_ENABLE=${SCAN_SEMANTIC_ENABLE:-0}
VLM_ENABLE=${SCAN_VLM_ENABLE:-1}
SEMANTIC_TOPOLOGY_ENABLE=${SCAN_SEMANTIC_TOPOLOGY_ENABLE:-1}
DASHBOARD_ENABLE=${SCAN_DASHBOARD_ENABLE:-1}
DASHBOARD_HOST=${SCAN_DASHBOARD_HOST:-127.0.0.1}
DASHBOARD_PORT=${SCAN_DASHBOARD_PORT:-8080}
LOCAL_DDS_CONFIG=${SCAN_LOCAL_DDS_CONFIG:-$HOME/.config/ros2/cyclonedds.xml}
REMOTE_DDS_CONFIG=${SCAN_REMOTE_DDS_CONFIG:-$REMOTE_HOME/.config/ros2/cyclonedds.xml}
LOCAL_PYTHON_EXECUTABLE=${SCAN_PYTHON:-/usr/bin/python3}
REMOTE_PYTHON_EXECUTABLE=${SCAN_REMOTE_PYTHON:-/usr/bin/python3}
BRIDGE_PORT=${SCAN_BRIDGE_PORT:-9000}
BRIDGE_ALLOWED_CLIENTS=${SCAN_BRIDGE_ALLOW_CLIENT:-}
BRIDGE_CLIENT_TOPICS=${SCAN_BRIDGE_TOPICS:-rviz}
GO2_STACK_MODE=${SCAN_GO2_STACK_MODE:-auto}
CAMPUS_ENSURE=${SCAN_CAMPUS_ENSURE:-1}
GO2_RESIDENT_UNITS=(
  go2-livox.service
  go2-l1.service
  go2-fastlio.service
  go2-lio-pgo.service
  go2-lio-bridge.service
  go2-scan.service
  go2-sport-bridge.service
  go2-wifi-bridge.service
  go2-front-camera.service
  go2-lowstate.service
  go2-yolo-detector.service
  go2-yolo-http.service
)
L1_SWITCH_COMMAND="env -i $(
  printf 'HOME=%q PATH=%q PYTHONPATH=%q CYCLONEDDS_HOME=%q LD_LIBRARY_PATH=%q LANG=%q PYTHONUNBUFFERED=1' \
    "$REMOTE_HOME" \
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "$REMOTE_GO2_ROOT/vendor/unitree_sdk2_python" \
    "$REMOTE_DDS_RUNTIME/install" \
    "$REMOTE_DDS_RUNTIME/install/lib" \
    "C.UTF-8"
) $(
  printf '%q %q --interface eth0' \
    "$REMOTE_L1_PYTHON" \
    "$REMOTE_ROOT/tools/enable_go2_l1.py"
)"
export ROS_DOMAIN_ID

CLEANUP_ON_FAILURE=0

die() {
  printf '错误: %s\n' "$*" >&2
  exit 1
}

front_camera_defaults || die "SCAN_CAMERA_ENABLE 只能是 1/0: $CAMERA_ENABLE"
panorama_camera_defaults || die "SCAN_PANORAMA_ENABLE 只能是 1/0: $PANORAMA_ENABLE"
panorama_ingest_tunnel_defaults || \
  die "SCAN_PANORAMA_INGEST_TUNNEL_ENABLE 只能是 1/0: $PANORAMA_INGEST_TUNNEL_ENABLE"
case "$YOLO_ENABLE" in
  1|true|on) YOLO_ENABLED=1 ;;
  0|false|off) YOLO_ENABLED=0 ;;
  *) die "SCAN_YOLO_ENABLE 只能是 1/0: $YOLO_ENABLE" ;;
esac
case "$SEMANTIC_ENABLE" in
  1|true|on) SEMANTIC_ENABLED=1 ;;
  0|false|off) SEMANTIC_ENABLED=0 ;;
  *) die "SCAN_SEMANTIC_ENABLE 只能是 1/0: $SEMANTIC_ENABLE" ;;
esac
case "$VLM_ENABLE" in
  1|true|on) VLM_ENABLED=1 ;;
  0|false|off) VLM_ENABLED=0 ;;
  *) die "SCAN_VLM_ENABLE 只能是 1/0: $VLM_ENABLE" ;;
esac
case "$SEMANTIC_TOPOLOGY_ENABLE" in
  1|true|on) SEMANTIC_TOPOLOGY_ENABLED=1 ;;
  0|false|off) SEMANTIC_TOPOLOGY_ENABLED=0 ;;
  *)
    die "SCAN_SEMANTIC_TOPOLOGY_ENABLE 只能是 1/0: $SEMANTIC_TOPOLOGY_ENABLE"
    ;;
esac
case "$DASHBOARD_ENABLE" in
  1|true|on) DASHBOARD_ENABLED=1 ;;
  0|false|off) DASHBOARD_ENABLED=0 ;;
  *) die "SCAN_DASHBOARD_ENABLE 只能是 1/0: $DASHBOARD_ENABLE" ;;
esac
case "$CAMPUS_ENSURE" in
  1|true|on) CAMPUS_ENSURE_ENABLED=1 ;;
  0|false|off) CAMPUS_ENSURE_ENABLED=0 ;;
  *) die "SCAN_CAMPUS_ENSURE 只能是 1/0: $CAMPUS_ENSURE" ;;
esac
cleanup_on_exit() {
  local rc=$?
  if (( rc != 0 && CLEANUP_ON_FAILURE == 1 )); then
    printf '\n启动未完成，正在清理已拉起的服务...\n' >&2
    "$STOP_SCRIPT" || true
  fi
  exit "$rc"
}
trap cleanup_on_exit EXIT

remote_env() {
  cat <<EOF
set -e
source /opt/ros/foxy/setup.bash
source "$REMOTE_GRAPH_WS/install/local_setup.bash"
source "$REMOTE_FASTLIO_WS/install/local_setup.bash"
source "$REMOTE_AUTONOMY_WS/install/local_setup.bash"
source "$REMOTE_ROOT/install/local_setup.bash"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=$ROS_DOMAIN_ID
export CYCLONEDDS_URI=file://$REMOTE_DDS_CONFIG
export LD_LIBRARY_PATH=/usr/local/lib:\${LD_LIBRARY_PATH:-}
EOF
}

remote_run() {
  local body=$1
  local script
  script=$(printf '%s\n%s\n' "$(remote_env)" "$body")
  ssh "$GO2_HOST" bash -s <<<"$script"
}

start_remote() {
  local name=$1
  local workdir=$2
  local command=$3
  local log="$REMOTE_LOG_DIR/$name.log"
  local body
  body=$(cat <<EOF
mkdir -p $(printf '%q' "$REMOTE_LOG_DIR")
setsid -f bash -c $(printf '%q' "cd $(printf '%q' "$workdir") && exec $command") \
  >$(printf '%q' "$log") 2>&1 </dev/null
printf 'started %s\n' $(printf '%q' "$name")
printf 'log %s\n' $(printf '%q' "$log")
EOF
)
  remote_run "$body"
}

start_local() {
  local name=$1
  local command=$2
  local log="$LOCAL_LOG_DIR/$name.log"
  mkdir -p "$LOCAL_LOG_DIR"
  setsid -f bash -c "cd $(printf '%q' "$LOCAL_WS") && exec $command" \
    >"$log" 2>&1 </dev/null
  printf 'started %s\nlog %s\n' "$name" "$log"
}

open_local_terminal() {
  local title=$1
  local body=$2
  local error_file
  error_file=$(mktemp)
  if command -v gnome-terminal >/dev/null 2>&1; then
    # The persistent GNOME Terminal server can keep a stale screen object.
    # A private server is slower to start but reliable after desktop restarts.
    # Run it detached because --disable-factory waits for the terminal to close.
    setsid -f gnome-terminal --disable-factory --title="$title" \
      --working-directory="$LOCAL_WS" -- bash -c "$body" \
      >/dev/null 2>"$error_file" || true
    sleep 0.5
    if ! grep -Fq 'Error creating terminal' "$error_file"; then
      rm -f "$error_file"
      return 0
    fi
    cat "$error_file" >&2 || true
  fi
  if command -v x-terminal-emulator >/dev/null 2>&1; then
    setsid -f bash -c \
      "cd $(printf '%q' "$LOCAL_WS") && exec x-terminal-emulator -e bash -c $(printf '%q' "$body")" \
      >/dev/null 2>"$error_file" || true
    sleep 0.5
    if ! grep -Fq 'Error creating terminal' "$error_file"; then
      rm -f "$error_file"
      return 0
    fi
    cat "$error_file" >&2 || true
  fi
  rm -f "$error_file"
  return 1
}

wait_for_remote_topic() {
  local topic=$1
  local timeout_s=$2
  local body
  body=$(cat <<EOF
deadline=\$((SECONDS + $timeout_s))
while (( SECONDS < deadline )); do
  if timeout 4 ros2 topic list --no-daemon --spin-time 1 2>/dev/null | grep -Fxq -- $(printf '%q' "$topic"); then
    exit 0
  fi
  sleep 1
done
exit 1
EOF
)
  remote_run "$body"
}

wait_for_remote_node() {
  local node=$1
  local timeout_s=$2
  local body
  body=$(cat <<EOF
deadline=\$((SECONDS + $timeout_s))
while (( SECONDS < deadline )); do
  if timeout 4 ros2 node list --no-daemon --spin-time 1 2>/dev/null | grep -Fxq -- $(printf '%q' "$node"); then
    exit 0
  fi
  sleep 1
done
exit 1
EOF
)
  remote_run "$body"
}

wait_for_remote_log() {
  local log=$1
  local needle=$2
  local timeout_s=$3
  local body
  body=$(cat <<EOF
deadline=\$((SECONDS + $timeout_s))
while (( SECONDS < deadline )); do
  if [[ -f $(printf '%q' "$log") ]] && grep -Fq -- $(printf '%q' "$needle") $(printf '%q' "$log"); then
    exit 0
  fi
  sleep 1
done
exit 1
EOF
)
  remote_run "$body"
}

wait_for_remote_port() {
  local port=$1
  local timeout_s=$2
  local body
  body=$(cat <<EOF
deadline=\$((SECONDS + $timeout_s))
while (( SECONDS < deadline )); do
  if ss -ltnH 2>/dev/null | awk -v port=":$port" '\$4 ~ (port "\$") {found=1} END {exit !found}'; then
    exit 0
  fi
  sleep 1
done
exit 1
EOF
)
  remote_run "$body"
}

remote_wifi_bridge_pid() {
  local body
  body=$(cat <<EOF
pgrep -f '[s]can_wifi_bridge[.]py --server .*--port $BRIDGE_PORT' | head -n 1 || true
EOF
)
  remote_run "$body"
}

remote_wifi_bridge_matches_config() {
  local pid=$1
  local expected
  local body
  expected=$(printf '%q' "$BRIDGE_ALLOWED_CLIENTS")
  body=$(cat <<EOF
pid=$pid
args_allow=\$(tr '\\0' '\\n' <"/proc/\$pid/cmdline" | awk 'take {print; exit} \$0 == "--allow-client" {take=1}')
if [[ -z \$args_allow ]]; then
  args_allow=\$(tr '\\0' '\\n' <"/proc/\$pid/environ" | sed -n 's/^SCAN_BRIDGE_ALLOW_CLIENT=//p')
fi
expected=$expected
[[ \$args_allow == \$expected ]]
EOF
)
  remote_run "$body" >/dev/null 2>&1
}

stop_remote_wifi_bridge() {
  local pid=$1
  local body
  body=$(cat <<EOF
pid=$pid
if [[ -r "/proc/\$pid/cmdline" ]] && tr '\\0' ' ' <"/proc/\$pid/cmdline" | grep -q 'scan_wifi_bridge.py --server'; then
  kill -TERM "\$pid"
fi
for _ in {1..10}; do
  if ! kill -0 "\$pid" 2>/dev/null; then exit 0; fi
  sleep 1
done
exit 1
EOF
)
  remote_run "$body"
}

wait_for_local_log() {
  local log=$1
  local needle=$2
  local timeout_s=$3
  local deadline=$((SECONDS + timeout_s))
  while (( SECONDS < deadline )); do
    if [[ -f "$log" ]] && grep -Fq -- "$needle" "$log"; then
      return 0
    fi
    sleep 1
  done
  return 1
}

show_remote_log() {
  local log=$1
  printf '\n--- %s ---\n' "$log" >&2
  remote_run "tail -n 80 $(printf '%q' "$log") 2>/dev/null || true" >&2 || true
}

remote_stack_running() {
  local body
  body=$(cat <<'EOF'
if pgrep -f 'native_wifi_relay_cpp\.new --(source|wifi)' >/dev/null 2>&1; then
  exit 0
fi
if timeout 4 ros2 node list --no-daemon 2>/dev/null | grep -FxEq -- '/(scan_planner_node|lio_bridge|lio_sc_pgo|fastlio_mapping|livox_lidar_publisher)'; then
  exit 0
fi
exit 1
EOF
)
  remote_run "$body" >/dev/null 2>&1
}

go2_resident_services_enabled() {
  local units
  units=$(printf '%s ' "${GO2_RESIDENT_UNITS[@]}")
  local body
  body=$(cat <<EOF
for unit in $units; do
  systemctl --user is-enabled "\$unit" >/dev/null 2>&1 || exit 1
done
EOF
)
  remote_run "$body" >/dev/null 2>&1
}

start_go2_resident_services() {
  local units
  units=$(printf '%s ' "${GO2_RESIDENT_UNITS[@]}")
  local body
  body=$(cat <<EOF
systemctl --user reset-failed $units >/dev/null 2>&1 || true
systemctl --user start $units
EOF
)
  remote_run "$body"
}

local_rviz_running() {
  pgrep -f 'rviz2 .*default.*\.rviz|ros2 launch scan_planner rviz\.launch\.py|scan_wifi_bridge\.py --client|clicked_waypoint_recorder\.py' >/dev/null 2>&1 || \
    front_camera_relay_running || front_camera_decoder_running
}

clicked_waypoints_enabled() {
  case "$CLICKED_WAYPOINTS_ENABLE" in
    1|true|on) return 0 ;;
    0|false|off) return 1 ;;
    auto) [[ "$NAVI_MODE" == "1" ]] ;;
    *)
      die "SCAN_CLICKED_WAYPOINTS_ENABLE 只能是 auto/1/0: $CLICKED_WAYPOINTS_ENABLE"
      ;;
  esac
}

check_dds_config() {
  local route local_ip local_iface local_cfg
  route=$(ip -4 route get "$GO2_WIFI_HOST" 2>/dev/null || true)
  local_ip=$(awk '{for (i = 1; i <= NF; ++i) if ($i == "src") {print $(i + 1); exit}}' <<<"$route")
  local_iface=$(awk '{for (i = 1; i <= NF; ++i) if ($i == "dev") {print $(i + 1); exit}}' <<<"$route")

  [[ -n "$local_ip" && -n "$local_iface" ]] || \
    die "找不到到 $GO2_WIFI_HOST 的路由，请先连接 Go2 WiFi"

  local_cfg=$LOCAL_DDS_CONFIG
  [[ -f "$local_cfg" ]] || die "缺少工作站 DDS 配置: $local_cfg"
  grep -Fq -- 'name="lo"' "$local_cfg" || \
    die "工作站 DDS 配置未绑定 lo: $local_cfg"
  if grep -Fq -- 'name="wlan0"' "$local_cfg" || grep -Fq -- 'name="wl' "$local_cfg"; then
    die "工作站 DDS 不得绑定 Wi-Fi，只应绑定 lo: $local_cfg"
  fi

  # shellcheck disable=SC2029
  if ! ssh "$GO2_HOST" \
    "test -f '$REMOTE_DDS_CONFIG' && \
     grep -Fq -- 'name=\"eth0\"' '$REMOTE_DDS_CONFIG' && \
     ! grep -Fq -- 'name=\"wlan0\"' '$REMOTE_DDS_CONFIG'"; then
    die "Go2 DDS 配置必须只绑定 eth0: $REMOTE_DDS_CONFIG"
  fi

  printf 'DDS: Go2 eth0 <-> 工作站 lo；TCP 桥经 Wi-Fi %s (%s) -> %s:%s\n' \
    "$local_iface" "$local_ip" "$GO2_WIFI_HOST" "$BRIDGE_PORT"
  if command -v iw >/dev/null 2>&1 && iw dev "$local_iface" get power_save 2>/dev/null | grep -q on; then
    printf '警告: %s 开启了 Wi-Fi 省电，TCP 延迟会抖动。建议:\n' "$local_iface" >&2
    printf '  nmcli connection modify <Go2连接名> 802-11-wireless.powersave 2 && nmcli connection up <Go2连接名>\n' >&2
  fi
}

check_local_workspace() {
  [[ -n "${DISPLAY:-}" ]] || die "当前终端没有 DISPLAY，无法打开 RViz"
  [[ -f /opt/ros/foxy/setup.bash ]] || die "缺少 /opt/ros/foxy/setup.bash"
  [[ -f "$LOCAL_WS/install/local_setup.bash" ]] || \
    die "缺少 $LOCAL_WS/install/local_setup.bash，请先编译 workstation 工作空间"

  # ROS Foxy setup scripts reference optional variables under set -u.
  set +u
  # shellcheck disable=SC1091,SC1090
  source /opt/ros/foxy/setup.bash
  # shellcheck disable=SC1090
  source "$LOCAL_WS/install/local_setup.bash"
  set -u

  [[ -x "$LOCAL_PYTHON_EXECUTABLE" ]] || \
    die "找不到 ROS Python: $LOCAL_PYTHON_EXECUTABLE"
  "$LOCAL_PYTHON_EXECUTABLE" -c 'import rclpy' >/dev/null 2>&1 || \
    die "$LOCAL_PYTHON_EXECUTABLE 无法导入 rclpy；不要用 Miniconda Python 启动 ROS"

  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export CYCLONEDDS_URI=file://$LOCAL_DDS_CONFIG
  export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH:-}

  local prefix="$LOCAL_WS/install/scan_planner"
  [[ -f "$prefix/share/scan_planner/rviz/default_real.rviz" ]] || \
    die "缺少 default_real.rviz，请先执行 tools 中记录的 colcon build"
  if clicked_waypoints_enabled; then
    [[ -x "$prefix/lib/scan_planner/clicked_waypoint_recorder.py" ]] || \
      die "缺少 clicked_waypoint_recorder.py，请先编译 scan_planner"
  fi
  [[ -x /opt/ros/foxy/bin/rviz2 ]] || die "找不到 rviz2"
}

restart=0
resident_go2=0
for arg in "$@"; do
  case "$arg" in
    --restart) restart=1 ;;
    --resident-go2) GO2_STACK_MODE=resident ;;
    --managed-go2) GO2_STACK_MODE=managed ;;
    -h|--help)
      cat <<'EOF'
用法: start_scan_stack.sh [--restart] [--resident-go2|--managed-go2]

在工作站运行。Go2 的 ROS/DDS 只走 eth0，工作站的 ROS/DDS 只走 lo；
跨机可视化状态和 RViz 目标只通过 Wi-Fi 桥传输：可靠状态走 TCP
9000，实时里程计/TF 走 UDP 9002，点云走 UDP 9001。
默认在检测到 Go2 开机常驻服务后只启动工作站侧节点；没有常驻服务时仍由
本脚本管理 Go2 节点。--resident-go2 强制使用 Go2 开机常驻服务，
--managed-go2 强制由本脚本拉起 Go2 节点。
--restart 会清理当前运行实例，但不会删除校园网认证或开机常驻配置。
navi_mode=1 时默认在独立终端打开 Publish Point 路径点记录器，按 s/q 手动保存。
本脚本不发送 1003 StopMove；停车使用遥控器或 StopMove。

环境变量:
  SCAN_CLICKED_WAYPOINTS_ENABLE=auto   auto/1/0，默认仅 navi_mode=1 启用
  SCAN_CLICKED_WAYPOINTS_FILE=...      默认 <repo>/maps/clicked_waypoints.yaml
  SCAN_CLICKED_WAYPOINTS_Z=0.4         点击点未到达前使用的固定高度
  SCAN_CLICKED_WAYPOINTS_DRIVE=0       默认只记录；1 才会点选后立即发布目标
  SCAN_CAMERA_ENABLE=1                 1/0，默认把 Go2 前置相机接入 RViz
  SCAN_CAMERA_URL=...                  默认 http://$GO2_WIFI_HOST:8765/frame.jpg
  SCAN_CAMERA_FPS=5                    相机显示帧率，约 94 KB/帧
  SCAN_PANORAMA_ENABLE=1               1/0，是否接入 A4000 全景相机流
  SCAN_PANORAMA_HOST=10.126.56.7       全景采集/拼接服务器地址
  SCAN_PANORAMA_PORT=9997              带时间戳全景帧 TCP/UDP 端口
  SCAN_PANORAMA_TRANSPORT=auto         auto/tcp/udp；auto 自动匹配 A4000 输出协议
  SCAN_PANORAMA_RAW_DECODER_ENABLE=0   1/0，是否额外解码无人订阅的 raw 全景话题
  SCAN_PANORAMA_MAX_WIDTH=1920         发布到 ROS/VLM 的最大全景宽度
  SCAN_PANORAMA_MAX_SOURCE_AGE=1.0     丢弃超过该秒数的 A4000 缓存旧帧
  SCAN_PANORAMA_STREAM_TIMEOUT=1.0     全景收帧超时，超时后切换通道
  SCAN_PANORAMA_RECONNECT_DELAY=0.25   全景断开后的重连等待（秒）
  SCAN_PANORAMA_FALLBACK_HOST=127.0.0.1 主通道失败时的 A4000 SSH 隧道地址
  SCAN_PANORAMA_FALLBACK_PORT=19997     主通道失败时的 A4000 SSH 隧道端口
  SCAN_PANORAMA_INGEST_TUNNEL_ENABLE=1 1/0，是否启用 Go2 校园网直连 A4000 采集
  SCAN_PANORAMA_DIRECT_HOST=10.126.56.7 Go2 直连的 A4000 地址
  SCAN_PANORAMA_INGEST_TUNNEL_SERVER_PORT=9998 A4000 全景采集端口
  SCAN_VLM_PANORAMA_MAX_AGE=2.0        VLM 使用全景图的最大帧龄（秒）
  SCAN_VLM_PANORAMA_POST_SETTLE_MARGIN_S=0.25 全景原始时间必须晚于停稳确认时刻的最小余量
  SCAN_VLM_PANORAMA_POST_SETTLE_MIN_FRAMES=2 停稳后至少收到多少个不同全景源帧才允许查询 VLM
  SCAN_VLM_PANORAMA_WIDTH=1280         发送给 VLM 的最大全景图宽度
  SCAN_VLM_PANORAMA_JPEG_QUALITY=85    全景图送入 VLM 时的 JPEG 质量
  SCAN_PANORAMA_TARGET_MIN_CONFIDENCE=0.60 映射到雷达地图的目标最低置信度
  SCAN_PANORAMA_TARGET_MAX_RANGE=15.0  全景目标地面反投影的最大距离（米）
  SCAN_PANORAMA_TARGET_STANDOFF=1.10   安全观察终点与目标本体的期望距离（米）
  SCAN_PANORAMA_TARGET_NEAR_DISTANCE=4.0 目标估算距离不超过此值时只判为已找到，不投影雷达地图或生成观察点
  SCAN_PANORAMA_TARGET_MIN_CLEARANCE=0.70 候选观察点与目标本体的最小距离（米）
  SCAN_PANORAMA_TARGET_CONFIRM=1       主决策未返回目标时，追加一次独立高分辨率全景目标复核
  SCAN_PANORAMA_TARGET_CONFIRM_WIDTH=1920 高分辨率复核的最大源宽度（不会放大原图）
  SCAN_PANORAMA_TARGET_CONFIRM_JPEG_QUALITY=92 高分辨率复核 JPEG 质量
  SCAN_PANORAMA_OVERLAY_WIDTH=960      RViz 实时候选全景叠加图宽度
  SCAN_PANORAMA_OVERLAY_INTERVAL=0.1   候选缓存刷新检查间隔（秒）
  SCAN_PANORAMA_FUSION_REFRESH_INTERVAL=0.5 全景/雷达/BEV 重型融合刷新间隔（秒）
  SCAN_PANORAMA_MAX_CANDIDATES=12      全景候选点安全上限（按当前真实分支聚合）
  SCAN_PANORAMA_CANDIDATE_CLEARANCE=0.18 全景候选点最小道路净空（米，与 Astra 共用 Go2 参数）
  SCAN_PANORAMA_CAMERA_HEIGHT=0.45     全景相机离地高度（米）
  SCAN_YOLO_ENABLE=1                   1/0，是否启动 Go2 YOLO 检测服务
  SCAN_SEMANTIC_ENABLE=0               1/0，是否启动 SegFormer-B0 室内语义分割
  SCAN_SEMANTIC_FPS=5                  Go2 TensorRT 语义推理和更新频率
  SCAN_VLM_ENABLE=1                    1/0，默认随完整栈启动 VLM 候选点节点
  SCAN_SEMANTIC_TOPOLOGY_ENABLE=1      1/0，默认启动只记录、不控车的语义拓扑观察
  SCAN_SEMANTIC_TOPOLOGY_INTERVAL=3.0  并行观察重建间隔（秒）
  SCAN_SEMANTIC_TOPOLOGY_SIZE=256      并行观察使用的方图边长
  SCAN_SEMANTIC_TOPOLOGY_TARGET=       可选只读目标查询，仅用于诊断记录
  SCAN_DASHBOARD_ENABLE=1              1/0，是否启动网页自主导航诊断台
  SCAN_DASHBOARD_HOST=127.0.0.1        诊断页面监听地址；局域网访问设为 0.0.0.0
  SCAN_DASHBOARD_PORT=8080             诊断页面端口
  SCAN_LOCAL_WS=...                    本地仓库根目录，默认从脚本位置推导
  SCAN_REMOTE_ROOT=...                 Go2 部署目录，默认 /home/unitree/SCAN-Planner
  SCAN_BRIDGE_PORT=9000                工作站与 Go2 的可靠状态 TCP 桥端口
  SCAN_BRIDGE_ALLOW_CLIENT=...         可选客户端白名单，以逗号分隔；默认允许所有客户端
  SCAN_BRIDGE_TOPICS=rviz              客户端话题配置：rviz/relocalization/all/none/逗号列表
  SCAN_GO2_STACK_MODE=auto             auto/resident/managed，Go2 节点由谁管理
  SCAN_CAMPUS_ENSURE=1                 1/0，自动连接校园网；失败时打开登录页并等待
  SCAN_CAMPUS_LOGIN_TIMEOUT=900        等待手动完成校园网登录的最长秒数
  GO2_HOST=...                         SSH 目标，默认 unitree@$GO2_WIFI_HOST
  GO2_WIFI_HOST=...                    Go2 局域网 Wi-Fi 地址，默认 192.168.76.1
EOF
      exit 0
      ;;
    *) die "未知参数: $arg" ;;
  esac
done

command -v ssh >/dev/null 2>&1 || die "找不到 ssh"
[[ -x "$STOP_SCRIPT" ]] || die "找不到可执行的停止脚本: $STOP_SCRIPT"

ssh -o ConnectTimeout=5 "$GO2_HOST" true || die "无法 SSH 连接 $GO2_HOST"
check_dds_config
case "$GO2_STACK_MODE" in
  auto)
    if go2_resident_services_enabled; then
      resident_go2=1
    fi
    ;;
  resident|1|true|on)
    go2_resident_services_enabled || \
      die "Go2 开机常驻服务未安装；请先运行 ./run_project.sh --configure-only"
    resident_go2=1
    ;;
  managed|0|false|off)
    resident_go2=0
    ;;
  *)
    die "SCAN_GO2_STACK_MODE 只能是 auto/resident/managed: $GO2_STACK_MODE"
    ;;
esac
remote_run "ros2 daemon stop >/dev/null 2>&1 || true"
# shellcheck disable=SC2029
ssh "$GO2_HOST" \
  "mkdir -p $(printf '%q' "$REMOTE_ROOT/tools") $(printf '%q' "$REMOTE_ROOT/maps") $(printf '%q' "$REMOTE_ROOT/perception")"

if (( restart == 1 )); then
  printf '重启模式：先停止当前工作站实例和 Go2 导航节点...\n'
  "$STOP_SCRIPT" --stop-go2
elif local_rviz_running || { (( resident_go2 == 0 )) && remote_stack_running; }; then
  die "检测到已有服务。先运行 stop_scan_stack.sh，或使用 --restart"
fi

if (( CAMPUS_ENSURE_ENABLED == 1 )); then
  printf '检查 Go2 校园网连接与认证...\n'
  "$SCRIPT_DIR/ensure_go2_campus_login.sh" || \
    die "校园网未认证；无法继续启动项目"
fi

check_local_workspace
CLEANUP_ON_FAILURE=1
ros2 daemon stop >/dev/null 2>&1 || true
bridge_hash_before=$(
  ssh "$GO2_HOST" \
    "sha256sum '$REMOTE_ROOT/tools/scan_wifi_bridge.py' 2>/dev/null | awk '{print \$1}'" \
    2>/dev/null || true
)
scp -q "$SCRIPT_DIR/scan_wifi_bridge.py" \
  "$GO2_HOST:$REMOTE_ROOT/tools/scan_wifi_bridge.py" || \
  die "无法同步 Wi-Fi 桥到 Go2"
bridge_hash_after=$(
  ssh "$GO2_HOST" \
    "sha256sum '$REMOTE_ROOT/tools/scan_wifi_bridge.py' 2>/dev/null | awk '{print \$1}'" \
    2>/dev/null || true
)
bridge_script_changed=0
if [[ "$bridge_hash_before" != "$bridge_hash_after" ]]; then
  bridge_script_changed=1
fi
scp -q "$SCRIPT_DIR/enable_go2_l1.py" \
  "$GO2_HOST:$REMOTE_ROOT/tools/enable_go2_l1.py" || \
  die "无法同步 Go2 L1 开关脚本"

if (( resident_go2 == 1 )); then
  printf '\n[1/8] 启动 Go2 开机常驻导航服务\n'
  if ! start_go2_resident_services; then
    ssh "$GO2_HOST" \
      'systemctl --user --failed --no-pager; systemctl --user status go2-l1.service --no-pager -l' \
      >&2 || true
    die "Go2 开机常驻导航服务未能启动"
  fi
  if (( bridge_script_changed == 1 )); then
    printf 'Wi-Fi 桥脚本已更新，重启 Go2 共享桥服务...\n'
    remote_run \
      'systemctl --user restart go2-wifi-bridge.service'
  fi
  wait_for_remote_port "$BRIDGE_PORT" 120 || \
    die "Go2 常驻 TCP 桥未监听端口 $BRIDGE_PORT"
  wait_for_remote_node /scan_planner_node 120 || \
    die "Go2 常驻 SCAN-Planner 未启动"
  wait_for_remote_topic /LIO/pgo/odom 120 || \
    die "Go2 常驻 SC-PGO 未发布 /LIO/pgo/odom"
  wait_for_remote_topic /LIO/pgo/health 120 || \
    die "Go2 常驻 SC-PGO 未发布 /LIO/pgo/health"
  wait_for_remote_topic /LIO/odom_vehicle 120 || \
    die "Go2 常驻 LIO 未发布 /LIO/odom_vehicle"
  wait_for_remote_topic /LIO/clouds_lidar 120 || \
    die "Go2 常驻 LIO 未发布 /LIO/clouds_lidar"
  wait_for_remote_topic /grid_map/occupancy 120 || \
    die "Go2 常驻 SCAN-Planner 未发布 /grid_map/occupancy"
  printf '[6/8] Go2 常驻导航服务与 TCP 桥均在线\n'
else
printf '\n[1/8] 启动 Mid-360 驱动\n'
start_remote livox "$REMOTE_GRAPH_WS" "ros2 launch livox_ros_driver2 msg_MID360_launch.py"
wait_for_remote_topic /livox/lidar 20 || { show_remote_log "$REMOTE_LOG_DIR/livox.log"; die "Mid-360 未发布 /livox/lidar"; }
wait_for_remote_topic /livox/imu 20 || { show_remote_log "$REMOTE_LOG_DIR/livox.log"; die "Mid-360 未发布 /livox/imu"; }

printf '开启 Go2 原生 L1 扫描...\n'
start_remote l1_switch "$REMOTE_ROOT" "$L1_SWITCH_COMMAND"
wait_for_remote_log "$REMOTE_LOG_DIR/l1_switch.log" "L1 switch ON" 15 || \
  { show_remote_log "$REMOTE_LOG_DIR/l1_switch.log"; die "Go2 L1 扫描开关未能打开"; }

printf '[2/8] 启动 FAST-LIO2\n'
start_remote fastlio "$REMOTE_ROOT" \
  "ros2 launch fast_lio mapping.launch.py rviz:=false config_path:=$REMOTE_ROOT/src/planner/lio_bridge/config config_file:=mid360_fastlio.yaml tf_topic:=/fastlio/tf"
wait_for_remote_topic /Odometry 40 || { show_remote_log "$REMOTE_LOG_DIR/fastlio.log"; die "FAST-LIO2 未发布 /Odometry"; }
wait_for_remote_log "$REMOTE_LOG_DIR/fastlio.log" "Initialize the map kdtree" 25 || \
  { show_remote_log "$REMOTE_LOG_DIR/fastlio.log"; die "FAST-LIO2 地图初始化未完成"; }

printf '启动 SC-PGO 回环与漂移恢复\n'
start_remote lio_pgo "$REMOTE_ROOT" "ros2 launch lio_sc_pgo sc_pgo.launch.py"
wait_for_remote_topic /LIO/pgo/odom 30 || { show_remote_log "$REMOTE_LOG_DIR/lio_pgo.log"; die "SC-PGO 未发布 /LIO/pgo/odom"; }
wait_for_remote_topic /LIO/pgo/health 30 || { show_remote_log "$REMOTE_LOG_DIR/lio_pgo.log"; die "SC-PGO 未发布 /LIO/pgo/health"; }

printf '[3/8] 启动 lio_bridge\n'
start_remote bridge "$REMOTE_ROOT" \
  "ros2 launch lio_bridge fastlio_bridge.launch.py odom_topic:=/LIO/pgo/odom input_health_topic:=/LIO/pgo/health"
wait_for_remote_topic /LIO/odom_vehicle 25 || { show_remote_log "$REMOTE_LOG_DIR/bridge.log"; die "bridge 未发布 /LIO/odom_vehicle"; }
wait_for_remote_topic /LIO/clouds_lidar 25 || { show_remote_log "$REMOTE_LOG_DIR/bridge.log"; die "bridge 未发布 /LIO/clouds_lidar"; }
wait_for_remote_log "$REMOTE_LOG_DIR/bridge.log" "rx/s odom=" 25 || \
  { show_remote_log "$REMOTE_LOG_DIR/bridge.log"; die "bridge 未收到 LIO 数据"; }

printf '[4/8] 启动 SCAN-Planner\n'
SCAN_KEYPOINTS_ARG=""
if [[ -n "$KEYPOINTS_FILE" ]]; then
  SCAN_KEYPOINTS_ARG="keypoints_file:=$KEYPOINTS_FILE"
fi
start_remote scan "$REMOTE_ROOT" \
  "ros2 launch scan_planner run.launch.py is_real_world:=true navi_mode:=$NAVI_MODE $SCAN_KEYPOINTS_ARG sensor_type:=lidar controller_mode:=closed_loop"
wait_for_remote_node /scan_planner_node 35 || { show_remote_log "$REMOTE_LOG_DIR/scan.log"; die "SCAN-Planner 节点未启动"; }
wait_for_remote_topic /grid_map/occupancy 35 || { show_remote_log "$REMOTE_LOG_DIR/scan.log"; die "SCAN-Planner 未发布栅格地图"; }
wait_for_remote_log "$REMOTE_LOG_DIR/scan.log" "wait for goal" 25 || \
  { show_remote_log "$REMOTE_LOG_DIR/scan.log"; die "SCAN-Planner 未进入等待目标状态"; }

printf '[5/8] 启动 /cmd_vel -> Unitree Sport 直通桥\n'
start_remote cmd_vel_sport "$REMOTE_ROOT" \
  "ros2 launch cmd_vel_sport_bridge cmd_vel_sport_bridge.launch.py"
wait_for_remote_node /cmd_vel_sport_bridge 25 || \
  { show_remote_log "$REMOTE_LOG_DIR/cmd_vel_sport.log"; die "cmd_vel_sport_bridge 未启动"; }

printf '[6/8] 启动 Wi-Fi TCP 状态桥\n'
bridge_pid=$(remote_wifi_bridge_pid)
if [[ -n "$bridge_pid" ]] && \
  remote_wifi_bridge_matches_config "$bridge_pid" && \
  (( bridge_script_changed == 0 )); then
  printf '复用 Go2 多客户端 TCP 桥（端口 %s，PID %s）\n' "$BRIDGE_PORT" "$bridge_pid"
else
  if [[ -n "$bridge_pid" ]]; then
    stop_remote_wifi_bridge "$bridge_pid" || die "无法重配 Go2 TCP 桥 PID $bridge_pid"
  fi
  WIFI_BRIDGE_COMMAND="env -u SCAN_BRIDGE_ALLOW_CLIENT $REMOTE_PYTHON_EXECUTABLE $REMOTE_ROOT/tools/scan_wifi_bridge.py --server --bind 0.0.0.0 --port $BRIDGE_PORT"
  if [[ -n "$BRIDGE_ALLOWED_CLIENTS" ]]; then
    WIFI_BRIDGE_COMMAND+=" --allow-client $(printf '%q' "$BRIDGE_ALLOWED_CLIENTS")"
  fi
  start_remote wifi_bridge "$REMOTE_ROOT" "$WIFI_BRIDGE_COMMAND"
  wait_for_remote_port "$BRIDGE_PORT" 25 || \
    { show_remote_log "$REMOTE_LOG_DIR/wifi_bridge.log"; die "Go2 TCP 桥未监听端口 $BRIDGE_PORT"; }
  bridge_pid=$(remote_wifi_bridge_pid)
  if [[ -z "$bridge_pid" ]] || ! remote_wifi_bridge_matches_config "$bridge_pid"; then
    show_remote_log "$REMOTE_LOG_DIR/wifi_bridge.log"
    die "Go2 多客户端 Wi-Fi 桥未按配置启动"
  fi
  wait_for_remote_log "$REMOTE_LOG_DIR/wifi_bridge.log" "listening on" 25 || \
    { show_remote_log "$REMOTE_LOG_DIR/wifi_bridge.log"; die "Go2 TCP 桥未开始监听 $BRIDGE_PORT"; }
fi
fi
start_local wifi_bridge \
  "$LOCAL_PYTHON_EXECUTABLE $SCRIPT_DIR/scan_wifi_bridge.py --client --host $GO2_WIFI_HOST --port $BRIDGE_PORT --topics $(printf '%q' "$BRIDGE_CLIENT_TOPICS")"
wait_for_local_log "$LOCAL_LOG_DIR/wifi_bridge.log" "channel timestamps: native Go2 time" 25 || \
  { tail -n 80 "$LOCAL_LOG_DIR/wifi_bridge.log" >&2 2>/dev/null || true; die "工作站 TCP 桥未连上 Go2"; }
wait_local_topic /tf 25 || die "本地 TCP 桥未发布 /tf"
wait_local_topic /LIO/odom_vehicle 25 || die "本地实时 UDP 桥未发布 /LIO/odom_vehicle"
wait_local_topic /LIO/clouds_lidar 30 || die "本地 TCP 桥未转发 /LIO/clouds_lidar"
wait_local_topic /grid_map/occupancy 30 || die "本地 TCP 桥未转发 /grid_map/occupancy"
printf '启动 BEV 俯视投影...\n'
start_local bev_map \
  "$LOCAL_PYTHON_EXECUTABLE $LOCAL_WS/install/scan_planner/lib/scan_planner/bev_map_node.py"
wait_local_topic /bev_map/image 10 || \
  die "BEV 俯视投影未启动"
if (( CAMERA_ENABLED == 1 )); then
  front_camera_start "$LOCAL_WS" "$LOCAL_PYTHON_EXECUTABLE" "$SCRIPT_DIR" "$LOCAL_LOG_DIR"
  if wait_local_topic "$CAMERA_TOPIC" 8; then
    printf '前置相机已接入: %s (%s Hz, 独立进程直连)\n' "$CAMERA_URL" "$CAMERA_FPS"
  else
    printf '警告: 前置相机暂未出图，检查 Go2 的 %s\n' "$CAMERA_URL" >&2
  fi
fi
if (( PANORAMA_ENABLED == 1 )); then
  if (( PANORAMA_INGEST_TUNNEL_ENABLED == 1 )); then
    panorama_ingest_tunnel_start "$LOCAL_LOG_DIR"
    if panorama_ingest_tunnel_running; then
      printf '全景采集双隧道已就绪: Go2 反向输入 -> 工作站 -> A4000 %s:%s；A4000 输出 %s:%s\n' \
        "$PANORAMA_A4000_HOST" \
        "$PANORAMA_INGEST_TUNNEL_SERVER_PORT" \
        "$PANORAMA_HOST" \
        "$PANORAMA_PORT"
    else
      printf '警告: 全景采集双隧道未建立；将仅在校园网直连可用时发送画面。\n' >&2
    fi
  fi
  if ! "$SCRIPT_DIR/configure_go2_panorama_sender.sh" --auto; then
    printf '警告: 无法配置 Insta360 发送端；全景画面可能不会刷新。\n' >&2
  fi
  panorama_camera_start \
    "$LOCAL_WS" "$LOCAL_PYTHON_EXECUTABLE" "$SCRIPT_DIR" "$LOCAL_LOG_DIR"
  panorama_ready_topic=$PANORAMA_COMPRESSED_TOPIC
  if (( PANORAMA_RAW_DECODER_ENABLED == 1 )); then
    panorama_ready_topic=$PANORAMA_TOPIC
  fi
  if wait_local_topic "$panorama_ready_topic" 8; then
    printf '全景相机输入端已启动: %s:%s -> %s\n' \
      "$PANORAMA_HOST" "$PANORAMA_PORT" "$panorama_ready_topic"
  else
    printf '警告: 全景相机中继已启动，但尚未收到帧；请检查 A4000 的 %s:%s\n' \
      "$PANORAMA_HOST" "$PANORAMA_PORT" >&2
  fi
else
  printf '已跳过全景相机输入（SCAN_PANORAMA_ENABLE=0）\n'
fi
if (( YOLO_ENABLED == 1 )); then
  if (( CAMERA_ENABLED == 1 )); then
    "$SCRIPT_DIR/start_yolo_overlay.sh"
  else
    printf '警告: SCAN_YOLO_ENABLE=1 但 SCAN_CAMERA_ENABLE=0，跳过 YOLO\n' >&2
  fi
fi
if (( SEMANTIC_ENABLED == 1 )); then
  if (( CAMERA_ENABLED == 1 )); then
    if ! "$SCRIPT_DIR/start_semantic_scene.sh"; then
      printf '警告: 语义分割未启动；不会影响 LiDAR 和导航安全链路。\n' >&2
    fi
  else
    printf '警告: SCAN_SEMANTIC_ENABLE=1 但 SCAN_CAMERA_ENABLE=0，跳过语义分割\n' >&2
  fi
fi
if (( VLM_ENABLED == 1 )); then
  if (( CAMERA_ENABLED == 1 )); then
    if ! "$SCRIPT_DIR/start_vlm_pixel_shadow.sh"; then
      printf '警告: VLM 未启动；Front Camera 叠加图可能不可用。\n' >&2
    fi
  else
    printf '警告: SCAN_VLM_ENABLE=1 但 SCAN_CAMERA_ENABLE=0，跳过 VLM\n' >&2
  fi
fi
if (( SEMANTIC_TOPOLOGY_ENABLED == 1 )); then
  if ! "$SCRIPT_DIR/start_semantic_topology_shadow.sh"; then
    printf '警告: 语义拓扑并行观察未启动；不会影响现有 BEV、VLM 和导航控制。\n' >&2
  fi
else
  printf '已跳过语义拓扑并行观察（SCAN_SEMANTIC_TOPOLOGY_ENABLE=0）\n'
fi
if (( DASHBOARD_ENABLED == 1 )); then
  export SCAN_DASHBOARD_HOST="$DASHBOARD_HOST"
  export SCAN_DASHBOARD_PORT="$DASHBOARD_PORT"
  if ! "$SCRIPT_DIR/start_navigation_dashboard.sh"; then
    printf '警告: 自主导航诊断页面未启动；不影响 RViz、VLM 和导航执行。\n' >&2
  fi
else
  printf '已跳过自主导航诊断页面（SCAN_DASHBOARD_ENABLE=0）\n'
fi
printf '\n[7/8] 打开 Publish Point 路径点记录器终端\n'
if clicked_waypoints_enabled; then
  recorder_args=(
    "$LOCAL_PYTHON_EXECUTABLE"
    "$LOCAL_WS/install/scan_planner/lib/scan_planner/clicked_waypoint_recorder.py"
    --output "$CLICKED_WAYPOINTS_FILE"
    --z "$CLICKED_WAYPOINTS_Z"
  )
  if [[ "$CLICKED_WAYPOINTS_DRIVE" == "1" ]]; then
    recorder_args+=(--drive)
  fi
  printf -v recorder_command '%q ' "${recorder_args[@]}"
  mkdir -p "$(dirname "$CLICKED_WAYPOINTS_FILE")"
  recorder_log="$LOCAL_LOG_DIR/clicked_waypoints.log"
  : > "$recorder_log"
  terminal_body=$(cat <<EOF
set -o pipefail
${recorder_command% } 2>&1 | tee $(printf '%q' "$recorder_log")
status=\${PIPESTATUS[0]}
printf '\n记录器已退出 (code %s)。按回车关闭窗口...\n' "\$status"
read -r _
exit "\$status"
EOF
)
  if ! open_local_terminal "SCAN Publish Point Recorder" "$terminal_body"; then
    printf '警告: 无法打开记录器终端，改为后台记录；本次无法用 s/q 手动保存。\n' >&2
    start_local clicked_waypoints "${recorder_command% } --no-keyboard"
  fi
  wait_for_local_log "$recorder_log" \
    "Click waypoints on /clicked_point" 15 || {
    tail -n 80 "$recorder_log" >&2 2>/dev/null || true
    die "Publish Point 路径点记录器未启动"
  }
  printf '路径点输出: %s（在记录器终端按 s 或 q 保存）\n' "$CLICKED_WAYPOINTS_FILE"
else
  printf '已跳过（SCAN_CLICKED_WAYPOINTS_ENABLE=%s, navi_mode=%s）\n' \
    "$CLICKED_WAYPOINTS_ENABLE" "$NAVI_MODE"
fi

printf '\n[8/8] 打开工作站 RViz\n'
export GO2_WIFI_HOST
export SCAN_CAMERA_URL="$CAMERA_URL"
printf '启动完成。Go2 服务模式: '
if (( resident_go2 == 1 )); then
  printf 'systemd 开机常驻\n'
  printf '  ssh %s systemctl --user status go2-livox go2-fastlio go2-lio-pgo go2-lio-bridge go2-scan go2-sport-bridge\n' "$GO2_HOST"
else
  printf '本脚本临时管理\n'
  printf '  ssh %s tail -f %s/{livox,fastlio,lio_pgo,bridge,scan,cmd_vel_sport}.log\n' "$GO2_HOST" "$REMOTE_LOG_DIR"
fi
printf '本地 TCP 桥日志: %s/wifi_bridge.log\n' "$LOCAL_LOG_DIR"
if clicked_waypoints_enabled; then
  printf '路径点记录器日志: %s/clicked_waypoints.log\n' "$LOCAL_LOG_DIR"
fi
printf '关闭 RViz 不会停止 Go2 服务。停止工作站: %s\n' "$STOP_SCRIPT"
printf '完整停止 Go2 导航服务: %s --stop-go2\n\n' "$STOP_SCRIPT"
printf '仅重开 RViz: %s\n\n' "$SCRIPT_DIR/restart_rviz.sh"

CLEANUP_ON_FAILURE=0
start_local bev_viewer \
  "$LOCAL_PYTHON_EXECUTABLE $SCRIPT_DIR/bev_viewer.py"
sleep 1
RVIZ_LOG="$LOCAL_LOG_DIR/rviz.log"
mkdir -p "$LOCAL_LOG_DIR"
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
