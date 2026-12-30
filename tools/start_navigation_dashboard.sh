#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/stack_lib.sh
source "$SCRIPT_DIR/stack_lib.sh"

LOCAL_WS=${SCAN_LOCAL_WS:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
LOCAL_LOG_DIR=${SCAN_LOCAL_LOG_DIR:-/tmp/scan_planner_local_logs}
LOCAL_DDS_CONFIG=${SCAN_LOCAL_DDS_CONFIG:-$HOME/.config/ros2/cyclonedds.xml}
PYTHON_EXECUTABLE=${SCAN_PYTHON:-/usr/bin/python3}
HOST=${SCAN_DASHBOARD_HOST:-127.0.0.1}
PORT=${SCAN_DASHBOARD_PORT:-8080}

[[ -f "$SCRIPT_DIR/navigation_dashboard.py" ]] || {
  printf '错误: 缺少 %s\n' "$SCRIPT_DIR/navigation_dashboard.py" >&2
  exit 1
}
[[ -f "$LOCAL_DDS_CONFIG" ]] || {
  printf '错误: 缺少 DDS 配置: %s\n' "$LOCAL_DDS_CONFIG" >&2
  exit 1
}
mkdir -p "$LOCAL_LOG_DIR"

set +u
# shellcheck disable=SC1091,SC1090
source /opt/ros/foxy/setup.bash
# shellcheck disable=SC1090
source "$LOCAL_WS/install/local_setup.bash"
set -u
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$LOCAL_DDS_CONFIG
export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

"$PYTHON_EXECUTABLE" -c 'import rclpy, cv2, numpy' >/dev/null 2>&1 || {
  printf '错误: %s 无法导入 rclpy、cv2 或 numpy\n' "$PYTHON_EXECUTABLE" >&2
  exit 1
}

stop_local_pgids "Autonomous navigation dashboard" \
  'navigation_dashboard\.py' quiet

launcher=(
  "$PYTHON_EXECUTABLE"
  "$SCRIPT_DIR/navigation_dashboard.py"
  --host "$HOST"
  --port "$PORT"
)
printf -v launcher_command '%q ' "${launcher[@]}"
setsid -f bash -c "exec $launcher_command" \
  >"$LOCAL_LOG_DIR/navigation_dashboard.log" 2>&1 </dev/null

sleep 1
pgrep -f 'navigation_dashboard\.py' >/dev/null 2>&1 || {
  tail -n 80 "$LOCAL_LOG_DIR/navigation_dashboard.log" >&2 2>/dev/null || true
  printf '错误: 自主导航诊断页面未能启动\n' >&2
  exit 1
}

printf '自主导航诊断页面: http://%s:%s\n' "$HOST" "$PORT"
printf '日志: %s/navigation_dashboard.log\n' "$LOCAL_LOG_DIR"
