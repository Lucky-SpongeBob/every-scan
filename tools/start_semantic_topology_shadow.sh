#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/stack_lib.sh
source "$SCRIPT_DIR/stack_lib.sh"

LOCAL_WS=${SCAN_LOCAL_WS:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
LOCAL_LOG_DIR=${SCAN_LOCAL_LOG_DIR:-/tmp/scan_planner_local_logs}
LOCAL_DDS_CONFIG=${SCAN_LOCAL_DDS_CONFIG:-$HOME/.config/ros2/cyclonedds.xml}
PYTHON_EXECUTABLE=${SCAN_PYTHON:-/usr/bin/python3}
SCRIPT=${SCAN_SEMANTIC_TOPOLOGY_SCRIPT:-$LOCAL_WS/src/planner/plan_manage/scripts/semantic_topology_observer.py}
INTERVAL=${SCAN_SEMANTIC_TOPOLOGY_INTERVAL:-3.0}
MIN_INTERVAL=${SCAN_SEMANTIC_TOPOLOGY_MIN_INTERVAL:-2.5}
PROCESSING_SIZE=${SCAN_SEMANTIC_TOPOLOGY_SIZE:-256}
OVERLAY_WIDTH=${SCAN_SEMANTIC_TOPOLOGY_OVERLAY_WIDTH:-768}
GLOBAL_RESOLUTION=${SCAN_SEMANTIC_TOPOLOGY_GLOBAL_RESOLUTION_M:-0.08}
GLOBAL_CONFIRMATIONS=${SCAN_SEMANTIC_TOPOLOGY_GLOBAL_CONFIRMATIONS:-2}
GLOBAL_REVERSAL_CONFIRMATIONS=${SCAN_SEMANTIC_TOPOLOGY_GLOBAL_REVERSAL_CONFIRMATIONS:-3}
GLOBAL_MAX_DIMENSION=${SCAN_SEMANTIC_TOPOLOGY_GLOBAL_MAX_DIMENSION:-320}
NODE_STALE_MISSES=${SCAN_SEMANTIC_TOPOLOGY_NODE_STALE_MISSES:-12}
NODE_EXPIRE_MISSES=${SCAN_SEMANTIC_TOPOLOGY_NODE_EXPIRE_MISSES:-200}
MAX_SOURCE_AGE=${SCAN_SEMANTIC_TOPOLOGY_MAX_SOURCE_AGE:-3.0}
SEMANTIC_MAX_AGE=${SCAN_SEMANTIC_TOPOLOGY_SEMANTIC_MAX_AGE:-3.0}
TARGET_LABEL=${SCAN_SEMANTIC_TOPOLOGY_TARGET:-}
RECORD_PATH=${SCAN_TOPOLOGY_RECORD_PATH:-$LOCAL_LOG_DIR/semantic_topology_shadow.jsonl}
LATEST_PATH=${SCAN_TOPOLOGY_LATEST_PATH:-$LOCAL_LOG_DIR/semantic_topology_shadow_latest.json}
RECORD_MAX_BYTES=${SCAN_TOPOLOGY_RECORD_MAX_BYTES:-5242880}

[[ -f "$SCRIPT" ]] || {
  printf '错误: 缺少语义拓扑观察节点: %s\n' "$SCRIPT" >&2
  exit 1
}
[[ -f "$LOCAL_DDS_CONFIG" ]] || {
  printf '错误: 缺少 DDS 配置: %s\n' "$LOCAL_DDS_CONFIG" >&2
  exit 1
}
mkdir -p "$LOCAL_LOG_DIR"

set +u
# shellcheck disable=SC1091
source /opt/ros/foxy/setup.bash
# shellcheck disable=SC1090
source "$LOCAL_WS/install/local_setup.bash"
set -u
export ROS_DOMAIN_ID=${SCAN_ROS_DOMAIN_ID:-0}
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$LOCAL_DDS_CONFIG
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

stop_local_pgids "Semantic topology shadow observer" \
  'semantic_topology_observer\.py' quiet

launcher=(
  "$PYTHON_EXECUTABLE"
  "$SCRIPT"
  --interval "$INTERVAL"
  --minimum-interval "$MIN_INTERVAL"
  --processing-size "$PROCESSING_SIZE"
  --overlay-width "$OVERLAY_WIDTH"
  --global-topology-resolution-m "$GLOBAL_RESOLUTION"
  --global-topology-confirmations "$GLOBAL_CONFIRMATIONS"
  --global-topology-reversal-confirmations "$GLOBAL_REVERSAL_CONFIRMATIONS"
  --global-topology-max-dimension "$GLOBAL_MAX_DIMENSION"
  --node-stale-after-misses "$NODE_STALE_MISSES"
  --node-expire-after-misses "$NODE_EXPIRE_MISSES"
  --max-source-age-s "$MAX_SOURCE_AGE"
  --semantic-objects-max-age-s "$SEMANTIC_MAX_AGE"
  --target-label "$TARGET_LABEL"
  --record-path "$RECORD_PATH"
  --latest-path "$LATEST_PATH"
  --record-max-bytes "$RECORD_MAX_BYTES"
)
launcher_command=$(printf '%q ' "${launcher[@]}")
setsid -f bash -c \
  "exec $launcher_command" \
  >"$LOCAL_LOG_DIR/semantic_topology_observer.log" 2>&1 </dev/null

sleep 1
pgrep -f 'semantic_topology_observer\.py' >/dev/null 2>&1 || {
  tail -n 80 \
    "$LOCAL_LOG_DIR/semantic_topology_observer.log" >&2 2>/dev/null || true
  printf '错误: 语义拓扑观察节点未启动\n' >&2
  exit 1
}

printf '语义拓扑并行观察: 已启动（只记录，不发布运动目标）\n'
printf '输入: /bev_map/global_safety_image, /bev_map/global_meta, /LIO/pgo/map_correction, /vlm_pixel_shadow/semantic_objects\n'
printf '输出: /semantic_topology/shadow_status, /semantic_topology/summary, %s\n' \
  "/semantic_topology/overlay"
printf '更新: %.2f 秒，处理尺寸 %s px，目标查询: %s\n' \
  "$INTERVAL" "$PROCESSING_SIZE" "${TARGET_LABEL:-无}"
printf '会话全局图: 最大 %s px，%s m/像素，首次确认 %s 帧，类型反转 %s 帧\n' \
  "$GLOBAL_MAX_DIMENSION" "$GLOBAL_RESOLUTION" "$GLOBAL_CONFIRMATIONS" \
  "$GLOBAL_REVERSAL_CONFIRMATIONS"
printf '记录: %s\n' "$RECORD_PATH"
printf '最新记录: %s\n' "$LATEST_PATH"
printf '日志: %s/semantic_topology_observer.log\n' "$LOCAL_LOG_DIR"
