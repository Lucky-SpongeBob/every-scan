#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/stack_lib.sh
source "$SCRIPT_DIR/stack_lib.sh"

LOCAL_WS=${SCAN_LOCAL_WS:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
LOCAL_LOG_DIR=${SCAN_LOCAL_LOG_DIR:-/tmp/scan_planner_local_logs}
LOCAL_DDS_CONFIG=${SCAN_LOCAL_DDS_CONFIG:-$HOME/.config/ros2/cyclonedds.xml}
PYTHON_EXECUTABLE=${SCAN_PYTHON:-/usr/bin/python3}
SCRIPT=${SCAN_VLM_PIXEL_SCRIPT:-$LOCAL_WS/src/planner/plan_manage/scripts/vlm_pixel_shadow.py}
INTERVAL=${SCAN_VLM_PIXEL_INTERVAL:-8}
MAX_DISTANCE=${SCAN_VLM_PIXEL_MAX_DISTANCE:-5.5}
DRIVE=${SCAN_VLM_DRIVE:-1}
AUTO_SELECT=${SCAN_VLM_AUTO_SELECT:-0}
DETECTION_URL=${SCAN_YOLO_URL:-http://$GO2_WIFI_HOST:${SCAN_YOLO_PORT:-8767}/latest_detections.json}
SEMANTIC_MIN_CONFIDENCE=${SCAN_SEMANTIC_MIN_CONFIDENCE:-0.55}
SEMANTIC_MAX_DISTANCE=${SCAN_SEMANTIC_MAX_DISTANCE:-5.0}
DISPLAY_IMAGE_WIDTH=${SCAN_VLM_DISPLAY_WIDTH:-960}
SEMANTIC_PROJECTION_INTERVAL=${SCAN_SEMANTIC_PROJECTION_INTERVAL:-1.0}
PANORAMA_TOPIC=${SCAN_PANORAMA_TOPIC:-/go2/panorama/image_raw}
PANORAMA_COMPRESSED_TOPIC=${SCAN_PANORAMA_COMPRESSED_TOPIC:-$PANORAMA_TOPIC/compressed}
PANORAMA_MAX_AGE=${SCAN_VLM_PANORAMA_MAX_AGE:-3.0}
PANORAMA_VLM_WIDTH=${SCAN_VLM_PANORAMA_WIDTH:-1280}
PANORAMA_VLM_JPEG_QUALITY=${SCAN_VLM_PANORAMA_JPEG_QUALITY:-85}
PANORAMA_OVERLAY_TOPIC=${SCAN_PANORAMA_OVERLAY_TOPIC:-/go2/panorama/vlm_candidate_overlay}
PANORAMA_OVERLAY_WIDTH=${SCAN_PANORAMA_OVERLAY_WIDTH:-960}
PANORAMA_OVERLAY_INTERVAL=${SCAN_PANORAMA_OVERLAY_INTERVAL:-0.25}
FUSED_LOCAL_BEV_TOPIC=${SCAN_FUSED_LOCAL_BEV_TOPIC:-/vlm_pixel_shadow/fused_local_bev}
FUSED_LOCAL_BEV_SIZE=${SCAN_FUSED_LOCAL_BEV_SIZE:-320}
FUSED_SOURCE_MAX_AGE=${SCAN_FUSED_SOURCE_MAX_AGE:-0.85}
FUSED_CANDIDATE_CLEARANCE=${SCAN_FUSED_CANDIDATE_CLEARANCE:-0.18}
FUSED_CANDIDATE_MAX_RANGE=${SCAN_FUSED_CANDIDATE_MAX_RANGE:-2.95}
FUSED_CANDIDATE_MAX_COUNT=${SCAN_FUSED_CANDIDATE_MAX_COUNT:-12}
FUSED_CANDIDATE_CLUSTER_COUNT=${SCAN_FUSED_CANDIDATE_CLUSTER_COUNT:-10}
FUSED_CANDIDATE_CLUSTER_ITERATIONS=${SCAN_FUSED_CANDIDATE_CLUSTER_ITERATIONS:-64}
FUSED_CANDIDATE_CLUSTER_SEED=${SCAN_FUSED_CANDIDATE_CLUSTER_SEED:-42}
FUSED_CANDIDATE_CLUSTER_BONUS=${SCAN_FUSED_CANDIDATE_CLUSTER_BONUS:-0.50}
FUSED_GLOBAL_OBSTACLE_CLEARANCE=${SCAN_FUSED_GLOBAL_OBSTACLE_CLEARANCE:-0.10}
FUSED_GLOBAL_MAP_MAX_AGE=${SCAN_FUSED_GLOBAL_MAP_MAX_AGE:-3.0}
FUSED_CANDIDATE_HOLD_SECONDS=${SCAN_FUSED_CANDIDATE_HOLD_SECONDS:-3.0}
AGENT_HISTORY_WINDOW=${SCAN_AGENT_HISTORY_WINDOW:-8}
AGENT_HISTORY_REPEAT_RADIUS=${SCAN_AGENT_HISTORY_REPEAT_RADIUS:-1.0}
AGENT_GOAL_REACHED_RADIUS=${SCAN_AGENT_GOAL_REACHED_RADIUS:-0.75}
GEOMETRIC_CLICK_MIN_RANGE=${SCAN_GEOMETRIC_CLICK_MIN_RANGE:-0.35}
GEOMETRIC_CLICK_MAX_RANGE=${SCAN_GEOMETRIC_CLICK_MAX_RANGE:-5.5}
GEOMETRIC_CLICK_CLEARANCE=${SCAN_GEOMETRIC_CLICK_CLEARANCE:-0.28}
GEOMETRIC_CLICK_SEMANTIC_CLEARANCE=${SCAN_GEOMETRIC_CLICK_SEMANTIC_CLEARANCE:-0.50}
FUSED_CLOUD_COORDINATE_FRAME=${SCAN_FUSED_CLOUD_COORDINATE_FRAME:-body}
PANORAMA_CALIBRATION=${SCAN_PANORAMA_CALIBRATION:-$HOME/SuperMap/calibration_panorama.yaml}
PANORAMA_CANDIDATE_MIN_RANGE=${SCAN_PANORAMA_CANDIDATE_MIN_RANGE:-0.35}
PANORAMA_CANDIDATE_MAX_RANGE=${SCAN_PANORAMA_CANDIDATE_MAX_RANGE:-2.95}
PANORAMA_MAX_CANDIDATES=${SCAN_PANORAMA_MAX_CANDIDATES:-12}
PANORAMA_CANDIDATE_CLEARANCE=${SCAN_PANORAMA_CANDIDATE_CLEARANCE:-0.18}
PANORAMA_CANDIDATE_MIN_REGION=${SCAN_PANORAMA_CANDIDATE_MIN_REGION:-8.0}
PANORAMA_CANDIDATE_MAX_REGION=${SCAN_PANORAMA_CANDIDATE_MAX_REGION:-60.0}
PANORAMA_CANDIDATE_MIN_SPACING=${SCAN_PANORAMA_CANDIDATE_MIN_SPACING:-0.60}
PANORAMA_CAMERA_HEIGHT=${SCAN_PANORAMA_CAMERA_HEIGHT:-0.45}
PANORAMA_HORIZON_FRACTION=${SCAN_PANORAMA_HORIZON_FRACTION:-0.50}
PANORAMA_FORWARD_OFFSET=${SCAN_PANORAMA_FORWARD_OFFSET:-0.0}
PANORAMA_TARGET_MIN_CONFIDENCE=${SCAN_PANORAMA_TARGET_MIN_CONFIDENCE:-0.60}
PANORAMA_TARGET_MAX_RANGE=${SCAN_PANORAMA_TARGET_MAX_RANGE:-15.0}
PANORAMA_TARGET_STANDOFF=${SCAN_PANORAMA_TARGET_STANDOFF:-1.10}
PANORAMA_TARGET_NEAR_DISTANCE=${SCAN_PANORAMA_TARGET_NEAR_DISTANCE:-2.0}
PANORAMA_TARGET_MIN_CLEARANCE=${SCAN_PANORAMA_TARGET_MIN_CLEARANCE:-0.70}
API_BACKEND=${SCAN_VLM_API_BACKEND:-llama_cpp}
API_URL=${SCAN_VLM_API_URL:-}
API_MODEL=${SCAN_VLM_MODEL:-}
LLAMA_SSH_HOST=${SCAN_LLAMA_SSH_HOST:-YiweiShuang@10.126.62.90}
LLAMA_LOCAL_PORT=${SCAN_LLAMA_LOCAL_PORT:-8001}
LLAMA_REMOTE_PORT=${SCAN_LLAMA_REMOTE_PORT:-8001}
LLAMA_HEALTH_URL=${SCAN_LLAMA_HEALTH_URL:-http://127.0.0.1:$LLAMA_LOCAL_PORT/health}
ENABLE_THINKING=${SCAN_VLM_ENABLE_THINKING:-0}
REASONING_EFFORT=${SCAN_VLM_REASONING_EFFORT:-low}
THINKING_MAX_TOKENS=${SCAN_VLM_THINKING_MAX_TOKENS:-1024}

die() {
  printf '错误: %s\n' "$*" >&2
  exit 1
}

[[ -f "$SCRIPT" ]] || die "缺少 VLM 像素影子节点: $SCRIPT"
[[ -f "$LOCAL_DDS_CONFIG" ]] || die "缺少 DDS 配置: $LOCAL_DDS_CONFIG"
mkdir -p "$LOCAL_LOG_DIR"

llama_health() {
  curl -fsS --max-time 3 "$LLAMA_HEALTH_URL" >/dev/null 2>&1
}

case "$API_BACKEND" in
  llama_cpp)
    API_URL=${SCAN_VLM_API_URL:-http://127.0.0.1:8001/v1/chat/completions}
    API_MODEL=${SCAN_VLM_MODEL:-unsloth/Qwen3.5-27B-GGUF}
    if ! llama_health; then
      if ssh -o ConnectTimeout=5 -o BatchMode=yes "$LLAMA_SSH_HOST" true; then
        stop_local_pgids "llama.cpp SSH tunnel" \
          "ssh .* -L $LLAMA_LOCAL_PORT:127\\.0\\.0\\.1:[0-9]+ $LLAMA_SSH_HOST" \
          quiet
        setsid -f ssh \
          -o BatchMode=yes \
          -o ExitOnForwardFailure=yes \
          -o ServerAliveInterval=20 \
          -o ServerAliveCountMax=3 \
          -N -L "$LLAMA_LOCAL_PORT:127.0.0.1:$LLAMA_REMOTE_PORT" \
          "$LLAMA_SSH_HOST" \
          >"$LOCAL_LOG_DIR/llama_cpp_tunnel.log" 2>&1 </dev/null
        for _ in 1 2 3 4 5; do
          llama_health && break
          sleep 1
        done
      fi
      if ! llama_health; then
        printf '警告: llama.cpp 当前不可用；仍启动 VLM/相机叠加节点，前置相机正常显示，VLM 选点会在模型恢复后可用。\n' >&2
      fi
    fi
    export VLM_API_KEY=local-llama-cpp
    ;;
  remote)
    ssh -o ConnectTimeout=5 -o BatchMode=yes "$GO2_HOST" true || \
      die "无法 SSH 连接 $GO2_HOST"
    api_key=$(
      ssh -o ConnectTimeout=5 -o BatchMode=yes "$GO2_HOST" \
        'source "$HOME/.env" 2>/dev/null || true; printf %s "${VLM_API_KEY:-}"'
    )
    [[ -n "$api_key" ]] || die "Go2 的 ~/.env 中没有 VLM_API_KEY"
    export VLM_API_KEY="$api_key"
    unset api_key
    [[ -n "$API_URL" ]] || die "remote 后端需要 SCAN_VLM_API_URL"
    [[ -n "$API_MODEL" ]] || die "remote 后端需要 SCAN_VLM_MODEL"
    ;;
  *)
    die "SCAN_VLM_API_BACKEND 只能是 llama_cpp 或 remote: $API_BACKEND"
    ;;
esac

set +u
# shellcheck disable=SC1091
source /opt/ros/foxy/setup.bash
# shellcheck disable=SC1090
source "$LOCAL_WS/install/local_setup.bash"
set -u
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$LOCAL_DDS_CONFIG
export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH:-}

stop_local_pgids "VLM pixel shadow" 'vlm_pixel_shadow\.py' quiet
launcher=(
  "$PYTHON_EXECUTABLE"
  "$SCRIPT"
  --interval "$INTERVAL"
  --max-target-distance "$MAX_DISTANCE"
  --api-url "$API_URL"
  --model "$API_MODEL"
  --detections-url "$DETECTION_URL"
  --semantic-object-min-confidence "$SEMANTIC_MIN_CONFIDENCE"
  --semantic-object-max-distance "$SEMANTIC_MAX_DISTANCE"
  --display-image-width "$DISPLAY_IMAGE_WIDTH"
  --semantic-projection-interval "$SEMANTIC_PROJECTION_INTERVAL"
  --panorama-image-topic "$PANORAMA_TOPIC"
  --panorama-compressed-topic "$PANORAMA_COMPRESSED_TOPIC"
  --panorama-max-age "$PANORAMA_MAX_AGE"
  --panorama-vlm-image-width "$PANORAMA_VLM_WIDTH"
  --panorama-vlm-jpeg-quality "$PANORAMA_VLM_JPEG_QUALITY"
  --panorama-candidate-overlay-topic "$PANORAMA_OVERLAY_TOPIC"
  --panorama-candidate-overlay-width "$PANORAMA_OVERLAY_WIDTH"
  --panorama-candidate-overlay-interval "$PANORAMA_OVERLAY_INTERVAL"
  --panorama-calibration-file "$PANORAMA_CALIBRATION"
  --panorama-target-min-confidence "$PANORAMA_TARGET_MIN_CONFIDENCE"
  --panorama-target-max-range-m "$PANORAMA_TARGET_MAX_RANGE"
  --panorama-target-standoff-m "$PANORAMA_TARGET_STANDOFF"
  --panorama-target-near-distance-m "$PANORAMA_TARGET_NEAR_DISTANCE"
  --panorama-target-min-clearance-m "$PANORAMA_TARGET_MIN_CLEARANCE"
  --fused-local-bev-topic "$FUSED_LOCAL_BEV_TOPIC"
  --fused-local-bev-size "$FUSED_LOCAL_BEV_SIZE"
  --fused-source-max-age "$FUSED_SOURCE_MAX_AGE"
  --fused-candidate-clearance-m "$FUSED_CANDIDATE_CLEARANCE"
  --fused-candidate-max-range-m "$FUSED_CANDIDATE_MAX_RANGE"
  --fused-candidate-max-count "$FUSED_CANDIDATE_MAX_COUNT"
  --fused-candidate-cluster-count "$FUSED_CANDIDATE_CLUSTER_COUNT"
  --fused-candidate-cluster-iterations "$FUSED_CANDIDATE_CLUSTER_ITERATIONS"
  --fused-candidate-cluster-seed "$FUSED_CANDIDATE_CLUSTER_SEED"
  --fused-candidate-cluster-bonus "$FUSED_CANDIDATE_CLUSTER_BONUS"
  --fused-global-obstacle-clearance-m "$FUSED_GLOBAL_OBSTACLE_CLEARANCE"
  --fused-global-map-max-age "$FUSED_GLOBAL_MAP_MAX_AGE"
  --fused-candidate-hold-seconds "$FUSED_CANDIDATE_HOLD_SECONDS"
  --agent-history-window "$AGENT_HISTORY_WINDOW"
  --agent-history-repeat-radius-m "$AGENT_HISTORY_REPEAT_RADIUS"
  --agent-goal-reached-radius-m "$AGENT_GOAL_REACHED_RADIUS"
  --geometric-click-min-range-m "$GEOMETRIC_CLICK_MIN_RANGE"
  --geometric-click-max-range-m "$GEOMETRIC_CLICK_MAX_RANGE"
  --geometric-click-clearance-m "$GEOMETRIC_CLICK_CLEARANCE"
  --geometric-click-semantic-clearance-m "$GEOMETRIC_CLICK_SEMANTIC_CLEARANCE"
  --fused-cloud-coordinate-frame "$FUSED_CLOUD_COORDINATE_FRAME"
  --panorama-candidate-min-range-m "$PANORAMA_CANDIDATE_MIN_RANGE"
  --panorama-candidate-max-range-m "$PANORAMA_CANDIDATE_MAX_RANGE"
  --panorama-max-candidates "$PANORAMA_MAX_CANDIDATES"
  --panorama-candidate-clearance-m "$PANORAMA_CANDIDATE_CLEARANCE"
  --panorama-candidate-min-region-deg "$PANORAMA_CANDIDATE_MIN_REGION"
  --panorama-candidate-max-region-deg "$PANORAMA_CANDIDATE_MAX_REGION"
  --panorama-candidate-min-spacing-m "$PANORAMA_CANDIDATE_MIN_SPACING"
  --panorama-camera-height-m "$PANORAMA_CAMERA_HEIGHT"
  --panorama-horizon-fraction "$PANORAMA_HORIZON_FRACTION"
  --panorama-forward-offset-deg "$PANORAMA_FORWARD_OFFSET"
)
if [[ "$ENABLE_THINKING" == "1" ]]; then
  launcher+=(--enable-thinking)
else
  launcher+=(--disable-thinking)
fi
launcher+=(--reasoning-effort "$REASONING_EFFORT")
launcher+=(--thinking-max-tokens "$THINKING_MAX_TOKENS")
if [[ "$DRIVE" != "0" ]]; then
  launcher+=(--drive)
fi
if [[ "$AUTO_SELECT" == "1" ]]; then
  launcher+=(--auto-select)
fi
launcher_command=$(printf '%q ' "${launcher[@]}")
setsid -f bash -c \
  "exec $launcher_command" \
  >"$LOCAL_LOG_DIR/vlm_pixel_shadow.log" 2>&1 </dev/null
unset VLM_API_KEY

sleep 1
pgrep -f 'vlm_pixel_shadow\.py' >/dev/null 2>&1 || {
  tail -n 80 "$LOCAL_LOG_DIR/vlm_pixel_shadow.log" >&2 2>/dev/null || true
  die "VLM 像素影子节点未启动"
}
if [[ "$DRIVE" == "0" ]]; then
  printf 'VLM 像素节点已启动（不发布运动目标）\n'
else
  printf 'VLM 像素节点已启动（候选点必须经 RViz 面板批准）\n'
fi
printf '模型后端: %s (%s, %s)\n' "$API_BACKEND" "$API_MODEL" "$API_URL"
printf '自动选点: %s\n' "$AUTO_SELECT"
printf '地图标记: /vlm_pixel_shadow\n'
printf '像素标注图: /go2/front_camera/vlm_point_overlay\n'
printf '实时全景候选图: %s\n' "$PANORAMA_OVERLAY_TOPIC"
printf '当前帧融合局部 BEV: %s（%s px，源最大帧龄 %s 秒）\n' \
  "$FUSED_LOCAL_BEV_TOPIC" "$FUSED_LOCAL_BEV_SIZE" "$FUSED_SOURCE_MAX_AGE"
printf '融合候选: 最多保留 %s 个稳定分支，最大 %s 米，局部净空 %s 米，全局障碍确认 %s 米，Geometric Global BEV 最大帧龄 %s 秒；固定方向采样后按当前连通分支聚类\n' \
  "$FUSED_CANDIDATE_MAX_COUNT" "$FUSED_CANDIDATE_MAX_RANGE" \
  "$FUSED_CANDIDATE_CLEARANCE" \
  "$FUSED_GLOBAL_OBSTACLE_CLEARANCE" "$FUSED_GLOBAL_MAP_MAX_AGE"
printf 'Astra 可通行聚类: K=%s，迭代=%s，随机种子=%s；候选中心权重=%s\n' \
  "$FUSED_CANDIDATE_CLUSTER_COUNT" \
  "$FUSED_CANDIDATE_CLUSTER_ITERATIONS" \
  "$FUSED_CANDIDATE_CLUSTER_SEED" \
  "$FUSED_CANDIDATE_CLUSTER_BONUS"
printf '物体检测数据: %s\n' "$DETECTION_URL"
printf 'BEV 语义置信度阈值: %s\n' "$SEMANTIC_MIN_CONFIDENCE"
printf '相机显示宽度: %s px\n' "$DISPLAY_IMAGE_WIDTH"
printf '全景上下文输入: %s（最大帧龄 %s 秒，VLM 宽度 %s px，JPEG %s）\n' \
  "$PANORAMA_TOPIC" "$PANORAMA_MAX_AGE" "$PANORAMA_VLM_WIDTH" \
  "$PANORAMA_VLM_JPEG_QUALITY"
if [[ -f "$PANORAMA_CALIBRATION" ]]; then
  printf '全景共享标定: %s\n' "$PANORAMA_CALIBRATION"
else
  printf '警告: 缺少全景共享标定 %s；候选映射将退回高度/地平线公式\n' \
    "$PANORAMA_CALIBRATION" >&2
fi
printf '日志: %s/vlm_pixel_shadow.log\n' "$LOCAL_LOG_DIR"
