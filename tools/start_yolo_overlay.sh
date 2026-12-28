#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/stack_lib.sh
source "$SCRIPT_DIR/stack_lib.sh"

REMOTE_HOME=${SCAN_REMOTE_HOME:-/home/unitree}
REMOTE_ROOT=${SCAN_REMOTE_ROOT:-$REMOTE_HOME/SCAN-Planner}
REMOTE_LOG_DIR=${SCAN_REMOTE_LOG_DIR:-/tmp/scan_planner_logs}
LOCAL_WS=${SCAN_LOCAL_WS:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
REMOTE_PYTHON_EXECUTABLE=${SCAN_REMOTE_PYTHON:-/usr/bin/python3}
DETECTION_PORT=${SCAN_YOLO_PORT:-8767}
DETECTION_URL=${SCAN_YOLO_URL:-http://$GO2_WIFI_HOST:$DETECTION_PORT/latest_detections.json}
YOLO_ENGINE=${SCAN_YOLO_ENGINE:-$REMOTE_ROOT/perception/engines/yolov8s_worldv2_indoor_fp16.engine}
YOLO_NAMES=${SCAN_YOLO_NAMES:-$REMOTE_ROOT/perception/engines/yolov8s_worldv2_indoor.classes.txt}
YOLO_CLASSES_SOURCE=${SCAN_YOLO_CLASSES_SOURCE:-$LOCAL_WS/perception/yolo_world/classes.txt}
YOLO_BINARY=${SCAN_YOLO_BINARY:-$REMOTE_ROOT/perception/yolo_trt/build/yolo_trt}
YOLO_IMAGE=${SCAN_YOLO_IMAGE:-$REMOTE_ROOT/perception/data/latest_detected.jpg}
YOLO_JSON=${SCAN_YOLO_JSON:-$REMOTE_ROOT/perception/data/latest_detections.json}
YOLO_INTERVAL=${SCAN_YOLO_INTERVAL:-0.4}
YOLO_CONFIDENCE=${SCAN_YOLO_CONFIDENCE:-0.25}
YOLO_WRITE_IMAGE=${SCAN_YOLO_WRITE_IMAGE:-0}

die() {
  printf '错误: %s\n' "$*" >&2
  exit 1
}

case "$YOLO_WRITE_IMAGE" in
  1|true|on) YOLO_IMAGE_ARG="" ;;
  0|false|off) YOLO_IMAGE_ARG="--no-image" ;;
  *) die "SCAN_YOLO_WRITE_IMAGE 只能是 1/0: $YOLO_WRITE_IMAGE" ;;
esac

command -v ssh >/dev/null 2>&1 || die "找不到 ssh"
ssh -o ConnectTimeout=5 "$GO2_HOST" true || die "无法 SSH 连接 $GO2_HOST"
[[ -f "$YOLO_CLASSES_SOURCE" ]] || \
  die "缺少类别表 $YOLO_CLASSES_SOURCE"

# shellcheck disable=SC2029
ssh "$GO2_HOST" "mkdir -p $(printf '%q' "$(dirname "$YOLO_NAMES")") $(printf '%q' "$(dirname "$YOLO_JSON")")" || \
  die "无法创建 Go2 YOLO 目录"
scp -q "$SCRIPT_DIR/detection_http.py" \
  "$GO2_HOST:$REMOTE_ROOT/tools/detection_http.py" || \
  die "无法同步检测 JSON 服务到 Go2"
# shellcheck disable=SC2029
scp -q "$YOLO_CLASSES_SOURCE" "$GO2_HOST:$YOLO_NAMES" || \
  die "无法同步 YOLO 类别表到 Go2"

yolo_resident=0
if ssh "$GO2_HOST" '
  systemctl --user is-enabled go2-yolo-detector.service >/dev/null 2>&1 &&
  systemctl --user is-enabled go2-yolo-http.service >/dev/null 2>&1
'; then
  yolo_resident=1
fi

if (( yolo_resident == 1 )); then
  ssh "$GO2_HOST" '
    systemctl --user reset-failed go2-yolo-detector.service go2-yolo-http.service >/dev/null 2>&1 || true
    systemctl --user start go2-yolo-detector.service go2-yolo-http.service
  '
  printf 'Go2 YOLO 检测器与 JSON 服务由开机常驻 systemd 管理\n'
else
  # shellcheck disable=SC2029,SC2087
  ssh "$GO2_HOST" bash -s <<EOF
set -Eeuo pipefail
mkdir -p $(printf '%q' "$REMOTE_LOG_DIR") $(dirname "$(printf '%q' "$YOLO_JSON")")
test -x $(printf '%q' "$YOLO_BINARY") || { echo "缺少 YOLO 可执行文件: $YOLO_BINARY" >&2; exit 1; }
test -f $(printf '%q' "$YOLO_ENGINE") || { echo "缺少 YOLO engine: $YOLO_ENGINE" >&2; exit 1; }
test -f $(printf '%q' "$YOLO_NAMES") || { echo "缺少 YOLO 类别表: $YOLO_NAMES" >&2; exit 1; }

unlink $(printf '%q' "$YOLO_JSON") 2>/dev/null || true
pkill -TERM -f '[y]olo_trt' 2>/dev/null || true
sleep 0.5
pkill -KILL -f '[y]olo_trt' 2>/dev/null || true
setsid -f bash -c $(printf '%q' "cd $(printf '%q' "$REMOTE_ROOT/perception/yolo_trt") && exec $(printf '%q' "$YOLO_BINARY") --engine $(printf '%q' "$YOLO_ENGINE") --names $(printf '%q' "$YOLO_NAMES") --url $(printf '%q' "http://127.0.0.1:8765/frame.jpg") --image $(printf '%q' "$YOLO_IMAGE") --json $(printf '%q' "$YOLO_JSON") --frames 0 --interval $(printf '%q' "$YOLO_INTERVAL") --confidence $(printf '%q' "$YOLO_CONFIDENCE") $YOLO_IMAGE_ARG") \
  >$(printf '%q' "$REMOTE_LOG_DIR/yolo.log") 2>&1 </dev/null
printf 'started YOLO-World\n'

pkill -TERM -f 'detection_http\.py' 2>/dev/null || true
sleep 0.2
setsid -f $(printf '%q' "$REMOTE_PYTHON_EXECUTABLE") $(printf '%q' "$REMOTE_ROOT/tools/detection_http.py") \
  --bind 0.0.0.0 --port $(printf '%q' "$DETECTION_PORT") --json $(printf '%q' "$YOLO_JSON") \
  >$(printf '%q' "$REMOTE_LOG_DIR/yolo_http.log") 2>&1 </dev/null
printf 'started detection JSON server on %s\n' $(printf '%q' "$DETECTION_PORT")
EOF
fi

deadline=$((SECONDS + 20))
until curl -fsS --max-time 1 "$DETECTION_URL" 2>/dev/null | grep -Fq '"objects"'; do
  if (( SECONDS >= deadline )); then
    # shellcheck disable=SC2029
    ssh "$GO2_HOST" "tail -n 60 $(printf '%q' "$REMOTE_LOG_DIR/yolo.log") 2>/dev/null || true" >&2
    # shellcheck disable=SC2029
    ssh "$GO2_HOST" "tail -n 40 $(printf '%q' "$REMOTE_LOG_DIR/yolo_http.log") 2>/dev/null || true" >&2
    die "未收到 YOLO 检测 JSON: $DETECTION_URL"
  fi
  sleep 0.5
done
printf '检测 JSON 已就绪: %s\n' "$DETECTION_URL"
printf 'YOLO 检测服务已启动；物体框由 VLM 叠加到 %s\n' \
  "/go2/front_camera/vlm_point_overlay"
printf '远端日志: %s/yolo.log\n' "$REMOTE_LOG_DIR"
