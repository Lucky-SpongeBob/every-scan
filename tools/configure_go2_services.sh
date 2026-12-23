#!/usr/bin/env bash
# Deploy and enable the Go2 user services that own the resident navigation
# stack. The units remain active after a robot power cycle through a lingering
# systemd user session.
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/go2_target_lib.sh
source "$SCRIPT_DIR/go2_target_lib.sh"

REMOTE_HOME=${SCAN_REMOTE_HOME:-/home/unitree}
REMOTE_ROOT=${SCAN_REMOTE_ROOT:-$REMOTE_HOME/SCAN-Planner}
REMOTE_UNIT_DIR=${SCAN_REMOTE_UNIT_DIR:-$REMOTE_HOME/.config/systemd/user}

die() {
  printf '错误: %s\n' "$*" >&2
  exit 1
}

resolve_go2_target || exit 1

ssh_options=(
  -o BatchMode=yes
  -o ConnectTimeout=5
  -o StrictHostKeyChecking=accept-new
)
scp_options=(
  -q
  -o BatchMode=yes
  -o ConnectTimeout=5
  -o StrictHostKeyChecking=accept-new
)

ssh "${ssh_options[@]}" "$GO2_HOST" true >/dev/null || \
  die "无法 SSH 登录 $GO2_HOST"

ssh "${ssh_options[@]}" "$GO2_HOST" \
  "mkdir -p $(printf '%q' "$REMOTE_ROOT/tools") $(printf '%q' "$REMOTE_UNIT_DIR")"

scp "${scp_options[@]}" \
  "$SCRIPT_DIR/go2-ros-exec.sh" \
  "$SCRIPT_DIR/enable_go2_l1.py" \
  "$SCRIPT_DIR/scan_wifi_bridge.py" \
  "$SCRIPT_DIR/detection_http.py" \
  "$GO2_HOST:$REMOTE_ROOT/tools/"

ssh "${ssh_options[@]}" "$GO2_HOST" \
  "mkdir -p $(printf '%q' "$REMOTE_ROOT/perception/engines") $(printf '%q' "$REMOTE_ROOT/perception/data")"
scp "${scp_options[@]}" \
  "$SCRIPT_DIR/../perception/yolo_world/classes.txt" \
  "$GO2_HOST:$REMOTE_ROOT/perception/engines/yolov8s_worldv2_indoor.classes.txt"

unit_files=(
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
for unit in "${unit_files[@]}"; do
  scp "${scp_options[@]}" \
    "$SCRIPT_DIR/systemd/$unit" \
    "$GO2_HOST:$REMOTE_UNIT_DIR/$unit"
done

ssh "${ssh_options[@]}" "$GO2_HOST" \
  "chmod 755 $(printf '%q' "$REMOTE_ROOT/tools/go2-ros-exec.sh") $(printf '%q' "$REMOTE_ROOT/tools/enable_go2_l1.py")"

linger=$(ssh "${ssh_options[@]}" "$GO2_HOST" \
  'loginctl show-user "$USER" -p Linger --value 2>/dev/null || true')
if [[ "$linger" != "yes" ]]; then
  ssh "${ssh_options[@]}" "$GO2_HOST" \
    'loginctl enable-linger "$USER" >/dev/null 2>&1 || true'
fi

ssh "${ssh_options[@]}" "$GO2_HOST" '
  systemctl --user daemon-reload
  systemctl --user enable \
    go2-livox.service \
    go2-l1.service \
    go2-fastlio.service \
    go2-lio-pgo.service \
    go2-lio-bridge.service \
    go2-scan.service \
    go2-sport-bridge.service \
    go2-wifi-bridge.service \
    go2-front-camera.service \
    go2-lowstate.service \
    go2-yolo-detector.service \
    go2-yolo-http.service >/dev/null
'

printf 'Go2 开机常驻服务已部署并启用。\n'
