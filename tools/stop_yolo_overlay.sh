#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/stack_lib.sh
source "$SCRIPT_DIR/stack_lib.sh"

printf '停止 Go2 YOLO 服务...\n'
if ssh -o ConnectTimeout=5 "$GO2_HOST" true; then
  ssh "$GO2_HOST" bash -s <<'EOF'
pkill -TERM -f 'detection_http\.py' 2>/dev/null || true
pkill -TERM -f '[y]olo_trt' 2>/dev/null || true
sleep 1
pkill -KILL -f 'detection_http\.py' 2>/dev/null || true
pkill -KILL -f '[y]olo_trt' 2>/dev/null || true
EOF
else
  printf '错误: 无法 SSH 连接 %s；远端 YOLO 未清理\n' "$GO2_HOST" >&2
  exit 1
fi

printf 'Go2 YOLO 检测服务已停止。\n'
