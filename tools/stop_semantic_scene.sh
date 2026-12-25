#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/stack_lib.sh
source "$SCRIPT_DIR/stack_lib.sh"

stop_local_pgids "Semantic segmentation" \
  '(semantic_scene|cpu_service|tensorrt_service)\.py'

# 机械狗充电或关机时不能阻塞工作站侧的完整清理。使用非交互 SSH 并设置
# 最短连接超时；只有远端可达时才尝试停止 Go2 上的语义服务。
if timeout --kill-after=1s 5s ssh \
  -o BatchMode=yes \
  -o ConnectTimeout=2 \
  -o ConnectionAttempts=1 \
  "$GO2_HOST" \
  "pkill -TERM -f '[t]ensorrt_service\.py' 2>/dev/null || true" \
  </dev/null >/dev/null 2>&1; then
  printf '  Go2 semantic segmentation: 已清理\n'
else
  printf '  Go2 semantic segmentation: 机械狗不可达，跳过远端清理\n'
fi
