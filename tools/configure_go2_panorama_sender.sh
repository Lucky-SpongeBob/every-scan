#!/usr/bin/env bash
# Select the working Go2 -> A4000 camera ingest route and configure the
# Insta360 camera-net sender container to use it.
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/go2_target_lib.sh
source "$SCRIPT_DIR/go2_target_lib.sh"

CONTAINER=${SCAN_PANORAMA_SENDER_CONTAINER:-insta360-camera-net}
IMAGE=${SCAN_PANORAMA_SENDER_IMAGE:-insta360-camera-net:aarch64}
A4000_HOST=${SCAN_PANORAMA_DIRECT_HOST:-${SCAN_PANORAMA_HOST:-10.126.56.7}}
A4000_PORT=${SCAN_PANORAMA_INGEST_TUNNEL_SERVER_PORT:-9998}
A4000_SSH_TARGET=${SCAN_PANORAMA_A4000_SSH_TARGET:-AnyaCoder@10.126.56.7}
REVERSE_PORT=${SCAN_PANORAMA_INGEST_TUNNEL_PORT:-19998}
UDP_BITRATE_BPS=${SCAN_PANORAMA_UDP_BITRATE_BPS:-8000000}
UDP_QUEUE_BYTES=${SCAN_PANORAMA_UDP_QUEUE_BYTES:-524288}
GO2_REMOTE_ROOT=${SCAN_REMOTE_ROOT:-/home/unitree/SCAN-Planner}
NTP_RESPONDER_SOURCE="$SCRIPT_DIR/panorama_ntp_responder.pl"
REMOTE_NTP_RESPONDER="$GO2_REMOTE_ROOT/tools/panorama_ntp_responder.pl"
PYTHON_EXECUTABLE=${SCAN_PYTHON:-/usr/bin/python3}
FORCE_RESTART=0

die() {
  printf '全景发送端: %s\n' "$*" >&2
  exit 1
}

while (($#)); do
  case "$1" in
    --force)
      FORCE_RESTART=1
      ;;
    --auto)
      ;;
    -h|--help)
      cat <<'EOF'
用法: configure_go2_panorama_sender.sh [--auto] [--force]

自动检查 Go2 到 A4000 的全景输入路径：
1. A4000 正在正常出流且发送容器运行时，保持当前可用路径；
2. 流不可用时，校园网直连 A4000:9998 可达则优先使用直连；
3. 否则切到工作站维护的 Go2:19998 反向 SSH 通道；
4. 仅在路径需要恢复、容器未运行或传入 --force 时重启发送容器。
EOF
      exit 0
      ;;
    *)
      die "未知参数: $1"
      ;;
  esac
  shift
done

[[ "$CONTAINER" =~ ^[A-Za-z0-9_.:-]+$ ]] || die "容器名称无效"
[[ "$IMAGE" =~ ^[A-Za-z0-9_.:/@-]+$ ]] || die "镜像名称无效"
[[ "$A4000_PORT" =~ ^[0-9]+$ ]] &&
  (( A4000_PORT >= 1 && A4000_PORT <= 65535 )) || \
  die "A4000 输入端口无效: $A4000_PORT"
[[ "$REVERSE_PORT" =~ ^[0-9]+$ ]] &&
  (( REVERSE_PORT >= 1 && REVERSE_PORT <= 65535 )) || \
  die "反向通道端口无效: $REVERSE_PORT"
[[ "$UDP_BITRATE_BPS" =~ ^[0-9]+$ ]] &&
  (( UDP_BITRATE_BPS >= 1000000 && UDP_BITRATE_BPS <= 30000000 )) || \
  die "全景 UDP 限速无效: $UDP_BITRATE_BPS (允许 1000000..30000000 bit/s)"
[[ "$UDP_QUEUE_BYTES" =~ ^[0-9]+$ ]] &&
  (( UDP_QUEUE_BYTES >= 65536 && UDP_QUEUE_BYTES <= 8388608 )) || \
  die "全景 UDP 队列上限无效: $UDP_QUEUE_BYTES"

resolve_go2_target || exit 1

ssh_options=(
  -o BatchMode=yes
  -o ConnectTimeout=5
  -o StrictHostKeyChecking=accept-new
)
ssh "${ssh_options[@]}" "$GO2_HOST" true >/dev/null || \
  die "无法 SSH 登录 $GO2_HOST"
[[ -f "$NTP_RESPONDER_SOURCE" ]] || \
  die "缺少全景本地对时脚本: $NTP_RESPONDER_SOURCE"
scp -q -o BatchMode=yes -o ConnectTimeout=5 \
  "$NTP_RESPONDER_SOURCE" \
  "$GO2_HOST:$REMOTE_NTP_RESPONDER" || \
  die "无法同步全景本地对时脚本到 Go2"

container_state=$(
  ssh "${ssh_options[@]}" "$GO2_HOST" \
    "docker inspect --format '{{.State.Running}}' $(printf '%q' "$CONTAINER") 2>/dev/null || true"
)
current_host=""
current_port=""
if [[ -n "$container_state" ]]; then
  current_env=$(
    ssh "${ssh_options[@]}" "$GO2_HOST" \
      "docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' $(printf '%q' "$CONTAINER")"
  )
  current_host=$(printf '%s\n' "$current_env" |
    sed -n 's/^STITCH_HOST=//p' | head -n 1)
  current_port=$(printf '%s\n' "$current_env" |
    sed -n 's/^STITCH_PORT=//p' | head -n 1)
fi

a4000_streaming=0
if health=$(
  ssh -o BatchMode=yes -o ConnectTimeout=5 \
    "$A4000_SSH_TARGET" \
    'curl -fsS --max-time 3 http://127.0.0.1:9999/health' \
    2>/dev/null
); then
  if printf '%s' "$health" | "$PYTHON_EXECUTABLE" -c '
import json
import sys
raise SystemExit(0 if json.load(sys.stdin).get("streaming") else 1)
' 2>/dev/null; then
    a4000_streaming=1
  fi
fi

remote_tcp_port_open() {
  local host=$1
  local port=$2
  ssh "${ssh_options[@]}" "$GO2_HOST" \
    "timeout 2 bash -c '</dev/tcp/$host/$port'" \
    >/dev/null 2>&1
}

remote_udp_port_listening() {
  local host=$1
  local port=$2
  ssh "${ssh_options[@]}" "$GO2_HOST" \
    "ss -H -lun | awk '{print \$4}' | grep -Eq '^${host//./\\.}:${port}$'" \
    >/dev/null 2>&1
}

a4000_udp_port_listening() {
  ssh -o BatchMode=yes -o ConnectTimeout=5 \
    "$A4000_SSH_TARGET" \
    "ss -H -lun | awk '{print \$4}' | grep -Eq ':${A4000_PORT}$'" \
    >/dev/null 2>&1
}

go2_can_reach_a4000() {
  ssh "${ssh_options[@]}" "$GO2_HOST" \
    "ping -c 1 -W 1 $(printf '%q' "$A4000_HOST")" \
    >/dev/null 2>&1
}

desired_host=""
desired_port=""
desired_route=""
direct_ready=0
if a4000_udp_port_listening && go2_can_reach_a4000; then
  direct_ready=1
elif remote_tcp_port_open "$A4000_HOST" "$A4000_PORT"; then
  direct_ready=1
fi

reverse_ready=0
if remote_udp_port_listening "127.0.0.1" "$REVERSE_PORT" ||
  remote_tcp_port_open "127.0.0.1" "$REVERSE_PORT"; then
  reverse_ready=1
fi

current_route_preferred=0
if [[ "$a4000_streaming" == "1" &&
      "$container_state" == "true" &&
      "$FORCE_RESTART" == "0" ]]; then
  if (( direct_ready == 1 )); then
    if [[ "$current_host" == "$A4000_HOST" &&
          "$current_port" == "$A4000_PORT" ]]; then
      current_route_preferred=1
    fi
  else
    current_route_preferred=1
  fi
fi

if (( current_route_preferred == 1 )); then
  printf '全景相机发送端运行正常，当前路径: %s:%s\n' \
    "$current_host" "$current_port"
  exit 0
fi

if (( direct_ready == 1 )); then
  desired_host=$A4000_HOST
  desired_port=$A4000_PORT
  desired_route="校园网直连"
elif (( reverse_ready == 1 )); then
  desired_host="127.0.0.1"
  desired_port=$REVERSE_PORT
  desired_route="工作站反向 SSH 通道"
else
  die "A4000 直连与 Go2 反向通道均不可达；请先启动全景隧道"
fi

ssh "${ssh_options[@]}" "$GO2_HOST" \
  "docker image inspect $(printf '%q' "$IMAGE") >/dev/null 2>&1" || \
  die "Go2 缺少 Insta360 发送端镜像 $IMAGE"

backup_name="${CONTAINER}-backup-$(date +%Y%m%d-%H%M%S)-$$"
printf '配置全景相机发送端使用%s: %s:%s\n' \
  "$desired_route" "$desired_host" "$desired_port"

remote_script=$(cat <<REMOTE
set -Eeuo pipefail
container=$(printf '%q' "$CONTAINER")
backup=$(printf '%q' "$backup_name")
image=$(printf '%q' "$IMAGE")
new_host=$(printf '%q' "$desired_host")
new_port=$(printf '%q' "$desired_port")
udp_bitrate_bps=$(printf '%q' "$UDP_BITRATE_BPS")
udp_queue_bytes=$(printf '%q' "$UDP_QUEUE_BYTES")
ntp_script=$(printf '%q' "$REMOTE_NTP_RESPONDER")

had_old=0
if docker inspect "\$container" >/dev/null 2>&1; then
  had_old=1
  docker update --restart=no "\$container" >/dev/null 2>&1 || true
  docker stop -t 5 "\$container" >/dev/null 2>&1 || true
  docker rename "\$container" "\$backup"
fi

if ! docker run -d --name "\$container" --restart always --privileged --network host -e CAMERA_NET_DEBUG=1 -e STITCH_HOST="\$new_host" -e STITCH_PORT="\$new_port" -e CAMERA_IN_CAMERA_STITCH=0 -e CAMERA_NET_UDP_BITRATE_BPS="\$udp_bitrate_bps" -e CAMERA_NET_QUEUE_BYTES="\$udp_queue_bytes" -v /dev:/dev -v /dev/bus/usb:/dev/bus/usb -v "\$ntp_script:/tmp/scan_ntp_responder.pl:ro" "\$image" >/dev/null; then
  if (( had_old == 1 )); then
    docker rename "\$backup" "\$container" >/dev/null 2>&1 || true
    docker update --restart=always "\$container" >/dev/null 2>&1 || true
    docker start "\$container" >/dev/null 2>&1 || true
  fi
  exit 1
fi

for _ in {1..20}; do
  if [[ "\$(docker inspect --format '{{.State.Running}}' "\$container")" == "true" ]]; then
    break
  fi
  sleep 0.25
done

if [[ "\$(docker inspect --format '{{.State.Running}}' "\$container")" != "true" ]]; then
  exit 1
fi

if [[ "\$new_host" == "127.0.0.1" ]]; then
  docker exec "\$container" sh -c \
    'grep -q ntp.aliyun.com /etc/hosts || echo "127.0.0.1 ntp.aliyun.com" >> /etc/hosts'
  docker exec -d "\$container" sh -c \
    'while true; do perl /tmp/scan_ntp_responder.pl; sleep 1; done'
fi
exit 0
REMOTE
)

ssh "${ssh_options[@]}" "$GO2_HOST" bash -s <<<"$remote_script" || \
  die "Insta360 发送容器重启失败"

printf '全景相机发送端已切换到%s: %s:%s\n' \
  "$desired_route" "$desired_host" "$desired_port"
