#!/usr/bin/env bash
# Ensure Go2 campus authentication. If automatic login cannot complete, open
# the real campus portal through a temporary SSH SOCKS5 tunnel and wait for
# the user to finish logging in before returning control to the launcher.
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/go2_target_lib.sh
source "$SCRIPT_DIR/go2_target_lib.sh"

REMOTE_HOME=${SCAN_REMOTE_HOME:-/home/unitree}
REMOTE_HELPER="$REMOTE_HOME/.local/bin/bjtu-campus-portal.sh"
LOCAL_LOG_DIR=${SCAN_LOCAL_LOG_DIR:-/tmp/scan_planner_local_logs}
LOGIN_TIMEOUT=${SCAN_CAMPUS_LOGIN_TIMEOUT:-900}
PYTHON_EXECUTABLE=${SCAN_PYTHON:-/usr/bin/python3}

die() {
  printf '校园网登录: %s\n' "$*" >&2
  exit 1
}

[[ "$LOGIN_TIMEOUT" =~ ^[0-9]+$ ]] && (( LOGIN_TIMEOUT > 0 )) || \
  die "SCAN_CAMPUS_LOGIN_TIMEOUT 必须是正整数"

resolve_go2_target || exit 1

ssh_options=(
  -o BatchMode=yes
  -o ConnectTimeout=5
  -o StrictHostKeyChecking=accept-new
)
ssh "${ssh_options[@]}" "$GO2_HOST" true >/dev/null || \
  die "无法 SSH 登录 $GO2_HOST"

mkdir -p "$LOCAL_LOG_DIR"
ssh "${ssh_options[@]}" "$GO2_HOST" \
  "mkdir -p $(printf '%q' "$(dirname "$REMOTE_HELPER")")"
scp -q -o BatchMode=yes -o ConnectTimeout=5 \
  "$SCRIPT_DIR/go2_campus_portal.sh" \
  "$GO2_HOST:$REMOTE_HELPER" || \
  die "无法同步 Go2 校园网认证脚本"
ssh "${ssh_options[@]}" "$GO2_HOST" \
  "chmod 755 $(printf '%q' "$REMOTE_HELPER")"

run_remote_helper() {
  local mode=${1:-}
  if [[ -n "$mode" ]]; then
    ssh "${ssh_options[@]}" "$GO2_HOST" \
      "$(printf '%q %q' "$REMOTE_HELPER" "$mode")"
  else
    ssh "${ssh_options[@]}" "$GO2_HOST" \
      "$(printf '%q' "$REMOTE_HELPER")"
  fi
}

tunnel_pid=""
cleanup() {
  if [[ -n "$tunnel_pid" ]] && kill -0 "$tunnel_pid" 2>/dev/null; then
    kill "$tunnel_pid" 2>/dev/null || true
    wait "$tunnel_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

set +e
auto_output=$(run_remote_helper 2>&1)
auto_status=$?
set -e
if (( auto_status == 0 )); then
  printf '%s\n' "$auto_output"
  exit 0
fi

printf '%s\n' "$auto_output" >&2
printf '校园网自动认证未完成，正在准备手动登录页面...\n' >&2

socks_port=${SCAN_CAMPUS_SOCKS_PORT:-}
if [[ -z "$socks_port" ]]; then
  socks_port=$(
    "$PYTHON_EXECUTABLE" -c '
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
'
  )
fi
[[ "$socks_port" =~ ^[0-9]+$ ]] &&
  (( socks_port >= 1 && socks_port <= 65535 )) || \
  die "SOCKS5 端口无效: $socks_port"

tunnel_log="$LOCAL_LOG_DIR/campus_login_socks.log"
: >"$tunnel_log"
ssh -N -D "127.0.0.1:$socks_port" \
  -o BatchMode=yes \
  -o ControlMaster=no \
  -o ControlPath=none \
  -o ConnectTimeout=5 \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 \
  -o ServerAliveCountMax=3 \
  "$GO2_HOST" >"$tunnel_log" 2>&1 &
tunnel_pid=$!

tunnel_ready=0
for _ in {1..50}; do
  if ! kill -0 "$tunnel_pid" 2>/dev/null; then
    break
  fi
  if "$PYTHON_EXECUTABLE" -c '
import socket
import sys
s = socket.socket()
s.settimeout(0.25)
try:
    s.connect(("127.0.0.1", int(sys.argv[1])))
finally:
    s.close()
' "$socks_port" 2>/dev/null; then
    tunnel_ready=1
    break
  fi
  sleep 0.2
done
if (( tunnel_ready == 0 )); then
  tail -n 40 "$tunnel_log" >&2 2>/dev/null || true
  die "无法建立工作站到 Go2 的 SOCKS5 登录通道"
fi

set +e
portal_output=$(run_remote_helper --login-url 2>&1)
portal_status=$?
set -e
portal_url=$(
  printf '%s\n' "$portal_output" |
    sed -n '/^https\{0,1\}:\/\//{p;q;}'
)
if (( portal_status != 0 )) || [[ -z "$portal_url" ]]; then
  printf '%s\n' "$portal_output" >&2
  die "无法取得校园网登录页地址"
fi

printf '正在打开校园网登录页（仅本例浏览器使用 Go2 SOCKS5 通道）...\n'
if ! "$PYTHON_EXECUTABLE" "$SCRIPT_DIR/campus_portal_browser.py" \
  --proxy-host 127.0.0.1 \
  --proxy-port "$socks_port" \
  --url "$portal_url"; then
  die "无法打开校园网登录界面"
fi

printf '请在弹出的浏览器中完成登录；检测到 Go2 已联网后项目会自动继续。\n'
deadline=$((SECONDS + LOGIN_TIMEOUT))
while (( SECONDS < deadline )); do
  sleep 2
  if run_remote_helper --check >/dev/null 2>&1; then
    # Give the browser a moment to finish the portal's success redirect before
    # the temporary SOCKS5 tunnel is closed.
    sleep 2
    printf '校园网手动登录成功，继续启动项目。\n'
    exit 0
  fi
done

die "等待校园网手动登录超时（${LOGIN_TIMEOUT}s）；重新启动项目会再次打开登录页"
