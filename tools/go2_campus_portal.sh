#!/usr/bin/env bash
# Runs on Go2. Re-authenticates the campus network only when the portal session
# is offline. Credentials stay in a local mode-0600 file and are never printed.
set -Eeuo pipefail

CONFIG_FILE=${BJTU_CAMPUS_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/bjtu-campus-portal.conf}
INTERFACE=${BJTU_CAMPUS_INTERFACE:-wlan1}
CHECK_URL=${BJTU_CAMPUS_CHECK_URL:-http://connectivitycheck.gstatic.com/generate_204}
PORTAL_URL=${BJTU_CAMPUS_PORTAL_URL:-http://login.bjtu.edu.cn/drcom/login}
FORCE_LOGIN=0

case "${1:-}" in
  --force)
    FORCE_LOGIN=1
    ;;
  ""|--check)
    ;;
  *)
    printf '用法: %s [--force]\n' "$0" >&2
    exit 2
    ;;
esac

die() {
  printf '校园网自动认证: %s\n' "$*" >&2
  exit 1
}

ip_bin=/usr/sbin/ip
[[ -x "$ip_bin" ]] || ip_bin=$(command -v ip || true)
[[ -n "$ip_bin" ]] || die "找不到 ip 命令"

# NetworkManager may need a minute after boot before wlan1 has an IPv4
# address. Keep waiting so the boot-time timer does not fail permanently.
for _ in {1..30}; do
  if "$ip_bin" -4 -o addr show dev "$INTERFACE" 2>/dev/null | grep -q 'inet '; then
    break
  fi
  sleep 2
done
"$ip_bin" -4 -o addr show dev "$INTERFACE" 2>/dev/null | grep -q 'inet ' || \
  die "$INTERFACE 未获取 IPv4 地址"

curl_options=(
  --interface "$INTERFACE"
  --noproxy "*"
  --silent
  --show-error
  --connect-timeout 5
  --max-time 12
)

# 0 = authenticated, 1 = unauthenticated portal advertises its login page,
# 2 = network unavailable or an unexpected response.
probe_network() {
  local output code body
  if ! output=$(curl "${curl_options[@]}" \
    -w $'\n%{http_code}' "$CHECK_URL" 2>/dev/null); then
    return 2
  fi
  code=${output##*$'\n'}
  body=${output%$'\n'*}
  if [[ "$code" == "204" ]]; then
    return 0
  fi
  if [[ "$code" == "200" ]] &&
    [[ "$body" == *"login.bjtu.edu.cn"* ||
       "$body" == *"Authentication is required"* ]]; then
    return 1
  fi
  return 2
}

probe_state=0
probe_network || probe_state=$?
if (( probe_state == 0 && FORCE_LOGIN == 0 )); then
  printf '校园网已在线\n'
  exit 0
fi
if (( probe_state == 2 )); then
  die "无法识别校园网门户状态，请检查 $INTERFACE 和网关"
fi

if [[ ! -r "$CONFIG_FILE" ]]; then
  die "缺少凭据文件 $CONFIG_FILE；请在工作站运行 ./run_project.sh --configure-campus"
fi

{
  IFS= read -r bjtu_user || true
  IFS= read -r bjtu_pass || true
} <"$CONFIG_FILE"

[[ -n "${bjtu_user:-}" && -n "${bjtu_pass:-}" ]] || \
  die "凭据文件为空；请运行 ./run_project.sh --configure-campus"

timestamp=$(date +%s%3N)
callback="dr${timestamp}"

# Match the browser's Dr.COM JSONP request. The password is supplied through
# stdin to curl, so it does not appear in the process argument list.
if ! login_response=$(
  printf '%s' "$bjtu_pass" |
    curl "${curl_options[@]}" -G \
        --data-urlencode "callback=$callback" \
        --data-urlencode "DDDDD=$bjtu_user" \
        --data-urlencode "upass@-" \
        --data-urlencode "0MKKey=123456" \
        --data-urlencode "R1=0" \
        --data-urlencode "R2=0" \
        --data-urlencode "R3=0" \
        --data-urlencode "R6=0" \
        --data-urlencode "para=00" \
        --data-urlencode "v6ip=" \
        --data-urlencode "terminal_type=1" \
        --data-urlencode "lang=zh-cn" \
        --data-urlencode "jsVersion=4.X" \
        --data-urlencode "v=1" \
        --data-urlencode "_=$timestamp" \
        "$PORTAL_URL"
); then
  die "登录请求失败，请检查校园网链路"
fi

read -r login_outcome < <(
  printf '%s' "$login_response" | /usr/bin/python3 -c '
import json
import re
import sys

raw = sys.stdin.read()
match = re.search(r"\((\{.*\})\)\s*;?\s*$", raw, re.S)
candidate = match.group(1) if match else raw
try:
    payload = json.loads(candidate)
except Exception:
    print("invalid")
    raise SystemExit

result = str(payload.get("result", "")).lower()
message = str(payload.get("msga", "")).lower()
ret_code = str(payload.get("ret_code", ""))
if result in {"1", "ok"}:
    print("success")
elif message == "clientip online" or ret_code == "2":
    print("online")
else:
    print("failed")
'
)

if [[ "$login_outcome" == "online" ]] && (( probe_state == 0 )); then
  printf '校园网凭据有效，当前已在线\n'
  exit 0
fi
if [[ "$login_outcome" == "invalid" ]]; then
  die "门户返回了无法识别的结果"
fi
if [[ "$login_outcome" == "failed" ]]; then
  die "认证被拒；请运行 ./run_project.sh --configure-campus 更新账号密码"
fi

for _ in {1..8}; do
  sleep 1
  probe_state=0
  probe_network || probe_state=$?
  if (( probe_state == 0 )); then
    printf '校园网自动认证成功\n'
    exit 0
  fi
done

die "登录请求已发送，但网络仍未恢复"
