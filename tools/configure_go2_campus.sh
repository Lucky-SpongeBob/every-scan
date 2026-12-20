#!/usr/bin/env bash
# Installs the campus portal login helper on Go2 and enables a user timer that
# silently renews the session. Credentials are prompted once and transferred
# over SSH stdin into a mode-0600 file; they are never stored in the repository.
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/go2_target_lib.sh
source "$SCRIPT_DIR/go2_target_lib.sh"

REMOTE_HOME=${SCAN_REMOTE_HOME:-/home/unitree}
FORCE_CONFIGURE=0
DEPLOY_ONLY=0

die() {
  printf '错误: %s\n' "$*" >&2
  exit 1
}

while (($#)); do
  case "$1" in
    --configure)
      FORCE_CONFIGURE=1
      ;;
    --deploy-only)
      DEPLOY_ONLY=1
      ;;
    -h|--help)
      cat <<'EOF'
用法: configure_go2_campus.sh [--configure] [--deploy-only]

部署 Go2 校园网自动认证脚本和 systemd 用户定时器。
已有凭据时直接复用；--configure 会要求重新输入账号和密码。
--deploy-only 只部署服务，不在这里等待自动认证结果。
EOF
      exit 0
      ;;
    *)
      die "未知参数: $1"
      ;;
  esac
  shift
done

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

config_path="$REMOTE_HOME/.config/bjtu-campus-portal.conf"
need_credentials=$FORCE_CONFIGURE
if (( FORCE_CONFIGURE == 0 && DEPLOY_ONLY == 0 )) &&
  ! ssh "${ssh_options[@]}" "$GO2_HOST" test -s "$config_path"; then
  need_credentials=1
fi

if (( need_credentials == 1 )); then
  [[ -t 0 ]] || die "需要终端输入校园网账号密码；请运行 ./run_project.sh --configure-campus"
  printf '配置 Go2 校园网自动认证（密码输入时不回显）\n'
  read -r -p '校园网账号: ' campus_user
  read -r -s -p '校园网密码: ' campus_pass
  printf '\n'
  [[ -n "$campus_user" && -n "$campus_pass" ]] || die "账号或密码为空"

  printf '%s\n%s\n' "$campus_user" "$campus_pass" |
    ssh "${ssh_options[@]}" "$GO2_HOST" \
      "umask 077; mkdir -p $(printf '%q' "$REMOTE_HOME/.config"); cat > $(printf '%q' "$config_path"); chmod 600 $(printf '%q' "$config_path")"
  unset campus_pass
  printf '凭据已保存到 Go2 本机（仅 unitree 用户可读）。\n'
fi

printf '部署校园网自动认证服务...\n'
ssh "${ssh_options[@]}" "$GO2_HOST" \
  "mkdir -p $(printf '%q' "$REMOTE_HOME/.local/bin") $(printf '%q' "$REMOTE_HOME/.config/systemd/user")"
scp "${scp_options[@]}" \
  "$SCRIPT_DIR/go2_campus_portal.sh" \
  "$GO2_HOST:$REMOTE_HOME/.local/bin/bjtu-campus-portal.sh"
scp "${scp_options[@]}" \
  "$SCRIPT_DIR/systemd/bjtu-campus-portal.service" \
  "$GO2_HOST:$REMOTE_HOME/.config/systemd/user/bjtu-campus-portal.service"
scp "${scp_options[@]}" \
  "$SCRIPT_DIR/systemd/bjtu-campus-portal.timer" \
  "$GO2_HOST:$REMOTE_HOME/.config/systemd/user/bjtu-campus-portal.timer"

ssh "${ssh_options[@]}" "$GO2_HOST" \
  "chmod 755 $(printf '%q' "$REMOTE_HOME/.local/bin/bjtu-campus-portal.sh")"

# The campus uplink must auto-connect after a Go2 power cycle. Verify the
# persistent NetworkManager setting without requiring elevated privileges.
autoconnect=$(ssh "${ssh_options[@]}" "$GO2_HOST" \
  'nmcli -g connection.autoconnect connection show go2-uplink 2>/dev/null || true')
if [[ "$autoconnect" != "yes" ]]; then
  if ssh "${ssh_options[@]}" "$GO2_HOST" \
    'nmcli connection modify go2-uplink connection.autoconnect yes' \
    >/dev/null 2>&1; then
    printf '已启用 Go2 go2-uplink 开机自动连接。\n'
  else
    printf '警告: unitree 用户无权修改 go2-uplink 自动连接；认证脚本仍会尽力拉起，但系统级开机连接由 NetworkManager 配置决定。\n' >&2
  fi
fi

linger=$(ssh "${ssh_options[@]}" "$GO2_HOST" \
  'loginctl show-user "$USER" -p Linger --value 2>/dev/null || true')
if [[ "$linger" != "yes" ]]; then
  ssh "${ssh_options[@]}" "$GO2_HOST" \
    'loginctl enable-linger "$USER" >/dev/null 2>&1 || true'
  linger=$(ssh "${ssh_options[@]}" "$GO2_HOST" \
    'loginctl show-user "$USER" -p Linger --value 2>/dev/null || true')
fi
[[ "$linger" == "yes" ]] || \
  printf '警告: Go2 用户 linger 未开启；注销桌面后定时自动认证可能停止。\n' >&2

ssh "${ssh_options[@]}" "$GO2_HOST" '
  systemctl --user daemon-reload
  systemctl --user disable bjtu-campus-portal.service >/dev/null 2>&1 || true
  systemctl --user enable --now bjtu-campus-portal.timer >/dev/null
  systemctl --user restart bjtu-campus-portal.timer
'

if (( DEPLOY_ONLY == 1 )); then
  printf '校园网自动认证服务已部署。\n'
  exit 0
fi

printf '验证校园网自动认证...\n'
ssh "${ssh_options[@]}" "$GO2_HOST" \
  "$REMOTE_HOME/.local/bin/bjtu-campus-portal.sh"
printf '校园网免密自动认证已启用，Go2 将每 60 秒检查并自动续登。\n'
