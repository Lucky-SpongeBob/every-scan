#!/usr/bin/env bash
# One-command launcher for the complete real-robot project.
set -Eeuo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/go2_target_lib.sh
source "$ROOT/tools/go2_target_lib.sh"

reconfigure_campus=0
configure_only=0

die() {
  printf '错误: %s\n' "$*" >&2
  exit 1
}

while (($#)); do
  case "$1" in
    --configure-campus)
      reconfigure_campus=1
      ;;
    --configure-only)
      configure_only=1
      ;;
    -h|--help)
      cat <<'EOF'
用法: ./run_project.sh [选项]

一键配置 Go2 的校园网自动认证和开机常驻导航服务，再启动工作站显示、
VLM 与 RViz。Go2 的雷达、LIO、SCAN、速度桥和前置相机由 systemd 用户服务
管理，断电重启后自动恢复。

选项:
  --configure-campus  重新输入并保存校园网账号密码
  --configure-only    只配置 Go2，不启动工作站项目
  -h, --help          显示帮助

首次运行会提示输入一次校园网账号与密码；密码输入不回显，只保存在 Go2
本机的 0600 文件中。之后定时器会自动检测并续登校园网。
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

configure_args=()
if (( reconfigure_campus == 1 )); then
  configure_args+=(--configure)
fi

"$ROOT/tools/configure_go2_campus.sh" "${configure_args[@]}"
"$ROOT/tools/configure_go2_services.sh"
if (( configure_only == 1 )); then
  exit 0
fi

printf 'Go2 校园网与开机常驻服务已就绪，开始启动工作站项目...\n'
exec "$ROOT/tools/start_scan_stack.sh" --restart --resident-go2
