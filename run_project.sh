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
管理，断电重启后自动恢复。启动时先自动连接并认证校园网；如果自动认证
失败，会在工作站打开真实校园网登录页，登录成功后项目自动继续。

选项:
  --configure-campus  重新输入并保存校园网账号密码
  --configure-only    只配置 Go2，不启动工作站项目
  -h, --help          显示帮助

可用 --configure-campus 把账号密码保存在 Go2 本机的 0600 文件中，让定时
器自动续登。没有保存凭据或自动认证失败时，会直接打开手动登录页面。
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
configure_args+=(--deploy-only)

"$ROOT/tools/configure_go2_campus.sh" "${configure_args[@]}"
"$ROOT/tools/configure_go2_services.sh"
if (( configure_only == 1 )); then
  exit 0
fi

printf 'Go2 校园网与开机常驻服务已部署，开始认证并启动工作站项目...\n'
exec "$ROOT/tools/start_scan_stack.sh" --restart --resident-go2
