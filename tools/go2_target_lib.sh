#!/usr/bin/env bash
# Shared Go2 SSH target discovery for workstation-side launch helpers.

resolve_go2_target() {
  if [[ -n "${GO2_HOST:-}" ]]; then
    if [[ -z "${GO2_WIFI_HOST:-}" ]]; then
      GO2_WIFI_HOST=${GO2_HOST#*@}
    fi
    export GO2_HOST GO2_WIFI_HOST
    return 0
  fi

  if [[ -n "${GO2_WIFI_HOST:-}" ]]; then
    GO2_HOST=unitree@$GO2_WIFI_HOST
    export GO2_HOST GO2_WIFI_HOST
    return 0
  fi

  local candidate seen=" "
  local -a candidates=(
    192.168.76.1
    192.168.77.18
  )
  local gateway
  while IFS= read -r gateway; do
    [[ -n "$gateway" ]] && candidates+=("$gateway")
  done < <(
    ip -4 route show default 2>/dev/null |
      awk '{for (i = 1; i <= NF; i++) if ($i == "via") print $(i + 1)}'
  )

  for candidate in "${candidates[@]}"; do
    [[ "$seen" == *" $candidate "* ]] && continue
    seen+="$candidate "
    if ssh \
      -o BatchMode=yes \
      -o ConnectTimeout=2 \
      -o StrictHostKeyChecking=accept-new \
      "unitree@$candidate" true >/dev/null 2>&1; then
      GO2_WIFI_HOST=$candidate
      GO2_HOST=unitree@$candidate
      export GO2_HOST GO2_WIFI_HOST
      return 0
    fi
  done

  printf '错误: 找不到可 SSH 登录的 Go2；请先连接机器人热点，或设置 GO2_HOST/GO2_WIFI_HOST。\n' >&2
  return 1
}
