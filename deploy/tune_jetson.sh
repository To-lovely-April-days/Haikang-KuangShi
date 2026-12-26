#!/usr/bin/env bash
# Jetson 开机调优：最高性能模式、锁频、相机网口巨帧、接收缓冲。
# 由 oresorter-tune.service 以 root 运行；也可手动执行。所有步骤失败不致命（记录后继续）。
set -u
CAM_IF="${ORESORTER_CAM_IF:-}"          # 相机直连网口名；为空时按 192.168.10.x 地址自动查找
log() { echo "[tune] $*"; }

# 功率档：切到本机最高的一档。档位编号各型号不一样（Orin Nano Super 上 0 是 15W、2 才是 MAXN_SUPER），
# 所以按名字在 /etc/nvpmodel.conf 里找：先 MAXN_SUPER，再 MAXN；都没有就不动。
# 要指定别的档：环境变量 ORESORTER_POWER_MODE=编号（如 0）。
# 切档会把 jetson_clocks 的锁频冲掉，所以必须先切档、后锁频（下面的顺序不能反）。
if command -v nvpmodel >/dev/null 2>&1; then
  MODE_ID="${ORESORTER_POWER_MODE:-}"
  MODE_NAME=""
  NVP_CONF="${ORESORTER_NVPMODEL_CONF:-/etc/nvpmodel.conf}"
  if [ -z "$MODE_ID" ] && [ -r "$NVP_CONF" ]; then
    for name in MAXN_SUPER MAXN; do
      MODE_ID=$(sed -n "s/^< *POWER_MODEL *ID=\([0-9][0-9]*\) *NAME=$name *>.*/\1/p" "$NVP_CONF" | head -n 1)
      if [ -n "$MODE_ID" ]; then MODE_NAME="$name"; break; fi
    done
  fi
  CUR=$(nvpmodel -q 2>/dev/null | sed -n 's/^NV Power Mode: *//p' | head -n 1)
  CUR_ID=$(nvpmodel -q 2>/dev/null | sed -n '/^[0-9][0-9]*$/p' | head -n 1)
  if [ -z "$MODE_ID" ]; then
    log "没找到 MAXN_SUPER / MAXN 档，功率档不动（当前 ${CUR:-未知}）"
  elif [ "$CUR_ID" = "$MODE_ID" ]; then
    log "功率档已是 ${CUR:-$MODE_ID}"
  else
    # 标准输入接空：个别档位切换会问"是否重启"，开机时没人回答，让它直接放弃而不是卡住
    nvpmodel -m "$MODE_ID" </dev/null >/dev/null 2>&1 || true
    NOW=$(nvpmodel -q 2>/dev/null | sed -n 's/^NV Power Mode: *//p' | head -n 1)
    NOW_ID=$(nvpmodel -q 2>/dev/null | sed -n '/^[0-9][0-9]*$/p' | head -n 1)
    if [ "$NOW_ID" = "$MODE_ID" ]; then
      log "功率档 ${CUR:-未知} → ${NOW:-${MODE_NAME:-$MODE_ID}}"
    else
      log "功率档没有切过去（想切到 ${MODE_NAME:-$MODE_ID}，当前 ${NOW:-未知}），可能要重启一次才生效"
    fi
  fi
fi
if command -v jetson_clocks >/dev/null 2>&1; then
  jetson_clocks && log "jetson_clocks OK" || log "jetson_clocks 失败（忽略）"
fi

if [ -z "$CAM_IF" ]; then
  CAM_IF=$(ip -o -4 addr show | awk '/192\.168\.10\./ {print $2; exit}')
fi
if [ -n "$CAM_IF" ]; then
  ip link set dev "$CAM_IF" mtu 9000 && log "$CAM_IF mtu 9000 OK" || log "$CAM_IF 设置 MTU 失败（交换机/网卡可能不支持巨帧）"
  # 增大网卡环形缓冲（若驱动支持）
  if command -v ethtool >/dev/null 2>&1; then
    ethtool -G "$CAM_IF" rx 4096 2>/dev/null && log "$CAM_IF rx ring 4096" || true
  fi
else
  log "未找到相机网口（192.168.10.x），跳过 MTU 设置"
fi

if [ -f /etc/sysctl.d/90-oresorter.conf ]; then
  sysctl -q -p /etc/sysctl.d/90-oresorter.conf && log "sysctl OK" || log "sysctl 失败（忽略）"
fi
exit 0
