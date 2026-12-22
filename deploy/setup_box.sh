#!/usr/bin/env bash
# 算力盒就地配置：把当前目录的程序设为开机自启动（systemd），可选配置相机网口。
# 与 install_jetson.sh 的区别：不复制代码、不重建虚拟环境，直接使用本目录下已装好依赖的 .venv，
# 适合"解压覆盖更新后重新生效"。可重复执行。
#
# 用法（在程序目录下）：
#   sudo bash deploy/setup_box.sh                      # 设为开机自启动并立即启动
#   sudo bash deploy/setup_box.sh --camera-if auto     # 同时把空闲的那个网口配置成相机网口
#   sudo bash deploy/setup_box.sh --camera-if enP1p1s0 # 指定相机网口
# 选项：--config FILE（默认 config/jetson.yaml）  --camera-host-ip CIDR（默认 192.168.10.1/24）  --no-start
set -euo pipefail

APP_DIR=$(cd "$(dirname "$0")/.." && pwd)
VENV_PY="$APP_DIR/.venv/bin/python"
CONFIG="$APP_DIR/config/jetson.yaml"
CAMERA_IF=""
CAMERA_HOST_IP="192.168.10.1/24"
START=1
SERVICE_USER="${SUDO_USER:-$(id -un)}"

while [ $# -gt 0 ]; do
  case "$1" in
    --config) CONFIG=$(cd "$(dirname "$2")" && pwd)/$(basename "$2"); shift 2 ;;
    --camera-if) CAMERA_IF="$2"; shift 2 ;;
    --camera-host-ip) CAMERA_HOST_IP="$2"; shift 2 ;;
    --user) SERVICE_USER="$2"; shift 2 ;;
    --no-start) START=0; shift ;;
    *) echo "未知参数 $1"; exit 2 ;;
  esac
done

log() { echo -e "\033[1;32m[setup]\033[0m $*"; }
warn() { echo -e "\033[1;33m[setup]\033[0m $*"; }
die() { echo -e "\033[1;31m[setup]\033[0m $*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || die "请用 sudo 运行"
case "$APP_DIR" in *" "*) die "程序目录路径不能含空格：$APP_DIR" ;; esac
[ -x "$VENV_PY" ] || die "找不到 $VENV_PY。请先在本目录建好虚拟环境并装好依赖。"
[ -f "$CONFIG" ] || die "找不到配置文件 $CONFIG"
SERVICE_GROUP=$(id -gn "$SERVICE_USER")

log "程序目录 $APP_DIR ，运行用户 $SERVICE_USER ，配置 $CONFIG"
"$VENV_PY" -c "import torch, cv2, fastapi" 2>/dev/null || die "虚拟环境缺少依赖（torch / opencv / fastapi），请先装好再运行。"

DATA_DIR=$(cd "$APP_DIR" && "$VENV_PY" -c "import sys; from oresorter.config import load; print(load(sys.argv[1]).system.data_dir)" "$CONFIG")
log "数据目录 $DATA_DIR"
mkdir -p "$DATA_DIR"
chown -R "$SERVICE_USER:$SERVICE_GROUP" "$DATA_DIR"

# ---- 相机网口（可选）----
if [ -n "$CAMERA_IF" ]; then
  command -v nmcli >/dev/null || die "没有 nmcli，无法配置网口"
  if [ "$CAMERA_IF" = "auto" ]; then
    # 候选 = 全部有线网口，去掉已经有 192.168.1.x 地址（连电脑 / 交换机）的那个
    CANDS=()
    while IFS=: read -r dev type; do
      [ "$type" = "ethernet" ] || continue
      # Jetson 的 USB 虚拟网卡（usb0 / usb1）也报 ethernet，只认真正的有线网口
      case "$dev" in en* | eth*) ;; *) continue ;; esac
      if ip -4 -o addr show dev "$dev" 2>/dev/null | grep -q " 192\.168\.1\."; then continue; fi
      CANDS+=("$dev")
    done < <(nmcli -t -f DEVICE,TYPE device)
    [ "${#CANDS[@]}" -eq 1 ] || die "无法自动确定相机网口（候选：${CANDS[*]:-无}）。请用 --camera-if 网口名 指定，网口名见 nmcli device status。"
    CAMERA_IF="${CANDS[0]}"
  fi
  log "相机网口 $CAMERA_IF → $CAMERA_HOST_IP，巨帧 MTU 9000（该网口不再自动获取地址，不能再用来上网）"
  if nmcli -t -f NAME connection show | grep -qx camera; then
    nmcli connection modify camera connection.interface-name "$CAMERA_IF" ipv4.method manual ipv4.addresses "$CAMERA_HOST_IP" \
      ipv4.gateway "" ipv6.method ignore 802-3-ethernet.mtu 9000 connection.autoconnect yes connection.autoconnect-priority 100
  else
    nmcli connection add type ethernet ifname "$CAMERA_IF" con-name camera ipv4.method manual ipv4.addresses "$CAMERA_HOST_IP" \
      ipv6.method ignore 802-3-ethernet.mtu 9000 connection.autoconnect yes connection.autoconnect-priority 100 >/dev/null
  fi
  nmcli connection up camera >/dev/null 2>&1 || warn "相机网口暂时没有启用（没插网线时正常，插上后会自动生效）"
fi

# ---- 串口权限：下位机走 USB 转串口（/dev/ttyUSB0，属 dialout 组），运行用户不在组里会报 Permission denied ----
if getent group dialout >/dev/null && ! id -nG "$SERVICE_USER" | tr ' ' '\n' | grep -qx dialout; then
  usermod -aG dialout "$SERVICE_USER"
  log "已把 $SERVICE_USER 加入 dialout 组（串口权限）"
fi

# ---- 系统调优与 systemd ----
install -m 644 "$APP_DIR/deploy/sysctl-oresorter.conf" /etc/sysctl.d/90-oresorter.conf
sysctl -q -p /etc/sysctl.d/90-oresorter.conf || warn "sysctl 应用失败"
chmod +x "$APP_DIR/deploy/tune_jetson.sh"

log "安装 systemd 服务"
sed -e "s/__USER__/$SERVICE_USER/" -e "s/__GROUP__/$SERVICE_GROUP/" \
    -e "s|Environment=ORESORTER_CONFIG=.*|Environment=ORESORTER_CONFIG=$CONFIG|" \
    -e "s|/opt/oresorter|$APP_DIR|g" \
    "$APP_DIR/deploy/oresorter.service" > /etc/systemd/system/oresorter.service
sed -e "s|/opt/oresorter|$APP_DIR|g" "$APP_DIR/deploy/oresorter-tune.service" > /etc/systemd/system/oresorter-tune.service
systemctl daemon-reload
systemctl enable oresorter-tune.service oresorter.service >/dev/null 2>&1
log "开机自启动已开启"

if [ "$START" -eq 1 ]; then
  systemctl restart oresorter-tune.service || warn "调优服务启动失败（不影响主程序）"
  systemctl restart oresorter.service
  PORT=$(cd "$APP_DIR" && "$VENV_PY" -c "import sys; from oresorter.config import load; print(load(sys.argv[1]).system.api_port)" "$CONFIG")
  OK=0
  for _ in $(seq 1 30); do
    if curl -fs -m 2 "http://127.0.0.1:$PORT/api/v1/health" >/dev/null 2>&1; then OK=1; break; fi
    sleep 1
  done
  if [ "$OK" -eq 1 ]; then
    log "程序已启动。在电脑浏览器打开检测页："
    for ip in $(hostname -I); do
      case "$ip" in 172.17.*|192.168.10.*) ;; *) echo "        http://$ip:$PORT/" ;; esac
    done
  else
    warn "程序 30 秒内没有就绪，查看日志：journalctl -u oresorter -n 50 --no-pager"
    exit 1
  fi
fi
