#!/usr/bin/env bash
# 相机网口：配成固定地址 + 巨帧，并把两个有线网口的连接都按网卡地址（MAC）绑定。
#
# 为什么不按网口名绑定：有的盒子上两个有线网口叫 eth0 / eth1，谁是 0 谁是 1 每次开机可能对调。按名字绑定时，
# 一对调，相机的地址就跑到交换机那个口上，盒子自己的地址跑到相机那个口上：连不上盒子，相机也掉线，再重启一次
# 又可能好了。enP9p1s0 这种名字按硬件位置来，不会变；照名字找到网卡以后，只记它的地址。
#
# 用法：sudo bash deploy/camera_net.sh 网口名 [CIDR]     网口名 eth1、enP9p1s0 都行，推荐后一种（ip addr 里的 altname）
set -euo pipefail

CAMERA_IF="${1:?用法：camera_net.sh 网口名 [CIDR]}"
CAMERA_HOST_IP="${2:-192.168.10.1/24}"
SYS_NET="${ORESORTER_SYS_NET:-/sys/class/net}"

log() { echo -e "\033[1;32m[setup]\033[0m $*"; }
warn() { echo -e "\033[1;33m[setup]\033[0m $*"; }
die() { echo -e "\033[1;31m[setup]\033[0m $*" >&2; exit 1; }

command -v nmcli >/dev/null || die "没有 nmcli，无法配置网口"

# ip 命令认 altname，nmcli 不认：先换成内核现在用的名字
CAM_DEV=$(ip -o link show dev "$CAMERA_IF" 2>/dev/null | sed -n '1s/^[0-9]*: *\([^:@ ]*\).*/\1/p') || true
[ -n "$CAM_DEV" ] || die "没有网口 ${CAMERA_IF}。网口名见 ip addr。"

mac_of() { tr 'a-z' 'A-Z' < "$SYS_NET/$1/address" 2>/dev/null || true; }

CAM_MAC=$(mac_of "$CAM_DEV")
[ -n "$CAM_MAC" ] || die "读不到网口 $CAM_DEV 的网卡地址"

# 另一个有线网口（接交换机）。有 device 目录的才是真网卡；不止一个或没有时只管相机那个
OTHERS=()
for p in "$SYS_NET"/e*; do
  d=$(basename "$p")
  [ "$d" != "$CAM_DEV" ] && [ -e "$p/device" ] && OTHERS+=("$d")
done
LAN_DEV=""
LAN_MAC=""
if [ "${#OTHERS[@]}" -eq 1 ]; then
  LAN_DEV="${OTHERS[0]}"
  LAN_MAC=$(mac_of "$LAN_DEV")
fi
[ "$LAN_MAC" != "$CAM_MAC" ] || die "两个网口的网卡地址一样（${CAM_MAC}），没法区分"

log "相机网口 ${CAMERA_IF}（现在叫 ${CAM_DEV}，${CAM_MAC}）→ ${CAMERA_HOST_IP}，巨帧 MTU 9000（该网口不能再用来上网）"

# 接交换机的那条连接：正在用的有线连接里，除了 camera 的那条。改相机之前先记下来（地址跑错口时它就占着相机网口）
LAN_UUID=""
LAN_ON=""
N=0
while IFS=: read -r uuid type dev name; do
  [ "$type" = "802-3-ethernet" ] && [ "$name" != "camera" ] || continue
  case "$dev" in "$CAM_DEV" | "$LAN_DEV") ;; *) continue ;; esac
  [ -n "$dev" ] || continue
  LAN_UUID="$uuid"
  LAN_ON="$dev"
  N=$((N + 1))
done < <(nmcli -t -f UUID,TYPE,DEVICE,NAME connection show --active)

if ! nmcli -t -f NAME connection show | grep -qx camera; then
  nmcli connection add type ethernet ifname "$CAM_DEV" con-name camera autoconnect no >/dev/null
fi
nmcli connection modify camera connection.interface-name "" 802-3-ethernet.mac-address "$CAM_MAC" \
  ipv4.method manual ipv4.addresses "$CAMERA_HOST_IP" ipv4.gateway "" ipv6.method ignore \
  802-3-ethernet.mtu 9000 connection.autoconnect yes connection.autoconnect-priority 100

if [ -n "$LAN_MAC" ] && [ "$N" -eq 1 ]; then
  nmcli connection modify "$LAN_UUID" connection.interface-name "" 802-3-ethernet.mac-address "$LAN_MAC"
  log "接交换机的网口现在叫 ${LAN_DEV}（${LAN_MAC}），已按网卡地址绑定"
else
  warn "没有认出接交换机的那条连接，只绑定了相机网口。两个网口的名字开机时对调的话，盒子可能连不上"
fi

nmcli connection up camera >/dev/null 2>&1 || warn "相机网口暂时没有启用（没插网线时正常，插上后会自动生效）"
# 已经在对的口上就不动它，免得断开正在用的远程登录
if [ -n "$LAN_MAC" ] && [ "$N" -eq 1 ] && [ "$LAN_ON" != "$LAN_DEV" ]; then
  log "盒子的地址原来跑到了相机网口上，现在换回来"
  nmcli connection up "$LAN_UUID" >/dev/null 2>&1 || warn "接交换机的网口没有启用，检查网线"
fi
