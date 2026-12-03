#!/usr/bin/env bash
# 在"显示界面的那台盒子"上运行：开机后自动用 Chromium 全屏打开 HMI 界面。
#
#   bash deploy/setup_hmi_kiosk.sh                                   # 默认后端地址 http://192.168.1.10:8000
#   bash deploy/setup_hmi_kiosk.sh --url http://192.168.0.200:8000   # 指定后端地址
#   bash deploy/setup_hmi_kiosk.sh --remove                          # 取消开机全屏
#
# 用登录桌面的那个用户运行（不要 sudo）。界面本身由后端提供（/hmi/），这台盒子上不需要装别的程序。
# 注意：Jetson 上 snap 版 Chromium 打开即闪退时，先固定 snapd 版本：
#   snap download snapd --revision=24724 && sudo snap ack snapd_24724.assert \
#     && sudo snap install snapd_24724.snap && sudo snap refresh --hold snapd
set -euo pipefail

URL="http://192.168.1.10:8000"
REMOVE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --url) URL="${2%/}"; shift 2 ;;
    --remove) REMOVE=1; shift ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

AUTOSTART_DIR="$HOME/.config/autostart"
DESKTOP="$AUTOSTART_DIR/oresorter-hmi.desktop"
LAUNCHER="$HOME/.local/bin/oresorter-hmi-kiosk"

if [ "$REMOVE" = 1 ]; then
  rm -f "$DESKTOP" "$LAUNCHER"
  echo "[kiosk] 已取消开机全屏。"
  exit 0
fi

BROWSER=""
for b in chromium-browser chromium google-chrome; do
  if command -v "$b" >/dev/null 2>&1; then BROWSER="$b"; break; fi
done
[ -n "$BROWSER" ] || { echo "[kiosk] 没有找到 Chromium，请先安装：sudo apt install -y chromium-browser" >&2; exit 1; }

mkdir -p "$AUTOSTART_DIR" "$(dirname "$LAUNCHER")"

cat > "$LAUNCHER" <<LAUNCH
#!/usr/bin/env bash
# 由 deploy/setup_hmi_kiosk.sh 生成：等后端起来后全屏打开界面；浏览器意外退出时自动重开。
URL="$URL"
BROWSER="$BROWSER"
# 等后端可用（最多约 2 分钟），期间界面自己也会显示"正在连接后端"
for _ in \$(seq 1 60); do
  curl -fs -m 2 "\$URL/api/v1/health" >/dev/null 2>&1 && break
  sleep 2
done
while true; do
  "\$BROWSER" --kiosk --incognito --no-first-run --noerrdialogs --disable-infobars \\
    --disable-session-crashed-bubble --disable-pinch --overscroll-history-navigation=0 \\
    --check-for-update-interval=31536000 "\$URL/hmi/"
  sleep 2
done
LAUNCH
chmod +x "$LAUNCHER"

cat > "$DESKTOP" <<DESK
[Desktop Entry]
Type=Application
Name=矿石分选机界面
Exec=$LAUNCHER
X-GNOME-Autostart-enabled=true
DESK

# 不要自动黑屏 / 锁屏（没有桌面环境或命令不存在时跳过）
if command -v gsettings >/dev/null 2>&1; then
  gsettings set org.gnome.desktop.session idle-delay 0 2>/dev/null || true
  gsettings set org.gnome.desktop.screensaver lock-enabled false 2>/dev/null || true
  gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 'nothing' 2>/dev/null || true
fi

echo "[kiosk] 已设置：下次登录桌面后自动全屏打开 $URL/hmi/"
echo "[kiosk] 现在就打开：$LAUNCHER &"
echo "[kiosk] 退出全屏：Alt+F4；取消开机全屏：bash deploy/setup_hmi_kiosk.sh --remove"
