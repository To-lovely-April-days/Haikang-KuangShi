#!/usr/bin/env bash
# 在"显示界面的那台盒子"上运行：开机后自动用 Chromium 全屏打开 HMI 界面。
#
#   bash deploy/setup_hmi_kiosk.sh                                   # 默认后端地址 http://192.168.1.10:8000
#   bash deploy/setup_hmi_kiosk.sh --url http://192.168.0.200:8000   # 指定后端地址
#   bash deploy/setup_hmi_kiosk.sh --remove                          # 取消开机全屏
#
# 用登录桌面的那个用户运行（不要 sudo）。界面本身由后端提供（/hmi/）。这台盒子上只多一个本地小服务
# （deploy/hmi_kiosk/，只用系统自带的 python3，监听 127.0.0.1:8099）：开机先打开它的"后端地址设置页"，
# 连得上后端就自动进界面，连不上就停在设置页，操作员可以在触摸屏上改后端的 IP 和端口。
# 之后再改地址：界面里 高级设置 › 更换后端地址，或重新运行本脚本带 --url。
#
# 注意：Jetson 上 snap 版 Chromium 打开即闪退时，先固定 snapd 版本：
#   snap download snapd --revision=24724 && sudo snap ack snapd_24724.assert \
#     && sudo snap install snapd_24724.snap && sudo snap refresh --hold snapd
set -euo pipefail

URL=""
REMOVE=0
PORT=8099
while [ $# -gt 0 ]; do
  case "$1" in
    --url) URL="${2%/}"; shift 2 ;;
    --remove) REMOVE=1; shift ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/hmi_kiosk"
APP_DIR="$HOME/.local/share/oresorter-hmi"
CONFIG="$HOME/.config/oresorter-hmi/backend.json"
AUTOSTART_DIR="$HOME/.config/autostart"
DESKTOP="$AUTOSTART_DIR/oresorter-hmi.desktop"
LAUNCHER="$HOME/.local/bin/oresorter-hmi-kiosk"

if [ "$REMOVE" = 1 ]; then
  rm -f "$DESKTOP" "$LAUNCHER"
  rm -rf "$APP_DIR"
  echo "[kiosk] 已取消开机全屏（保存的后端地址仍在 $CONFIG）。"
  exit 0
fi

command -v python3 >/dev/null 2>&1 || { echo "[kiosk] 没有 python3" >&2; exit 1; }
for f in kiosk_server.py connect.html; do
  [ -f "$SRC_DIR/$f" ] || { echo "[kiosk] 缺少文件 $SRC_DIR/$f" >&2; exit 1; }
done
BROWSER=""
for b in chromium-browser chromium google-chrome; do
  if command -v "$b" >/dev/null 2>&1; then BROWSER="$b"; break; fi
done
[ -n "$BROWSER" ] || { echo "[kiosk] 没有找到 Chromium，请先安装：sudo apt install -y chromium-browser" >&2; exit 1; }

mkdir -p "$APP_DIR" "$AUTOSTART_DIR" "$(dirname "$LAUNCHER")"
cp "$SRC_DIR/kiosk_server.py" "$SRC_DIR/connect.html" "$APP_DIR/"

# 后端地址：带了 --url 就写入；没带且以前没设过，写入默认值；以前设过就保留
if [ -n "$URL" ]; then
  SAVED="$(python3 "$APP_DIR/kiosk_server.py" --config "$CONFIG" --set-url "$URL")" || exit 2
elif [ ! -f "$CONFIG" ]; then
  SAVED="$(python3 "$APP_DIR/kiosk_server.py" --config "$CONFIG" --set-url "http://192.168.1.10:8000")"
else
  SAVED="（保留已保存的地址，见 $CONFIG）"
fi

cat > "$LAUNCHER" <<LAUNCH
#!/usr/bin/env bash
# 由 deploy/setup_hmi_kiosk.sh 生成：起本地设置服务，再全屏打开它；浏览器意外退出时自动重开。
python3 "$APP_DIR/kiosk_server.py" --port $PORT --config "$CONFIG" --page "$APP_DIR/connect.html" &
SERVER_PID=\$!
trap 'kill \$SERVER_PID 2>/dev/null' EXIT
sleep 1
while true; do
  "$BROWSER" --kiosk --incognito --no-first-run --noerrdialogs --disable-infobars \\
    --disable-session-crashed-bubble --disable-pinch --overscroll-history-navigation=0 \\
    --check-for-update-interval=31536000 "http://127.0.0.1:$PORT/"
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

echo "[kiosk] 已设置：下次登录桌面后自动全屏打开界面。后端地址：$SAVED"
echo "[kiosk] 现在就打开：$LAUNCHER &"
echo "[kiosk] 连不上后端时会停在设置页，可在屏幕上改后端 IP 和端口。"
echo "[kiosk] 退出全屏：Alt+F4；取消开机全屏：bash deploy/setup_hmi_kiosk.sh --remove"
