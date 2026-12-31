#!/usr/bin/env bash
# 让运行服务的用户能免密码执行关机和重启，只有这两条命令，别的权限不动。
# 用法：sudo bash deploy/power_sudoers.sh 用户名
set -euo pipefail

USER_NAME="${1:?用法：power_sudoers.sh 用户名}"
DIR="${ORESORTER_SUDOERS_DIR:-/etc/sudoers.d}"
TARGET="$DIR/oresorter-power"

TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT
echo "$USER_NAME ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff, /usr/bin/systemctl reboot" > "$TMP"
# 写错的 sudoers 会让 sudo 整个用不了：先检查，通过了才放进去
visudo -cf "$TMP" >/dev/null
install -m 440 "$TMP" "$TARGET"
echo "[setup] 已允许 ${USER_NAME} 执行关机和重启"
