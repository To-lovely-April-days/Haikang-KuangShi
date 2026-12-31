"""deploy/camera_net.sh：两个有线网口按网卡地址绑定，eth0 / eth1 开机对调也不串。

用假的 nmcli / ip 顶替真命令，只核对脚本调了什么。
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
CAM_MAC, LAN_MAC = "00:e0:4c:68:00:3f", "48:b0:2d:11:22:33"

FAKE_NMCLI = """\
#!/usr/bin/env bash
case "$*" in
  "-t -f UUID,TYPE,DEVICE,NAME connection show --active") cat "$FAKE_DIR/active" ;;
  "-t -f NAME connection show") cat "$FAKE_DIR/names" ;;
  *) printf '%s|' "$@" >> "$FAKE_DIR/calls"; echo >> "$FAKE_DIR/calls" ;;
esac
"""
# enP9p1s0 是别名：只有 ip 命令认，输出里是内核现在用的名字
FAKE_IP = """\
#!/usr/bin/env bash
dev="${@: -1}"
[ "$dev" = "enP9p1s0" ] && dev=$(cat "$FAKE_DIR/alt")
[ -d "$ORESORTER_SYS_NET/$dev" ] || exit 1
echo "4: $dev: <BROADCAST,MULTICAST,UP> mtu 1500 qdisc mq state UP"
"""

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="需要 bash")


def run(
    tmp: Path, *, cam_dev: str, lan_on: str, arg: str = "enP9p1s0", names: str = "camera\n局域网\n"
):
    """``cam_dev``：接相机的那块网卡这次开机叫什么；``lan_on``：盒子自己的地址现在在哪个口上。"""
    lan_dev = {"eth0": "eth1", "eth1": "eth0"}[cam_dev]
    bin_dir, net = tmp / "bin", tmp / "net"
    bin_dir.mkdir()
    for name, text in (("nmcli", FAKE_NMCLI), ("ip", FAKE_IP)):
        f = bin_dir / name
        f.write_text(text, encoding="utf-8")
        f.chmod(f.stat().st_mode | stat.S_IXUSR)
    for dev, mac in ((cam_dev, CAM_MAC), (lan_dev, LAN_MAC)):
        (net / dev / "device").mkdir(parents=True)
        (net / dev / "address").write_text(mac + "\n")
    (net / "docker0").mkdir()
    (tmp / "alt").write_text(cam_dev)
    (tmp / "names").write_text(names, encoding="utf-8")
    other = {"eth0": "eth1", "eth1": "eth0"}[lan_on]
    (tmp / "active").write_text(
        f"u-lan:802-3-ethernet:{lan_on}:局域网\nu-cam:802-3-ethernet:{other}:camera\n"
        "u-br:bridge:docker0:docker0\n",
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FAKE_DIR": str(tmp),
        "ORESORTER_SYS_NET": str(net),
    }
    r = subprocess.run(
        ["bash", str(DEPLOY / "camera_net.sh"), arg],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    calls = tmp / "calls"
    return r, calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []


def check_bound(calls: list[str]) -> None:
    cam = next(c for c in calls if c.startswith("connection|modify|camera|"))
    assert f"connection.interface-name||802-3-ethernet.mac-address|{CAM_MAC.upper()}|" in cam
    assert "ipv4.addresses|192.168.10.1/24|" in cam and "802-3-ethernet.mtu|9000|" in cam
    lan = next(c for c in calls if c.startswith("connection|modify|u-lan|"))
    assert lan == (
        "connection|modify|u-lan|connection.interface-name||"
        f"802-3-ethernet.mac-address|{LAN_MAC.upper()}|"
    )


def test_names_normal_keeps_remote_login(tmp_path: Path):
    r, calls = run(tmp_path, cam_dev="eth1", lan_on="eth0")
    assert r.returncode == 0, r.stderr
    check_bound(calls)
    # 盒子的地址本来就在对的口上：不重新启用，免得断开正在用的远程登录
    assert [c for c in calls if "|up|" in c] == ["connection|up|camera|"]


def test_names_swapped_moves_address_back(tmp_path: Path):
    """这次开机名字对调了：盒子的地址占着相机网口。绑定的网卡不变，并把地址换回来。"""
    r, calls = run(tmp_path, cam_dev="eth0", lan_on="eth0")
    assert r.returncode == 0, r.stderr
    check_bound(calls)
    assert [c for c in calls if "|up|" in c] == ["connection|up|camera|", "connection|up|u-lan|"]


def test_creates_camera_profile_when_missing(tmp_path: Path):
    r, calls = run(tmp_path, cam_dev="eth1", lan_on="eth0", names="局域网\n")
    assert r.returncode == 0, r.stderr
    assert calls[0].startswith("connection|add|type|ethernet|ifname|eth1|con-name|camera|")
    check_bound(calls)


def test_unknown_interface_changes_nothing(tmp_path: Path):
    r, calls = run(tmp_path, cam_dev="eth1", lan_on="eth0", arg="eth7")
    assert r.returncode != 0 and "没有网口 eth7" in r.stderr and calls == []


def test_setup_box_uses_it():
    text = (DEPLOY / "setup_box.sh").read_text(encoding="utf-8")
    assert "deploy/camera_net.sh" in text and "connection.interface-name" not in text
