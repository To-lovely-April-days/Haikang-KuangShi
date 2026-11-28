"""相机连接检测：按「程序 → 相机软件 → 相机网口 → 相机网络 → 相机连接」五步给出结论（设备检测页用）。

前一步不通过，后面的步骤状态为 ``wait``。失败步骤带稳定的 ``code``，页面据此显示处理办法。
系统探测（ping / nmcli / systemctl）都带超时；结果缓存 :data:`CACHE_TTL_S`，多个页面同时打开也不会刷爆。
"""

from __future__ import annotations

import getpass
import ipaddress
import shutil
import socket
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psutil

from oresorter import __version__
from oresorter.log import get_logger

if TYPE_CHECKING:
    from oresorter.runtime.context import AppContext

log = get_logger(__name__)

CACHE_TTL_S = 2.0
PROBE_TIMEOUT_S = 2.0
SERVICE_NAME = "oresorter"
APP_DIR = Path(__file__).resolve().parents[2]
"""程序目录（页面上的处理命令要用）。"""
CAMERA_PROFILE = "camera"
"""NetworkManager 里相机网口的连接名（``deploy/setup_box.sh --camera-if`` 创建）。"""

STEPS = (
    ("program", "程序运行"),
    ("sdk", "相机软件"),
    ("nic", "相机网口"),
    ("network", "相机网络"),
    ("camera", "相机连接"),
)

_cache_lock = threading.Lock()
_cache: dict[int, tuple[float, dict[str, Any]]] = {}


def _run(cmd: list[str]) -> tuple[int, str] | None:
    """跑一个系统命令；命令不存在 / 超时返回 None。"""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        r = subprocess.run(
            cmd, capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, check=False
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    return r.returncode, (r.stdout or "").strip()


def autostart_enabled() -> bool | None:
    """systemd 开机自启是否开启；非 systemd 环境返回 None。"""
    r = _run(["systemctl", "is-enabled", SERVICE_NAME])
    if r is None:
        return None
    return r[1].splitlines()[:1] == ["enabled"]


def sdk_installed() -> bool:
    from oresorter.camera.hik import sdk_installed as _installed

    return _installed()


def find_nic(camera_ip: str) -> tuple[str, str, bool] | None:
    """找与相机同网段的本机网口，返回 ``(网口名, 本机地址, 是否有链路)``；没有返回 None。"""
    try:
        target = ipaddress.ip_address(camera_ip)
        stats = psutil.net_if_stats()
        for name, addrs in psutil.net_if_addrs().items():
            for a in addrs:
                if a.family != socket.AF_INET or not a.netmask:
                    continue
                net = ipaddress.ip_interface(f"{a.address}/{a.netmask}").network
                if target in net and not net.is_loopback:
                    st = stats.get(name)
                    return name, a.address, bool(st and st.isup)
    except (ValueError, OSError):
        log.debug("查找相机网口失败", exc_info=True)
    return None


def camera_profile_exists() -> bool | None:
    """NetworkManager 里是否已有相机网口的连接配置；没有 nmcli 返回 None。"""
    r = _run(["nmcli", "-t", "-f", "NAME", "connection", "show"])
    if r is None or r[0] != 0:
        return None
    return CAMERA_PROFILE in r[1].splitlines()


def ping(ip: str) -> bool:
    """ICMP 探测一次；没有 ping 命令时退回 TCP 探测（拒绝连接也算主机在线）。"""
    r = _run(["ping", "-c", "1", "-W", "1", ip])
    if r is not None:
        return r[0] == 0
    try:
        with socket.create_connection((ip, 80), timeout=1.0):
            return True
    except ConnectionRefusedError:
        return True
    except OSError:
        return False


def _classify_open_error(err: str) -> str:
    if "0x80000203" in err or "访问权限" in err:
        return "CAMERA_BUSY"
    return "CAMERA_OPEN_FAILED"


def _evaluate(ctx: AppContext, camera_id: int) -> list[tuple[bool, str | None, str]]:
    """逐步检查，返回每步 ``(是否通过, 失败 code, 说明)``；遇到第一处失败即停。"""
    cam_cfg = ctx.cfg.camera(camera_id)
    cam = ctx.cameras[camera_id]
    out: list[tuple[bool, str | None, str]] = [(True, None, "运行中")]
    if cam_cfg.kind != "hik":
        out += [
            (True, None, "模拟相机，无需安装"),
            (True, None, "模拟相机"),
            (True, None, "模拟相机"),
        ]
    else:
        if not sdk_installed():
            return [*out, (False, "SDK_MISSING", "没有找到海康 MVS")]
        out.append((True, None, "海康 MVS 已安装"))
        if cam_cfg.ip:
            if not cam.connected:
                nic = find_nic(cam_cfg.ip)
                if nic is None:
                    code = "NIC_CABLE" if camera_profile_exists() else "NIC_NOT_CONFIGURED"
                    text = "没有检测到网线" if code == "NIC_CABLE" else "相机网口还没有配置"
                    return [*out, (False, code, text)]
                if not nic[2]:
                    return [*out, (False, "NIC_CABLE", "没有检测到网线")]
                out.append((True, None, f"已接线 · {nic[1]}"))
                if not ping(cam_cfg.ip):
                    return [*out, (False, "CAMERA_UNREACHABLE", f"连不上 {cam_cfg.ip}")]
            else:
                nic = find_nic(cam_cfg.ip)
                out.append((True, None, f"已接线 · {nic[1]}" if nic else "已接线"))
            out.append((True, None, f"能连通 {cam_cfg.ip}"))
        else:
            out += [(True, None, "按序列号查找相机"), (True, None, "按序列号查找相机")]
    if not cam.connected:
        err = ctx.camera_open_errors.get(camera_id, "")
        code = _classify_open_error(err)
        text = "相机被其它软件占用" if code == "CAMERA_BUSY" else (err or "相机没有连接")
        return [*out, (False, code, text)]
    info = getattr(cam, "device_info", None) or {}
    out.append((True, None, str(info.get("model") or cam_cfg.model)))
    return out


def camera_diagnostics(
    ctx: AppContext, camera_id: int | None = None, *, fresh: bool = False
) -> dict[str, Any]:
    """``GET /diagnostics/camera`` 的响应体（docs/03 §13）。"""
    cid = int(camera_id) if camera_id is not None else ctx.cfg.cameras[0].id
    cam_cfg = ctx.cfg.camera(cid)
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(cid)
        if (
            not fresh
            and hit is not None
            and now - hit[0] < CACHE_TTL_S
            and hit[1]["_ctx"] == id(ctx)
        ):
            return {k: v for k, v in hit[1].items() if k != "_ctx"}
    results = _evaluate(ctx, cid)
    steps: list[dict[str, Any]] = []
    failed: int | None = None
    for i, (key, title) in enumerate(STEPS):
        if i < len(results):
            ok, code, detail = results[i]
            if not ok:
                failed = i + 1
            steps.append(
                {
                    "key": key,
                    "title": title,
                    "status": "ok" if ok else "fail",
                    "code": code,
                    "detail": detail,
                }
            )
        else:
            steps.append(
                {"key": key, "title": title, "status": "wait", "code": None, "detail": "等待上一项"}
            )
    cam = ctx.cameras[cid]
    info = getattr(cam, "device_info", None) or {}
    body: dict[str, Any] = {
        "camera_id": cid,
        "name": cam_cfg.name,
        "kind": cam_cfg.kind,
        "online": failed is None,
        "failed_step": failed,
        "steps": steps,
        "camera": {
            "model": str(info.get("model") or cam_cfg.model),
            "serial": info.get("serial") or cam_cfg.serial,
            "ip": info.get("ip") or cam_cfg.ip,
            "width": int(cam_cfg.width),
            "line_rate_hz": int(cam_cfg.line_rate_hz),
        },
        "autostart": autostart_enabled(),
        "mcu_connected": bool(ctx.mcu.connected),
        "ssh_user": getpass.getuser(),
        "app_dir": str(APP_DIR),
        "version": __version__,
        "checked_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    with _cache_lock:
        _cache[cid] = (now, {**body, "_ctx": id(ctx)})
    return body
