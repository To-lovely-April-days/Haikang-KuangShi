"""设备检测：/diagnostics/camera 五步结论、内置检测页、没装 SDK 也能启动并在后台重试打开相机。"""

from __future__ import annotations

import sys

import pytest

from oresorter.camera import hik
from oresorter.config import AppConfig, ConfigService
from oresorter.runtime import diagnostics as diag
from oresorter.runtime.context import AppContext
from tests.conftest import make_cfg
from tests.test_camera_hik import FakeWorld, make_fake_sdk, wait_until


def hik_app_cfg(tmp_path) -> AppConfig:
    data = make_cfg(tmp_path).model_dump(mode="json")
    cam = data["cameras"][0]
    cam.update({"kind": "hik", "ip": "192.168.10.10", "name": "相机1"})
    return AppConfig.model_validate(data)


@pytest.fixture
def no_sdk(monkeypatch, tmp_path):
    monkeypatch.setenv("MVS_PYTHON_DIR", str(tmp_path / "nope"))
    monkeypatch.setitem(sys.modules, "MvCameraControl_class", None)


@pytest.fixture
def hik_ctx(tmp_path, no_sdk):
    cfg = hik_app_cfg(tmp_path)
    svc = ConfigService(cfg, cfg.system.data_dir / "config.json")
    svc.save_atomic()
    c = AppContext(svc)
    c.start()
    try:
        yield c
    finally:
        c.stop()


def codes(body) -> list[str]:
    return [s["status"] for s in body["steps"]]


def test_mock_camera_all_ok(client):
    r = client.get("/api/v1/diagnostics/camera")
    assert r.status_code == 200
    body = r.json()
    assert body["online"] is True and body["failed_step"] is None
    assert [s["key"] for s in body["steps"]] == ["program", "sdk", "nic", "network", "camera"]
    assert codes(body) == ["ok"] * 5
    assert body["camera_id"] == 1 and body["mcu_connected"] is True
    assert client.get("/api/v1/diagnostics/camera", params={"camera_id": 1}).json()["online"]


def test_unknown_camera_404(client):
    r = client.get("/api/v1/diagnostics/camera", params={"camera_id": 9})
    assert r.status_code == 404 and r.json()["error"]["code"] == "NOT_FOUND"


def test_recheck_returns_fresh_result(client):
    r = client.post("/api/v1/diagnostics/camera/recheck", json={"request_id": "r-1"})
    assert r.status_code == 200 and r.json()["online"] is True


@pytest.mark.parametrize("path", ["/", "/check"])
def test_check_page_served(client, path):
    r = client.get(path)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "矿源" in r.text and "/diagnostics/camera" in r.text
    # 盒子不联网：页面不能引用任何外部资源
    assert "http://" not in r.text.replace("http://www.w3.org", "") and "https://" not in r.text


def test_service_starts_without_sdk(hik_ctx):
    """没装 MVS：服务照常启动，相机置故障，检测卡在第 2 步。"""
    assert not hik_ctx.cameras[1].connected
    assert hik_ctx.faults.has("CAMERA_1_DISCONNECTED")
    body = diag.camera_diagnostics(hik_ctx, fresh=True)
    assert body["online"] is False and body["failed_step"] == 2
    assert codes(body) == ["ok", "fail", "wait", "wait", "wait"]
    assert body["steps"][1]["code"] == "SDK_MISSING"


@pytest.mark.parametrize(
    ("nic", "profile", "reach", "err", "step", "code"),
    [
        (None, False, True, "", 3, "NIC_NOT_CONFIGURED"),
        (None, True, True, "", 3, "NIC_CABLE"),
        (("eth1", "192.168.10.1", False), True, True, "", 3, "NIC_CABLE"),
        (("eth1", "192.168.10.1", True), True, False, "", 4, "CAMERA_UNREACHABLE"),
        (
            ("eth1", "192.168.10.1", True),
            True,
            True,
            "打开设备失败: 0x80000203 设备无访问权限",
            5,
            "CAMERA_BUSY",
        ),
        (
            ("eth1", "192.168.10.1", True),
            True,
            True,
            "打开设备失败: 0x80000004",
            5,
            "CAMERA_OPEN_FAILED",
        ),
    ],
)
def test_failure_steps(hik_ctx, monkeypatch, nic, profile, reach, err, step, code):
    monkeypatch.setattr(diag, "sdk_installed", lambda: True)
    monkeypatch.setattr(diag, "find_nic", lambda ip: nic)
    monkeypatch.setattr(diag, "camera_profile_exists", lambda: profile)
    monkeypatch.setattr(diag, "ping", lambda ip: reach)
    hik_ctx.camera_open_errors[1] = err
    body = diag.camera_diagnostics(hik_ctx, fresh=True)
    assert body["failed_step"] == step
    failed = body["steps"][step - 1]
    assert failed["status"] == "fail" and failed["code"] == code
    assert all(s["status"] == "ok" for s in body["steps"][: step - 1])
    assert all(s["status"] == "wait" for s in body["steps"][step:])


def test_camera_opens_after_sdk_installed(hik_ctx, monkeypatch):
    """装好 SDK 后不用重启：后台重试把相机打开，故障清除，检测变绿。"""
    world = FakeWorld()
    monkeypatch.setattr(hik, "_import_sdk", lambda: make_fake_sdk(world))
    monkeypatch.setattr(diag, "find_nic", lambda ip: ("eth1", "192.168.10.1", True))
    monkeypatch.setattr(diag, "ping", lambda ip: True)
    hik_ctx.retry_camera_open(now=True)
    wait_until(lambda: hik_ctx.cameras[1].connected, what="相机后台打开")
    wait_until(lambda: not hik_ctx._cam_opening, what="重试线程结束")
    assert 1 not in hik_ctx.camera_open_errors
    hik_ctx._poll_devices()
    assert not hik_ctx.faults.has("CAMERA_1_DISCONNECTED")
    body = diag.camera_diagnostics(hik_ctx, fresh=True)
    assert body["online"] is True and codes(body) == ["ok"] * 5


def test_result_is_cached_briefly(client, monkeypatch):
    calls = []
    monkeypatch.setattr(diag, "autostart_enabled", lambda: calls.append(1) or None)
    diag._cache.clear()
    client.get("/api/v1/diagnostics/camera")
    client.get("/api/v1/diagnostics/camera")
    assert len(calls) == 1
    client.post("/api/v1/diagnostics/camera/recheck")
    assert len(calls) == 2


# ---------------------------------------------------------------------------- HMI 界面静态文件


def test_hmi_is_served_from_backend(client):
    """hmi/ 的构建产物随后端发布：/hmi/ 返回入口页，入口页引用的 js / css 都能取到。"""
    import re

    r = client.get("/hmi", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/hmi/"

    r = client.get("/hmi/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert r.headers.get("cache-control") == "no-store"  # 入口页不缓存，更新程序后立即生效
    assert 'id="app"' in r.text

    assets = re.findall(r'(?:src|href)="\./(assets/[^"]+)"', r.text)
    assert any(a.endswith(".js") for a in assets) and any(a.endswith(".css") for a in assets)
    for a in assets:
        assert client.get(f"/hmi/{a}").status_code == 200, a

    # 界面路由不进 OpenAPI（接口契约只描述 /api/v1）
    assert not any(p.startswith("/hmi") for p in client.get("/api/v1/openapi.json").json()["paths"])
