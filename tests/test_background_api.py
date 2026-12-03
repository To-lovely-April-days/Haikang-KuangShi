"""分割背景接口：GET /cameras/{id}/background、POST …/background/learn、POST …/background/color。

Mock 相机合成纯色背景 + 随机颗粒；学习类用例把颗粒数设为 0（空皮带）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from oresorter.config import AppConfig, ConfigService
from oresorter.runtime.context import AppContext
from oresorter.vision.background import ColumnBackground, background_path
from tests.test_api import API, CAM_WIDTH, api_cfg, err

BELT = [12, 30, 170]  # 现场皮带那种偏暗的深蓝，故意不等于默认的 [0, 0, 255]


def _client(tmp_path: Path, *, bg_mode: str, particles: float = 0.0):
    from fastapi.testclient import TestClient

    from oresorter.api.app import create_app

    cfg = api_cfg(tmp_path, **{"capture.bg_mode": bg_mode})
    data = cfg.model_dump(mode="json")
    data["cameras"][0]["mock"].update(bg_color=BELT, particles_per_chunk=particles)
    cfg = AppConfig.model_validate(data)
    svc = ConfigService(cfg, cfg.system.data_dir / "config.json")
    svc.save_atomic()
    ctx = AppContext(svc)
    tc = TestClient(create_app(ctx))
    tc.ctx = ctx  # type: ignore[attr-defined]
    return tc


@pytest.fixture
def column_client(tmp_path: Path):
    """column 模式、未学习背景、空皮带。"""
    with _client(tmp_path, bg_mode="column") as tc:
        yield tc


@pytest.fixture
def color_client(tmp_path: Path):
    """color 模式（bg_color 仍是默认纯蓝）、空皮带。"""
    with _client(tmp_path, bg_mode="color") as tc:
        yield tc


# ---------------------------------------------------------------------------- 状态


def test_status_before_learning(column_client):
    r = column_client.get(f"{API}/cameras/1/background")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["camera_id"] == 1 and body["bg_mode"] == "column"
    assert body["ready"] is False
    assert body["column"] == {"learned": False, "width": None, "frames": None, "learned_at": None}


def test_status_color_mode_is_ready(color_client):
    body = color_client.get(f"{API}/cameras/1/background").json()
    assert body["bg_mode"] == "color" and body["ready"] is True
    assert body["bg_color"] == [0, 0, 255]
    assert body["column"]["learned"] is False


def test_unknown_camera_404(column_client):
    assert column_client.get(f"{API}/cameras/9/background").status_code == 404
    assert column_client.post(f"{API}/cameras/9/background/learn").status_code == 404
    assert column_client.post(f"{API}/cameras/9/background/color").status_code == 404


# ---------------------------------------------------------------------------- 学习逐列背景


def test_learn_saves_file_and_unblocks_overlay(column_client):
    # 学习前：叠画分割需要背景 → 409 BACKGROUND_NOT_LEARNED
    r = column_client.post(f"{API}/cameras/1/snapshot", json={"overlay": True})
    assert r.status_code == 409 and err(r)["detail"]["reasons"] == ["BACKGROUND_NOT_LEARNED"]

    r = column_client.post(f"{API}/cameras/1/background/learn", json={"frames": 3})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["camera_id"] == 1 and body["bg_mode"] == "column"
    assert body["width"] == CAM_WIDTH and body["frames"] == 3
    assert body["learned_at"] and body["image_url"].startswith("/static/snapshots/")
    assert column_client.get(body["image_url"]).status_code == 200

    ctx = column_client.ctx
    path = background_path(ctx.data_dir, 1)
    assert path.exists()
    saved = ColumnBackground.load(path)
    assert saved.width == CAM_WIDTH
    # 学到的就是皮带颜色（Mock 合成背景带少量噪声）
    assert abs(saved.rgb.mean(axis=0) - BELT).max() < 6

    st = column_client.get(f"{API}/cameras/1/background").json()
    assert st["ready"] is True and st["column"]["learned"] is True
    assert st["column"]["width"] == CAM_WIDTH and st["column"]["frames"] == 3

    # 学习后：空皮带上分割不出颗粒
    r = column_client.post(f"{API}/cameras/1/snapshot", json={"overlay": True})
    assert r.status_code == 200, r.text
    assert r.json()["count"] == 0


def test_learn_default_frames_from_config(column_client):
    r = column_client.post(f"{API}/cameras/1/background/learn")
    assert r.status_code == 200, r.text
    assert r.json()["frames"] == column_client.ctx.cfg.capture.bg_learn_frames


def test_learn_switches_mode_to_column_unless_apply_false(color_client):
    r = color_client.post(f"{API}/cameras/1/background/learn", json={"frames": 2, "apply": False})
    assert r.status_code == 200, r.text
    assert r.json()["bg_mode"] == "color"
    assert color_client.get(f"{API}/params").json()["capture"]["bg_mode"] == "color"

    r = color_client.post(f"{API}/cameras/1/background/learn", json={"frames": 2})
    assert r.status_code == 200, r.text
    assert r.json()["bg_mode"] == "column"
    assert color_client.get(f"{API}/params").json()["capture"]["bg_mode"] == "column"


@pytest.mark.parametrize("frames", [0, -1, 1001])
def test_learn_frames_out_of_range(column_client, frames):
    r = column_client.post(f"{API}/cameras/1/background/learn", json={"frames": frames})
    assert r.status_code == 400
    e = err(r)
    assert e["code"] == "PARAM_OUT_OF_RANGE" and e["detail"]["field"] == "frames"
    assert not background_path(column_client.ctx.data_dir, 1).exists()


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        ("running", "ALREADY_RUNNING"),
        ("paused", "ALREADY_RUNNING"),
        ("sampling", "SAMPLING_IN_PROGRESS"),
    ],
)
def test_learn_rejected_while_busy(column_client, state, reason):
    """running / paused / sampling 时拒绝学习（画面里有物料，且相机在连续采集）；口径同喷阀检测。"""
    from oresorter.runtime.state import RunState

    sm = column_client.ctx.runtime._sm
    sm._state = RunState(state)  # 直接置状态：真正跑起来需要先训练并部署模型，这里只验证拒绝口径
    try:
        r = column_client.post(f"{API}/cameras/1/background/learn", json={"frames": 1})
    finally:
        sm._state = RunState.stopped
    assert r.status_code == 409, r.text
    assert err(r)["detail"]["reasons"] == [reason]
    assert not background_path(column_client.ctx.data_dir, 1).exists()


def test_learn_camera_offline_503(column_client):
    column_client.ctx.cameras[1].close()
    r = column_client.post(f"{API}/cameras/1/background/learn", json={"frames": 1})
    assert r.status_code == 503
    assert err(r)["code"] == "DEVICE_OFFLINE"


# ---------------------------------------------------------------------------- 取固定背景色


def test_color_samples_belt_and_applies(color_client):
    r = color_client.post(f"{API}/cameras/1/background/color")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["applied"] is True and body["bg_mode"] == "color"
    assert max(abs(a - b) for a, b in zip(body["bg_color"], BELT, strict=True)) <= 3
    assert body["roi"] == [0, 0, body["width"], body["height"]]
    assert body["distance_p99"] < body["bg_threshold"] and body["warnings"] == []
    assert color_client.get(body["image_url"]).status_code == 200

    cap = color_client.get(f"{API}/params").json()["capture"]
    assert cap["bg_mode"] == "color" and cap["bg_color"] == body["bg_color"]
    # 用取到的颜色，空皮带上分割不出颗粒（默认纯蓝 [0,0,255] 与这条深蓝皮带差得远）
    r = color_client.post(f"{API}/cameras/1/snapshot", json={"overlay": True})
    assert r.json()["count"] == 0


def test_color_switches_column_mode_to_color(column_client):
    r = column_client.post(f"{API}/cameras/1/background/color")
    assert r.status_code == 200, r.text
    assert column_client.get(f"{API}/params").json()["capture"]["bg_mode"] == "color"
    assert column_client.get(f"{API}/cameras/1/background").json()["ready"] is True


def test_color_apply_false_only_reports(color_client):
    r = color_client.post(f"{API}/cameras/1/background/color", json={"apply": False})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["applied"] is False
    assert max(abs(a - b) for a, b in zip(body["bg_color"], BELT, strict=True)) <= 3
    assert color_client.get(f"{API}/params").json()["capture"]["bg_color"] == [0, 0, 255]


def test_color_with_roi(color_client):
    r = color_client.post(
        f"{API}/cameras/1/background/color", json={"roi": [10, 5, 210, 105], "height": 256}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["roi"] == [10, 5, 210, 105] and body["height"] == 256


@pytest.mark.parametrize(
    "roi",
    [
        [0, 0, 10],  # 少一个数
        [10, 0, 10, 20],  # x0 == x1
        [0, 30, 10, 20],  # y0 > y1
        [-1, 0, 10, 20],
        [0, 0, CAM_WIDTH + 1, 20],  # 超出图像宽度
        [0, 0, 10, 100000],  # 超出图像高度
    ],
)
def test_color_bad_roi_400(color_client, roi):
    r = color_client.post(f"{API}/cameras/1/background/color", json={"roi": roi})
    assert r.status_code == 400, r.text
    e = err(r)
    assert e["code"] == "PARAM_OUT_OF_RANGE" and e["detail"]["field"] == "roi"
    assert color_client.get(f"{API}/params").json()["capture"]["bg_color"] == [0, 0, 255]


def test_color_height_out_of_range(color_client):
    r = color_client.post(f"{API}/cameras/1/background/color", json={"height": 0})
    assert r.status_code == 400 and err(r)["detail"]["field"] == "height"


def test_color_warns_when_region_not_uniform(tmp_path: Path):
    """选区里有物料：色差 p99 超过阈值时给出提示（仍返回中位数颜色）。"""
    with _client(tmp_path, bg_mode="color", particles=60.0) as tc:
        r = tc.post(f"{API}/cameras/1/background/color", json={"apply": False})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["distance_p99"] > body["bg_threshold"]
        assert any("不均匀" in w for w in body["warnings"])
        # 物料占比小时中位数仍是皮带色
        assert max(abs(a - b) for a, b in zip(body["bg_color"], BELT, strict=True)) <= 3


def test_color_camera_offline_503(color_client):
    color_client.ctx.cameras[1].close()
    r = color_client.post(f"{API}/cameras/1/background/color")
    assert r.status_code == 503 and err(r)["code"] == "DEVICE_OFFLINE"
