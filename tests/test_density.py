"""石头密度记录：汇总数字、存图取舍、清理、出错隔离、接口。"""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from oresorter.camera.base import Frame
from oresorter.config import CaptureSettings
from oresorter.runtime import density as D
from oresorter.runtime.pipeline import Pipeline
from oresorter.vision import segment as sg


def _frame(seq: int, value: int = 0) -> Frame:
    img = np.full((256, 64, 3), value, np.uint8)
    return Frame(camera_id=1, seq=seq, line_start=seq * 256, ts=0.0, image=img)


def _sample(cov: float, *, seg: float = 5.0, dropped: int = 0, late: int = 0) -> D.ChunkSample:
    return D.ChunkSample(time.monotonic(), cov, 2, 1, 1.0, seg, 2.0, dropped, late, 0)


def _rec(root: Path, **kw) -> D.DensityRecorder:
    """后台线程不自己转（tick 很长），由 close() 触发收尾，结果确定。"""
    return D.DensityRecorder(
        root, 1, chunk_lines=256, line_rate_hz=21500, tick_s=kw.pop("tick_s", 60.0), **kw
    )


def test_summary_buckets_and_files(tmp_path: Path):
    r = _rec(tmp_path)
    for k in range(4):
        r.add(_frame(k), _sample(0.02))
    for k in range(4, 12):
        r.add(_frame(k), _sample(0.42, seg=20.0, dropped=3, late=k - 3))
    r.close()
    s = r.summary()
    assert s["run_no"] == 1 and s["running"] is False and s["failed"] is False
    assert s["budget_ms"] == 11.9 and s["dropped"] == 3 and s["eject_late"] == 8
    assert s["occupancy_max_pct"] == 42.0
    assert sum(b["chunks"] for b in s["buckets"]) == 12
    low, top = s["buckets"][0], s["buckets"][-1]
    assert (low["from_pct"], low["over_budget_pct"], low["segment_ms"]) == (0, 0.0, [5.0, 5.0])
    assert (top["from_pct"], top["to_pct"], top["over_budget_pct"]) == (40, 100, 100.0)
    names = [p.name for p in D.latest_files(tmp_path, 1)]
    assert names == ["run000001_cam1.csv", "run000001_cam1.json", "run000001_cam1_occ042_0001.jpg"]
    head, row = (tmp_path / names[0]).read_text().splitlines()
    assert len(head.split(",")) == len(row.split(",")) and row.split(",")[2] == "12"
    assert cv2.imread(str(tmp_path / names[2])).shape == (1024, 64, 3)
    assert D.latest_summary(tmp_path, 1) == s
    assert D.latest_summary(tmp_path, 2) is None


def test_image_only_from_consecutive_dense_chunks(tmp_path: Path):
    r = _rec(tmp_path)
    for k in (0, 1, 2, 5, 6, 7):  # 中间丢块，凑不齐连续 4 块
        r.add(_frame(k), _sample(0.5))
    assert r._best is None
    r.close()
    r = _rec(tmp_path)
    for k in range(6):  # 太稀的不存
        r.add(_frame(k), _sample(0.01))
    r.close()
    assert r.run_no == 2 and not list(tmp_path.glob("*.jpg"))


def test_images_keep_the_densest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(D, "IMAGES_PER_RUN", 2)
    r = _rec(tmp_path)
    for i, cov in enumerate((0.1, 0.3, 0.2, 0.05)):
        for k in range(4):
            r.add(_frame(i * 10 + k), _sample(cov))
        r._save_best()
    r.close()
    got = sorted(p.name[-12:-9] for p in tmp_path.glob("*.jpg"))
    assert got == ["020", "030"]


def test_prune_keeps_recent_and_foreign_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(D, "KEEP_RUNS", 3)
    monkeypatch.setattr(D, "KEEP_IMAGE_RUNS", 2)
    for n in range(1, 6):
        (tmp_path / f"run{n:06d}_cam1.csv").write_text("x")
        (tmp_path / f"run{n:06d}_cam1_occ010_0001.jpg").write_text("x")
    (tmp_path / "run000001_cam2.csv").write_text("x")
    (tmp_path / "notes.txt").write_text("x")
    r = _rec(tmp_path)
    r.close()
    assert r.run_no == 6
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "notes.txt",
        "run000001_cam2.csv",
        "run000004_cam1.csv",
        "run000005_cam1.csv",
        "run000005_cam1_occ010_0001.jpg",
    ]


def test_low_disk_writes_nothing(tmp_path: Path):
    r = _rec(tmp_path, min_free_mb=1e12)
    for k in range(4):
        r.add(_frame(k), _sample(0.5))
    r.close()
    assert not list(tmp_path.iterdir()) and r.summary()["buckets"]


def test_background_error_stops_recording_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    r = _rec(tmp_path)

    def boom(row):
        raise OSError("disk")

    monkeypatch.setattr(r, "_write_row", boom)
    r.add(_frame(0), _sample(0.5))
    r.close()
    assert r.failed and r.summary()["failed"] is True
    r.add(_frame(1), _sample(0.5))  # 之后的调用直接忽略
    assert not r._samples


def test_coarse_cache_coverage():
    img = np.empty((1024, 2048, 3), np.uint8)
    img[:] = (0, 0, 255)
    img[768:, 512:1024] = (220, 40, 30)
    cache = sg.CoarseCache()
    assert cache.coverage(256, 0, 2048) is None
    cfg = CaptureSettings(bg_mode="color", bg_color=[0, 0, 255])
    sg.segment(img, None, cfg, coarse_cache=cache, origin_line=0)
    assert cache.coverage(256, 0, 2048) == pytest.approx(0.25)
    assert cache.coverage(1024, 0, 2048) == pytest.approx(0.0625)
    assert cache.coverage(256, 512, 1024) == pytest.approx(1.0)


def test_pipeline_records_and_survives_recorder_error(ctx, monkeypatch: pytest.MonkeyPatch):
    ctx.cfg.capture.bg_mode = "color"
    pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
    pipe.start()
    deadline = time.monotonic() + 20
    while pipe.stats()["chunks"] < 12 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert pipe.stop()
    s = ctx.density[1].summary()
    assert s["running"] is False and sum(b["chunks"] for b in s["buckets"]) >= 12
    assert s["occupancy_max_pct"] > 0

    def boom(self, frame, sample):
        raise RuntimeError("x")

    monkeypatch.setattr(D.DensityRecorder, "add", boom)
    pipe.start()
    base = pipe.stats()["chunks"]
    while pipe.stats()["chunks"] < base + 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    st = pipe.stats()
    assert pipe.stop()
    assert st["chunks"] >= base + 3 and st["errors"] == 0


def test_density_api(client):
    r = client.get("/api/v1/run/density")
    assert r.status_code == 200 and r.json()["run_no"] == 0
    assert client.get("/api/v1/run/density?camera_id=99").status_code == 404
    assert client.get("/api/v1/run/density/export").status_code == 404
    root = client.ctx.data_dir / "density"
    rec = _rec(root)
    for k in range(4):
        rec.add(_frame(k), _sample(0.3))
    rec.close()
    body = client.get("/api/v1/run/density?camera_id=1").json()  # 从磁盘读最近一次
    assert body["run_no"] == 1 and body["images"] == 1
    r = client.get("/api/v1/run/density/export")
    assert r.status_code == 200 and "density_cam1.zip" in r.headers["content-disposition"]
    names = zipfile.ZipFile(io.BytesIO(r.content)).namelist()
    assert len(names) == 3 and names[0] == "run000001_cam1.csv"


def test_joined_chunks_count_as_several(tmp_path: Path):
    """几块接成一块处理的：块数、时长按原始块数算，可用时间也是几块的；存的图仍是 1024 行。"""
    r = _rec(tmp_path)
    for k in range(4):
        r.add(_frame(k), _sample(0.42, seg=5.0))
    seq = 3
    for _ in range(4):  # 每次三块一起，处理用了 30 ms：三块的可用时间是 35.7 ms，不算超时
        seq += 3
        img = np.full((768, 64, 3), 7, np.uint8)
        frame = Frame(camera_id=1, seq=seq, line_start=(seq - 2) * 256, ts=0.0, image=img, chunks=3)
        r.add(frame, D.ChunkSample(time.monotonic(), 0.42, 2, 1, 9.0, 30.0, 2.0, 0, 0, 0, 3))
    r.close()
    s = r.summary()
    top = s["buckets"][-1]
    assert top["chunks"] == 16 and top["over_budget_pct"] == 0.0
    assert top["seconds"] == round(16 * 256 / 21500, 1)
    assert top["segment_ms"] == [round((4 * 5.0 + 4 * 30.0) / 16, 1), 30.0]
    assert top["wait_ms"] == [round((4 * 1.0 + 12 * 9.0) / 16, 1), 9.0]
    names = [p.name for p in D.latest_files(tmp_path, 1)]
    row = (tmp_path / names[0]).read_text().splitlines()[1].split(",")
    assert row[2] == "16"
    assert cv2.imread(str(tmp_path / names[2])).shape == (1024, 64, 3)
