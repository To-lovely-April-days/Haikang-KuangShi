"""降像素处理（``capture.half_res``）：缩图函数、喷头映射与背景的换算、分选流水线开/关结果对比、
训练时样本缩小与模型信息里的 ``proc_scale``。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from oresorter.config import AppConfig, CaptureSettings
from oresorter.fsutil import read_json
from oresorter.ml.dataset import SampleDataset
from oresorter.ml.infer import read_model_meta
from oresorter.ml.train import TrainConfig, TrainError, run
from oresorter.runtime.pipeline import HALF_RES_SCALE, CaptureSink, Pipeline, proc_settings
from oresorter.vision import preprocess
from oresorter.vision.background import ColumnBackground
from oresorter.vision.nozzle import NozzleMap
from tests.test_pipeline import CHUNK, FakeClassifier, make_ctx, pipe_cfg, wait_until
from tests.test_train import CLASSES as TRAIN_CLASSES
from tests.test_train import make_model_dir, small_cfg

# --------------------------------------------------------------------------------------
# 缩图
# --------------------------------------------------------------------------------------


def test_shrink_averages_blocks_and_factor_one_is_identity():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (8, 12, 3), dtype=np.uint8)
    assert preprocess.shrink(img, 1) is img
    out = preprocess.shrink(img, 2)
    assert out.shape == (4, 6, 3) and out.dtype == np.uint8
    want = img.reshape(4, 2, 6, 2, 3).astype(np.float64).mean(axis=(1, 3))
    assert np.abs(out.astype(np.float64) - want).max() <= 0.5


def test_shrink_pads_odd_sizes_with_edge_and_transparent_alpha():
    rgba = np.zeros((5, 7, 4), np.uint8)
    rgba[:, :, :3] = 100
    rgba[:, :, 3] = 255
    out = preprocess.shrink(rgba, 2)
    assert out.shape == (3, 4, 4)
    assert (out[:, :, :3] == 100).all(), "补出来的颜色是边缘像素的颜色"
    assert (out[:2, :3, 3] == 255).all()
    # 补出来的行、列是透明的：最后一行 / 一列只有一半是矿石
    assert (out[2, :3, 3] == 128).all() and (out[:2, 3, 3] == 128).all() and out[2, 3, 3] == 64
    assert rgba.shape == (5, 7, 4), "不改调用方的数组"


@pytest.mark.parametrize("bad", [0, -1])
def test_shrink_rejects_bad_factor(bad):
    with pytest.raises(ValueError):
        preprocess.shrink(np.zeros((4, 4, 3), np.uint8), bad)
    with pytest.raises(ValueError):
        preprocess.shrink(np.zeros((4, 4), np.uint8), 2)


# --------------------------------------------------------------------------------------
# 喷头映射、背景、分割参数的换算
# --------------------------------------------------------------------------------------


def test_nozzle_map_scaled_matches_full_resolution_lookup():
    nm = NozzleMap(0, 4096, 64, camera_index=1)
    half = nm.scaled(2)
    assert half.n == 64 and half.ranges() == [(a // 2, b // 2) for a, b in nm.ranges()]
    assert half.to_global(3) == nm.to_global(3)
    for x in range(0, 4096, 37):
        assert half.pixel_to_nozzle(x // 2) == nm.pixel_to_nozzle(x)
    assert nm.scaled(1) is nm


def test_nozzle_map_scaled_folds_in_offset_and_rounds_to_nearest_column():
    # 每个喷头 65 / 64 个像素混着分，图像从传感器第 100 列开始
    nm = NozzleMap(133, 4000, 60, reverse=True)
    half = nm.scaled(2, offset_x=100)
    assert half.reverse is True and half.n == 60
    full = nm.ranges()[::-1]  # 按像素从左到右
    got = half.ranges()[::-1]
    for (a, _), (ha, _) in zip(full, got, strict=True):
        assert abs((a - 100) / 2 - ha) <= 0.5, "分界落在最近的一列上"
    for x in range(133, 4000, 53):  # 离分界 1 个像素以上的列，喷头号不变
        z = nm.pixel_to_nozzle(x)
        a, b = nm.range_of(z)
        if a + 1 < x < b - 1:
            assert half.pixel_to_nozzle((x - 100) // 2) == z


def test_nozzle_map_scaled_rejects_when_a_nozzle_gets_no_pixel():
    nm = NozzleMap(0, 96, 64)  # 每个喷头 1~2 个像素
    with pytest.raises(ValueError, match="分不到 1 个像素"):
        nm.scaled(2)
    with pytest.raises(ValueError):
        NozzleMap(0, 4096, 64).scaled(0)


def test_nozzle_maps_with_different_bounds_are_not_equal():
    assert NozzleMap(0, 128, 64) == NozzleMap(0, 128, 64)
    assert NozzleMap(0, 256, 64).scaled(2) == NozzleMap(0, 128, 64)
    assert NozzleMap(0, 258, 64).scaled(2, offset_x=1) != NozzleMap(0, 129, 64)


def test_column_background_shrunk_averages_neighbouring_columns():
    bg = ColumnBackground()
    rgb = np.zeros((7, 3), np.float32)
    rgb[:, 0] = np.arange(7) * 10
    bg._set_rgb(rgb)
    assert bg.shrunk(1) is bg
    half = bg.shrunk(2)
    assert half.width == 4
    assert np.allclose(half.rgb[:, 0], [5, 25, 45, 60])  # 最后一列按边缘补齐
    with pytest.raises(ValueError):
        bg.shrunk(0)


def test_proc_settings_scales_lengths_up_and_areas_by_square():
    s = CaptureSettings(
        erode_px=1, dilate_px=2, margin_px=9, min_area_px=401, max_area_px=2_000_000
    )
    assert proc_settings(s, 1) is s
    h = proc_settings(s, 2)
    assert (h.erode_px, h.dilate_px, h.margin_px) == (1, 1, 5)
    assert (h.min_area_px, h.max_area_px) == (100, 500_000)
    assert h.bg_threshold == s.bg_threshold and h.half_res == s.half_res
    assert proc_settings(CaptureSettings(min_area_px=0, max_area_px=3), 2).max_area_px == 1


# --------------------------------------------------------------------------------------
# 流水线
# --------------------------------------------------------------------------------------


def _half_ctx(tmp_path: Path, on: bool, **over):
    c = make_ctx(pipe_cfg(tmp_path, **{"capture.half_res": on, **over}))
    c.start()
    return c


def test_half_res_is_off_by_default_and_only_used_for_sorting(tmp_path: Path):
    assert CaptureSettings().half_res is False
    ctx = _half_ctx(tmp_path, True)
    try:
        sort = Pipeline(ctx, ctx.cameras[1], mode="sort")
        assert sort.proc_scale == HALF_RES_SCALE and sort.stats()["proc_scale"] == 2
        ctx.store.create(1, "m1")
        sink = CaptureSink(ctx.store.samples(1), "A", 1, max_samples=4, max_frames=50)
        cap = Pipeline(ctx, ctx.cameras[1], mode="capture", sink=sink)
        assert cap.proc_scale == 1, "采样始终按原像素存"
    finally:
        ctx.stop()


def test_half_res_gives_the_same_blow_commands_as_full_resolution(tmp_path: Path):
    """同样的图块分别走原像素和降像素：矿石颗数一样，喷头区间、开关阀时刻只差在一个缩小后像素以内。"""
    ctx_full = _half_ctx(tmp_path / "full", False)
    ctx_half = _half_ctx(tmp_path / "half", True)
    try:
        for c in (ctx_full, ctx_half):
            c.classifier = FakeClassifier("C")  # type: ignore[assignment]
        full = Pipeline(ctx_full, ctx_full.cameras[1], mode="sort")
        half = Pipeline(ctx_half, ctx_half.cameras[1], mode="sort")
        assert (full.proc_scale, half.proc_scale) == (1, 2)
        cam = ctx_full.cameras[1]
        cam.start_stream(CHUNK)
        a_items, b_items, a_n, b_n = [], [], 0, 0
        try:
            for _ in range(24):
                frame = cam.get_frame(2.0)
                assert frame is not None
                ra, rb = full.process_frame(frame), half.process_frame(frame)
                assert rb.line_start == frame.line_start // 2
                a_n, b_n = a_n + len(ra.particles), b_n + len(rb.particles)
                a_items += ra.eject
                b_items += rb.eject
                for p in rb.particles:  # 处理图是缩小后的：外框落在一半宽的图里，小图也是一半大
                    assert p.bbox[0] + p.bbox[2] <= frame.width // 2
                    assert p.crop_rgba.shape[0] == p.bbox[3] + 2 * 4
        finally:
            cam.stop_stream()
        assert a_n >= 20, "合成画面里应该有足够多的矿石"
        # 压在最后一块底边上的那一两颗，一边算过完了、另一边可能还没有
        assert abs(a_n - b_n) <= 2
        rate = full.sink.line_clock.rate
        assert half.sink.line_clock.rate == pytest.approx(rate / 2, rel=0.02)
        tol_s = 4.0 / rate  # 缩小后的 2 行 = 原来的 4 行
        unmatched = 0
        rest = list(b_items)
        for a in a_items:
            hit = [
                b
                for b in rest
                if abs(b.nozzle_first - a.nozzle_first) <= 1
                and abs(b.nozzle_last - a.nozzle_last) <= 1
                and abs(b.t_open - a.t_open) <= tol_s
                and abs(b.t_open + b.duration - a.t_open - a.duration) <= tol_s
            ]
            if hit:
                rest.remove(hit[0])
            else:
                unmatched += 1
        assert len(a_items) >= 20
        assert unmatched <= 2 and len(rest) <= 2, (unmatched, len(rest), len(a_items))
        assert half.stats()["line_rate_est"] == pytest.approx(
            full.stats()["line_rate_est"], rel=0.02
        )
    finally:
        ctx_full.stop()
        ctx_half.stop()


def test_half_res_threaded_run_blows_and_takes_effect_only_at_next_start(tmp_path: Path):
    ctx = _half_ctx(tmp_path, False)
    try:
        ctx.classifier = FakeClassifier("C")  # type: ignore[assignment]
        pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
        pipe.start()
        try:
            wait_until(lambda: pipe.stats()["chunks"] >= 2, timeout=10)
            on = ctx.cfg.capture.model_copy(update={"half_res": True})
            pipe.update_capture_settings(on)
            assert pipe.proc_scale == 1, "运行中改开关不换倍数"
        finally:
            assert pipe.stop() is True
        rx = ctx.mcu.model.eject_rx  # type: ignore[attr-defined]
        pipe.start()
        try:
            assert pipe.proc_scale == 2
            wait_until(lambda: ctx.mcu.model.eject_rx > rx, timeout=15)  # type: ignore[attr-defined]
            wait_until(lambda: pipe.stats()["chunks"] >= 6, timeout=10)
        finally:
            assert pipe.stop() is True
        st = pipe.stats()
        assert st["errors"] == 0 and st["eject_failed"] == 0 and st["proc_scale"] == 2
        assert st["model_proc_scale"] == 1
        pipe.update_capture_settings(ctx.cfg.capture.model_copy(update={"half_res": False}))
        pipe.start()
        try:
            assert pipe.proc_scale == 1
        finally:
            assert pipe.stop() is True
    finally:
        ctx.stop()


def test_half_res_falls_back_when_chunk_lines_are_odd(tmp_path: Path, caplog):
    cfg = pipe_cfg(tmp_path, **{"capture.half_res": True})
    data = cfg.model_dump(mode="json")
    data["cameras"][0]["runtime_chunk_lines"] = 255
    ctx = make_ctx(AppConfig.model_validate(data))
    ctx.start()
    try:
        with caplog.at_level("WARNING"):
            pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
        assert pipe.proc_scale == 1
        assert any("降像素处理已打开但用不了" in r.getMessage() for r in caplog.records)
    finally:
        ctx.stop()


def test_half_res_with_learned_column_background(tmp_path: Path):
    ctx = _half_ctx(tmp_path, True)
    try:
        cam = ctx.cameras[1]
        bg = ColumnBackground()
        bg._set_rgb(np.tile(np.array([[0, 0, 255]], np.float32), (cam.cfg.width, 1)))
        ctx.backgrounds[1] = bg
        ctx.classifier = FakeClassifier("C")  # type: ignore[assignment]
        pipe = Pipeline(ctx, cam, mode="sort")
        pipe.update_capture_settings(ctx.cfg.capture.model_copy(update={"bg_mode": "column"}))
        cam.start_stream(CHUNK)
        try:
            n = 0
            for _ in range(8):
                frame = cam.get_frame(2.0)
                assert frame is not None
                n += len(pipe.process_frame(frame).particles)
        finally:
            cam.stop_stream()
        assert n > 0
        assert bg.width == cam.cfg.width, "原来的背景不动，缩小的是另一份"
    finally:
        ctx.stop()


# --------------------------------------------------------------------------------------
# 训练
# --------------------------------------------------------------------------------------


def test_dataset_shrinks_samples_before_to_tensor(tmp_path: Path):
    rng = np.random.default_rng(5)
    rgba = rng.integers(0, 256, (41, 37, 4), dtype=np.uint8)
    rgba[:, :, 3] = np.where(rgba[:, :, 3] > 100, 255, 0)
    path = tmp_path / "s.png"
    assert cv2.imwrite(str(path), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    plain = SampleDataset([(path, 0)], 32, train=False)[0][0].numpy()
    half = SampleDataset([(path, 0)], 32, train=False, proc_scale=2)[0][0].numpy()
    assert np.array_equal(plain, preprocess.to_tensor(rgba, 32))
    assert np.array_equal(half, preprocess.to_tensor(preprocess.shrink(rgba, 2), 32))
    assert not np.array_equal(plain, half)
    with pytest.raises(ValueError):
        SampleDataset([(path, 0)], 32, train=False, proc_scale=0)


def test_train_config_only_accepts_scale_one_or_two():
    small_cfg(proc_scale=2)
    with pytest.raises(TrainError):
        small_cfg(proc_scale=3)
    assert TrainConfig().proc_scale == 1


def test_training_records_proc_scale_in_model_meta(tmp_path: Path):
    mdir = make_model_dir(tmp_path, dict.fromkeys(TRAIN_CLASSES, 8))
    run(mdir, None, small_cfg(proc_scale=2, max_epochs=1, head_epochs=0, image_size=32))
    assert read_json(mdir / "meta.json")["proc_scale"] == 2
    assert read_model_meta(mdir)["proc_scale"] == 2
    # 重新按原像素训练后改回 1
    run(mdir, None, small_cfg(max_epochs=1, head_epochs=0, image_size=32))
    assert read_json(mdir / "meta.json")["proc_scale"] == 1
    assert read_model_meta(mdir)["proc_scale"] == 1


def test_old_models_without_proc_scale_read_as_full_resolution(tmp_path: Path):
    mdir = tmp_path / "models" / "3"
    mdir.mkdir(parents=True)
    (mdir / "meta.json").write_text('{"classes": ["A", "B"], "image_size": 160}', encoding="utf-8")
    assert read_model_meta(mdir)["proc_scale"] == 1
    (mdir / "meta.json").write_text(
        '{"classes": ["A", "B"], "image_size": 160, "proc_scale": 2}', encoding="utf-8"
    )
    assert read_model_meta(mdir)["proc_scale"] == 2
