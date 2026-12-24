"""分割：数量/位置/面积精度、margin 与越界填充、alpha 只含本颗粒、触边、面积过滤、color/column 一致、
拆粘连、排序、辅助函数、性能，以及合成数据（make_sample_set / make_frames / make_belt / CLI）产物。"""

from __future__ import annotations

import importlib.util
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from oresorter.camera.mock import CLASS_PALETTE, draw_particle, synth_block
from oresorter.config import CaptureSettings
from oresorter.vision import segment as sg
from oresorter.vision import synthetic as syn
from oresorter.vision.background import ColorBackground, ColumnBackground

BLUE = (0, 0, 255)
RED = CLASS_PALETTE["A"]
GREEN = CLASS_PALETTE["B"]
REPO = Path(__file__).resolve().parent.parent


def _settings(**over) -> CaptureSettings:
    base: dict = {"bg_mode": "color", "bg_color": list(BLUE)}
    base.update(over)
    return CaptureSettings(**base)


def _canvas(h: int, w: int) -> np.ndarray:
    img = np.empty((h, w, 3), np.uint8)
    img[:] = BLUE
    return img


def _truth(img: np.ndarray) -> list[tuple[tuple[int, int, int, int], int]]:
    """由"与背景色不同的像素"得到的真值连通域 [(bbox, area)]（要求 bg_noise=0）。"""
    mask = np.any(img != np.array(BLUE, np.uint8), axis=2).astype(np.uint8) * 255
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [
        ((int(st[i][0]), int(st[i][1]), int(st[i][2]), int(st[i][3])), int(st[i][4]))
        for i in range(1, n)
    ]


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    return inter / (aw * ah + bw * bh - inter)


def _grid_image(
    rng: np.random.Generator, rows: int, cols: int, *, cell: int = 120, diameter=(60, 100)
) -> tuple[np.ndarray, list[tuple[str, tuple[int, int, int, int]]]]:
    """确定性的不重叠布局：每个格子中央一颗矿石。"""
    img = _canvas(rows * cell, cols * cell)
    names = list(CLASS_PALETTE)
    labels = []
    k = 0
    for r in range(rows):
        for c in range(cols):
            d = int(rng.integers(diameter[0], diameter[1] + 1))
            cls = names[k % len(names)]
            bbox = draw_particle(
                img, rng, c * cell + cell // 2, r * cell + cell // 2, d, CLASS_PALETTE[cls]
            )
            labels.append((cls, bbox))
            k += 1
    return img, labels


def _assert_matches_truth(img: np.ndarray, particles: list[sg.Particle]) -> None:
    truth = _truth(img)
    assert len(particles) == len(truth)
    for bbox, area in truth:
        best = max(particles, key=lambda p: _iou(bbox, p.bbox))
        assert _iou(bbox, best.bbox) > 0.8, (bbox, best.bbox)
        assert abs(best.area - area) / area < 0.15, (best.area, area)


# ---------------------------------------------------------------------------- 精度


def test_grid_layout_exact_count_and_boxes():
    img, labels = _grid_image(np.random.default_rng(1), 3, 5)
    particles = sg.segment(img, None, _settings())
    assert len(particles) == len(labels) == 15
    for _, bbox in labels:
        best = max(particles, key=lambda p: _iou(bbox, p.bbox))
        assert _iou(bbox, best.bbox) > 0.8
    _assert_matches_truth(img, particles)


def test_synth_block_matches_truth_components():
    rng = np.random.default_rng(3)
    img, labels = synth_block(rng, 1024, 768, n_particles=12, diameter_range=(60, 160), bg_noise=0)
    assert len(labels) == 12
    particles = sg.segment(img, None, _settings())
    _assert_matches_truth(img, particles)  # 粘连颗粒在真值里也是一个连通域，数量应完全一致
    for p in particles:
        assert p.area == int((p.crop_rgba[:, :, 3] == 255).sum())


def test_symmetric_morphology_recovers_near_exact_masks():
    """erode=dilate 为开运算：只会抹掉零星凸角像素，bbox 不变、面积最多少 1%。"""
    img, _ = _grid_image(np.random.default_rng(4), 2, 3)
    particles = sg.segment(img, None, _settings(erode_px=1, dilate_px=1))
    for bbox, area in _truth(img):
        best = max(particles, key=lambda p: _iou(bbox, p.bbox))
        assert best.bbox == bbox
        assert 0 <= area - best.area < 0.01 * area


def test_noisy_empty_belt_has_no_false_positives():
    img, _ = synth_block(np.random.default_rng(0), 1024, 256, n_particles=0, bg_noise=6)
    assert sg.segment(img, None, _settings()) == []
    assert sg.foreground_mask(img, None, _settings()).max() == 0


# ---------------------------------------------------------------------------- Particle 字段


def test_particle_fields_and_crop_geometry():
    img = _canvas(200, 300)
    cv2.circle(img, (150, 100), 30, RED, -1)
    (p,) = sg.segment(img, None, _settings(margin_px=8))
    x, y, w, h = p.bbox
    assert p.trailing_y == y + h - 1
    assert x <= p.centroid_x <= x + w and y <= p.centroid_y <= y + h
    assert abs(p.centroid_x - 150) < 1.0 and abs(p.centroid_y - 100) < 1.0
    assert p.crop_rgba.shape == (h + 16, w + 16, 4) and p.crop_rgba.dtype == np.uint8
    assert p.area == int((p.crop_rgba[:, :, 3] == 255).sum())
    assert set(np.unique(p.crop_rgba[:, :, 3]).tolist()) <= {0, 255}
    assert np.array_equal(p.crop_rgba[8 : 8 + h, 8 : 8 + w, :3], img[y : y + h, x : x + w])
    assert not p.touches_top and not p.touches_bottom and not p.truncated
    assert p.trailing_line == -1 and isinstance(p.extra["label"], int)
    assert p.x_range == (x, x + w - 1) and p.width == w and p.height == h
    d = p.to_dict()
    assert d["bbox"] == [x, y, w, h] and d["area_px"] == p.area and d["trailing_line"] == -1


def test_margin_out_of_bounds_filled_with_background():
    img = _canvas(100, 100)
    cv2.circle(img, (12, 10), 8, RED, -1)
    m = 8
    (p,) = sg.segment(img, None, _settings(margin_px=m, min_area_px=0))
    x, y, w, h = p.bbox
    ox, oy = m - x, m - y  # 越界的列数/行数
    assert ox > 0 and oy > 0
    crop = p.crop_rgba
    assert crop.shape == (h + 2 * m, w + 2 * m, 4)
    assert (crop[:, :ox, :3] == np.array(BLUE, np.uint8)).all()
    assert (crop[:oy, :, :3] == np.array(BLUE, np.uint8)).all()
    assert crop[:, :ox, 3].max() == 0 and crop[:oy, :, 3].max() == 0
    # 图内部分原样复制
    assert np.array_equal(crop[oy:, ox:, :3], img[: y + h + m, : x + w + m])
    # margin=0 → crop 恰好是 bbox
    (p0,) = sg.segment(img, None, _settings(margin_px=0, min_area_px=0))
    assert p0.crop_rgba.shape == (p0.bbox[3], p0.bbox[2], 4)


def test_margin_out_of_bounds_uses_column_background_color():
    """column 模式下越界填充用的是该列学到的背景色，而不是固定蓝色。"""
    w = 120
    belt = _canvas(16, w)
    belt[:, :, 1] = np.linspace(0, 120, w).astype(np.uint8)[None, :]  # 列向渐变
    bg = ColumnBackground()
    bg.learn([belt])
    img = belt[:1].repeat(100, axis=0).copy()
    cv2.circle(img, (60, 6), 5, RED, -1)  # 顶部越界
    (p,) = sg.segment(img, bg, _settings(bg_mode="column", margin_px=8, min_area_px=0))
    x, y, w_, _h = p.bbox
    oy = 8 - y
    assert oy > 0
    expected = bg.row_rgb(x - 8, x + w_ + 8)
    assert np.array_equal(p.crop_rgba[0, :, :3], expected)
    assert p.crop_rgba[:oy, :, 3].max() == 0


def test_alpha_contains_only_own_particle():
    img = _canvas(100, 140)
    cv2.circle(img, (40, 50), 15, RED, -1)
    cv2.circle(img, (76, 50), 15, GREEN, -1)  # 间隔 6 px，不接触，但 margin=8 会把对方框进来
    # 用对称形态学（开运算），mask ⊆ 颗粒像素，便于断言 alpha=255 的像素都是前景色
    left, right = sg.segment(img, None, _settings(margin_px=8, erode_px=1, dilate_px=1))
    assert left.bbox[0] < right.bbox[0]
    for p in (left, right):
        assert p.area == int((p.crop_rgba[:, :, 3] == 255).sum())
        rgb = p.crop_rgba[:, :, :3].astype(int)
        alpha = p.crop_rgba[:, :, 3]
        not_blue = np.abs(rgb - np.array(BLUE)).sum(axis=2) > 60
        assert (not_blue & (alpha == 0)).sum() > 20, "框内应含对方颗粒的像素且 alpha 为 0"
        assert not (alpha == 255)[~not_blue].any(), "alpha=255 的像素必须是前景颜色"
    # 左颗粒 crop 右侧含绿色像素，右颗粒 crop 左侧含红色像素
    lc = left.crop_rgba[:, :, :3].reshape(-1, 3)
    rc = right.crop_rgba[:, :, :3].reshape(-1, 3)
    assert (np.abs(lc.astype(int) - np.array(GREEN)).sum(axis=1) < 30).any()
    assert (np.abs(rc.astype(int) - np.array(RED)).sum(axis=1) < 30).any()


def test_touches_top_and_bottom_flags():
    img = _canvas(200, 300)
    cv2.circle(img, (50, 0), 20, RED, -1)  # 跨上边
    cv2.circle(img, (150, 100), 20, RED, -1)  # 中间
    cv2.circle(img, (250, 199), 20, RED, -1)  # 跨下边
    ps = sorted(sg.segment(img, None, _settings()), key=lambda p: p.bbox[0])
    assert [p.touches_top for p in ps] == [True, False, False]
    assert [p.touches_bottom for p in ps] == [False, False, True]
    assert ps[0].bbox[1] == 0 and ps[2].bbox[1] + ps[2].bbox[3] == 200


def test_area_filter():
    img = _canvas(200, 200)
    cv2.circle(img, (50, 50), 5, RED, -1)  # ≈ 80 px
    cv2.circle(img, (140, 140), 30, RED, -1)  # ≈ 2800 px
    assert len(sg.segment(img, None, _settings(min_area_px=0))) == 2
    big = sg.segment(img, None, _settings(min_area_px=400))
    assert len(big) == 1 and big[0].area > 2000
    small = sg.segment(img, None, _settings(min_area_px=0, max_area_px=1000))
    assert len(small) == 1 and small[0].area < 200
    assert sg.segment(img, None, _settings(min_area_px=5000)) == []


# ---------------------------------------------------------------------------- 背景模式


def test_column_mode_matches_color_mode():
    img, _ = synth_block(
        np.random.default_rng(7), 512, 384, n_particles=8, diameter_range=(50, 120)
    )
    blank = _canvas(32, 512)
    bg = ColumnBackground()
    bg.learn([blank, blank[:16]])
    a = sg.segment(img, None, _settings())
    b = sg.segment(img, bg, _settings(bg_mode="column"))
    assert len(a) == len(b) > 0
    for pa, pb in zip(a, b, strict=True):
        assert pa.bbox == pb.bbox and pa.area == pb.area
        assert np.array_equal(pa.crop_rgba, pb.crop_rgba)
    # 显式传 ColorBackground 也等价
    c = sg.segment(img, ColorBackground(BLUE), _settings())
    assert [p.bbox for p in c] == [p.bbox for p in a]


def test_column_mode_requires_learned_background():
    img = _canvas(32, 64)
    with pytest.raises(ValueError, match="背景"):
        sg.segment(img, None, _settings(bg_mode="column"))
    with pytest.raises(ValueError, match="背景"):
        sg.segment(img, ColumnBackground(), _settings(bg_mode="column"))
    bg = ColumnBackground()
    bg.learn([_canvas(4, 32)])
    with pytest.raises(ValueError, match="宽度"):
        sg.segment(img, bg, _settings(bg_mode="column"))


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        sg.segment(np.zeros((32, 64), np.uint8), None, _settings())
    with pytest.raises(ValueError):
        sg.segment(np.zeros((32, 64, 3), np.float32), None, _settings())
    with pytest.raises(ValueError):
        sg.foreground_mask(np.zeros((0, 64, 3), np.uint8), None, _settings())


def test_foreground_mask_values():
    img, _ = _grid_image(np.random.default_rng(9), 2, 2)
    mask = sg.foreground_mask(img, None, _settings())
    assert mask.dtype == np.uint8 and mask.shape == img.shape[:2]
    assert set(np.unique(mask).tolist()) == {0, 255}
    truth_area = sum(a for _, a in _truth(img))
    assert abs(int((mask > 0).sum()) - truth_area) / truth_area < 0.15


# ---------------------------------------------------------------------------- 拆粘连


def _two_tangent_circles(r1: int = 40, r2: int = 40) -> np.ndarray:
    img = _canvas(200, 300)
    cv2.circle(img, (100, 100), r1, RED, -1)
    cv2.circle(img, (100 + r1 + r2 - 2, 100), r2, RED, -1)  # 重叠 2 px，保证 8 连通粘连
    return img


def test_split_touching_separates_tangent_equal_circles():
    img = _two_tangent_circles()
    off = sg.segment(img, None, _settings())
    on = sg.segment(img, None, _settings(split_touching=True))
    assert len(off) == 1
    assert len(on) >= len(off)
    assert len(on) == 2
    areas = sorted(p.area for p in on)
    assert areas[0] / areas[1] > 0.9, f"等大相切圆应被对称切开，得到 {areas}"
    assert sum(areas) == off[0].area, "拆分不丢像素"
    for p in on:
        assert p.extra["split_from"] == off[0].extra["label"]
        assert p.area == int((p.crop_rgba[:, :, 3] == 255).sum())
    assert on[0].bbox[0] < on[1].bbox[0]
    assert on[0].bbox[0] + on[0].bbox[2] <= on[1].bbox[0] + 3


def test_split_touching_unequal_circles_and_tangent_ellipses():
    img = _two_tangent_circles(50, 20)
    off = sg.segment(img, None, _settings())
    on = sg.segment(img, None, _settings(split_touching=True))
    assert len(on) >= len(off) and len(on) == 2
    big = max(on, key=lambda p: p.area)
    assert abs(big.area - np.pi * 50**2) / (np.pi * 50**2) < 0.1
    ell = _canvas(300, 400)
    cv2.ellipse(ell, (120, 150), (60, 40), 0, 0, 360, RED, -1)
    cv2.ellipse(ell, (238, 150), (60, 40), 0, 0, 360, GREEN, -1)
    assert len(sg.segment(ell, None, _settings())) == 1
    assert len(sg.segment(ell, None, _settings(split_touching=True))) == 2


def test_split_touching_does_not_oversplit_isolated_particles():
    img, labels = _grid_image(np.random.default_rng(11), 3, 4)
    off = sg.segment(img, None, _settings())
    on = sg.segment(img, None, _settings(split_touching=True))
    assert len(on) == len(off) == len(labels)
    assert [p.bbox for p in on] == [p.bbox for p in off]
    ell = _canvas(300, 300)
    cv2.ellipse(ell, (150, 150), (80, 30), 30, 0, 360, RED, -1)
    assert len(sg.segment(ell, None, _settings(split_touching=True))) == 1
    single = np.zeros((60, 60), np.uint8)
    cv2.circle(single, (30, 30), 20, 255, -1)
    assert sg.split_touching_mask(single) is None
    assert sg.split_touching_mask(np.zeros((2, 2), np.uint8)) is None


def test_split_touching_mask_partition_properties():
    mask = np.zeros((200, 300), np.uint8)
    cv2.circle(mask, (100, 100), 40, 255, -1)
    cv2.circle(mask, (178, 100), 40, 255, -1)
    parts = sg.split_touching_mask(mask)
    assert parts is not None and len(parts) == 2
    union = np.zeros_like(mask, bool)
    for p in parts:
        assert p.dtype == bool and p.shape == mask.shape
        assert not (union & p).any(), "碎片互不重叠"
        union |= p
    assert np.array_equal(union, mask > 0), "碎片并集等于原掩码"


def test_split_touching_solid_blocks_do_not_crash_and_stay_fast():
    """掩码里没有 0 像素（矩形、贯穿块的长条、整帧前景）时 distanceTransform 曾返回 ≈65535 →
    巨型核 → cv2.error（1 s+ 后从 segment 冒出）。现在 bbox 外补一圈 0：这些连通域只有一个峰，
    判为不可拆，且耗时与颗粒大小无关。"""
    s_on = _settings(split_touching=True, erode_px=0, dilate_px=0)  # 不做形态学，便于断言精确 bbox
    rect = _canvas(200, 400)
    rect[40:160, 100:260] = RED
    (p,) = sg.segment(rect, None, s_on)
    assert p.bbox == (100, 40, 160, 120) and p.area == 160 * 120
    strip = _canvas(200, 400)
    strip[:, 100:260] = RED  # 贯穿上下边的长条
    (p,) = sg.segment(strip, None, s_on)
    assert p.touches_top and p.touches_bottom and p.area == 160 * 200
    assert sg.split_touching_mask(np.full((200, 300), 255, np.uint8)) is None

    full = np.empty((768, 4096, 3), np.uint8)
    full[:] = RED
    sg.segment(full, None, s_on)  # 预热
    t0 = time.perf_counter()
    assert sg.segment(full, None, s_on) == []  # 3.1M px > 默认 max_area_px，拆不开则丢弃
    (p,) = sg.segment(full, None, _settings(split_touching=True, max_area_px=16_000_000))
    elapsed = time.perf_counter() - t0
    assert p.area == 768 * 4096 and p.touches_top and p.touches_bottom
    assert elapsed < 0.5, f"整帧前景走拆粘连路径耗时 {elapsed * 1000:.0f} ms"


def test_split_touching_large_particles_use_downsampled_peak_search():
    """峰值半径大时局部极大在 max-pool 下采样图上搜索（否则椭圆核膨胀 ∝ 半径²，半径 150 要 400 ms）：
    结果仍对称、不过拆、耗时有界。"""
    img = _canvas(600, 900)
    cv2.circle(img, (250, 300), 120, RED, -1)
    cv2.circle(img, (250 + 238, 300), 120, RED, -1)
    off = sg.segment(img, None, _settings())
    t0 = time.perf_counter()
    on = sg.segment(img, None, _settings(split_touching=True))
    elapsed = time.perf_counter() - t0
    assert len(off) == 1 and len(on) == 2
    areas = sorted(p.area for p in on)
    assert areas[0] / areas[1] > 0.95 and sum(areas) == off[0].area
    assert elapsed < 0.3, f"大颗粒拆分耗时 {elapsed * 1000:.0f} ms"
    ell = _canvas(600, 900)
    cv2.ellipse(ell, (450, 300), (250, 100), 20, 0, 360, RED, -1)
    assert len(sg.segment(ell, None, _settings(split_touching=True))) == 1


def test_split_touching_does_not_oversplit_irregular_single_particles():
    """ "椭圆 + 3 个凸起"的不规则单颗：鞍点深度判据下不得被拆开（旧实现 50 例中拆错 8 例）。"""
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(40):
        img = _canvas(300, 300)
        axes = (int(rng.integers(40, 91)), int(rng.integers(30, 61)))
        cv2.ellipse(img, (150, 150), axes, float(rng.uniform(0, 180)), 0, 360, RED, -1)
        for _ in range(3):
            c = (int(rng.integers(110, 191)), int(rng.integers(110, 191)))
            cv2.circle(img, c, int(rng.integers(20, 46)), RED, -1)
        off = sg.segment(img, None, _settings())
        if len(off) != 1:
            continue
        on = sg.segment(img, None, _settings(split_touching=True))
        assert len(on) == 1, f"不规则单颗被拆成 {len(on)} 颗"
        assert on[0].bbox == off[0].bbox and on[0].area == off[0].area
        checked += 1
    assert checked >= 30


def test_split_touching_chain_of_three_and_mixed_sizes():
    """三颗一排（等大 / 大中小 / 两大夹一小）：各颗的鞍点水位不同，按水位从高到低长种子后仍全部拆开、不丢像素。"""
    for radii in ((40, 40, 40), (50, 35, 25), (60, 25, 60)):
        img = _canvas(300, 600)
        x = 80
        for i, r in enumerate(radii):
            if i > 0:
                x += radii[i - 1] + r - 2
            cv2.circle(img, (x, 150), r, RED, -1)
        off = sg.segment(img, None, _settings())
        on = sg.segment(img, None, _settings(split_touching=True))
        assert len(off) == 1 and len(on) == 3, radii
        assert sum(p.area for p in on) == off[0].area
        for p, r in zip(sorted(on, key=lambda q: q.bbox[0]), radii, strict=True):
            assert abs(p.area - np.pi * r**2) / (np.pi * r**2) < 0.2, (radii, p.area)


def test_split_touching_mask_max_area_guard_and_input_check():
    mask = np.zeros((200, 400), np.uint8)
    for cx in (60, 138, 216):
        cv2.circle(mask, (cx, 100), 40, 255, -1)
    parts = sg.split_touching_mask(mask)
    assert parts is not None and len(parts) == 3
    union = np.zeros_like(mask, bool)
    for p in parts:
        assert not (union & p).any()
        union |= p
    assert np.array_equal(union, mask > 0)
    # 内切圆面积已超过单颗上限 → 实心大块，不拆
    assert sg.split_touching_mask(mask, max_area=int(np.pi * 39**2)) is None
    assert len(sg.split_touching_mask(mask, max_area=int(np.pi * 41**2))) == 3
    with pytest.raises(ValueError):
        sg.split_touching_mask(np.zeros((4, 4, 3), np.uint8))


# ---------------------------------------------------------------------------- 排序 / 辅助


def test_sorted_by_trailing_y_then_x():
    img = _canvas(300, 300)
    cv2.circle(img, (250, 60), 20, RED, -1)  # 尾沿 80
    cv2.circle(img, (60, 150), 20, RED, -1)  # 尾沿 170
    cv2.circle(img, (200, 150), 20, RED, -1)  # 尾沿 170，x 更大
    cv2.circle(img, (150, 40), 10, RED, -1)  # 尾沿 50
    ps = sg.segment(img, None, _settings(min_area_px=0))
    ty = [p.trailing_y for p in ps]
    assert ty == sorted(ty)
    assert [round(p.centroid_x) for p in ps] == [150, 250, 60, 200]


def test_draw_overlay_and_stats():
    img, _ = _grid_image(np.random.default_rng(2), 1, 3)
    ps = sg.segment(img, None, _settings())
    before = img.copy()
    out = sg.draw_overlay(img, ps, color=(255, 255, 255), thickness=2)
    assert np.array_equal(img, before), "不得修改输入"
    assert out.shape == img.shape and out.dtype == np.uint8
    assert (out == 255).all(axis=2).any(), "应画出白色框线"
    x, y, w, _h = ps[0].bbox
    assert (out[y, x : x + w] == 255).all(axis=1).any()
    ps[0].extra["cls"] = "A"
    out2 = sg.draw_overlay(img, ps)
    assert out2.shape == img.shape
    assert np.array_equal(sg.draw_overlay(img, []), img)
    with pytest.raises(ValueError):
        sg.draw_overlay(img, ps, thickness=0)

    st = sg.particle_stats(ps)
    areas = [p.area for p in ps]
    assert st["count"] == 3 and st["area_min"] == min(areas) and st["area_max"] == max(areas)
    assert abs(st["area_mean"] - sum(areas) / 3) < 0.1
    assert sg.particle_stats([]) == {"count": 0, "area_min": 0, "area_max": 0, "area_mean": 0.0}


def test_segment_speed_4096x768():
    """整条流程（不含 split_touching）目标 ≤ 40 ms（开发机 ≈ 7 ms）；宽松上限防抖动。"""
    img, _labels = synth_block(np.random.default_rng(1), 4096, 768, n_particles=12)
    settings = _settings()
    sg.segment(img, None, settings)  # 预热
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        ps = sg.segment(img, None, settings)
        best = min(best, time.perf_counter() - t0)
    assert len(ps) > 0
    assert best < 0.15, f"segment 耗时 {best * 1000:.1f} ms 过长"


# ---------------------------------------------------------------------------- 合成数据


def test_make_sample_set_layout(tmp_path: Path):
    rng = np.random.default_rng(0)
    out = syn.make_sample_set(tmp_path, ["A", "B"], 3, rng=rng, size_range=(40, 80), margin=8)
    assert set(out) == {"A", "B"} and all(len(v) == 3 for v in out.values())
    name_re = re.compile(r"^cam0_\d{8}_\d{6}_\d{6}\.png$")
    seen = set()
    for cls, paths in out.items():
        for png in paths:
            assert png.parent == tmp_path / "samples" / cls
            assert name_re.match(png.name), png.name
            assert png.name not in seen
            seen.add(png.name)
            bgra = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
            assert bgra is not None and bgra.ndim == 3 and bgra.shape[2] == 4
            alpha = bgra[:, :, 3]
            assert set(np.unique(alpha).tolist()) == {0, 255}
            meta = json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))
            assert meta["camera_id"] == 0 and meta["synthetic"] is True and meta["cls"] == cls
            assert meta["area_px"] == int((alpha == 255).sum())
            x, y, w, h = meta["bbox"]
            assert (x, y) == (8, 8) and bgra.shape[:2] == (h + 16, w + 16)
            assert alpha[y : y + h, x : x + w].any()
            assert alpha[:8].max() == 0 and alpha[:, :8].max() == 0
            assert "created_at" in meta
            # 颗粒像素颜色接近该类调色板颜色（BGR → RGB）
            rgb = bgra[:, :, :3][alpha == 255][:, ::-1].astype(float).mean(axis=0)
            assert np.abs(rgb - np.array(CLASS_PALETTE[cls])).max() < 40
    assert not list((tmp_path / "samples").rglob("*.tmp"))


def test_make_sample_set_unknown_class_and_bad_args(tmp_path: Path):
    rng = np.random.default_rng(1)
    out = syn.make_sample_set(tmp_path, ["X"], 2, rng=rng, size_range=(30, 40))
    assert len(out["X"]) == 2
    assert syn.make_sample_set(tmp_path / "e", ["A"], 0, rng=rng) == {"A": []}
    with pytest.raises(ValueError):
        syn.make_sample_set(tmp_path, ["A"], -1, rng=rng)
    with pytest.raises(ValueError):
        syn.make_sample_set(tmp_path, ["A"], 1, rng=rng, size_range=(50, 20))
    with pytest.raises(ValueError):
        syn.make_sample_set(tmp_path, ["A", "A"], 1, rng=rng)
    with pytest.raises(ValueError):
        syn.make_sample_set(tmp_path, [], 1, rng=rng)


def test_make_frames_layout_and_segmentable(tmp_path: Path):
    rng = np.random.default_rng(2)
    frames_dir = syn.make_frames(
        tmp_path, 2, width=512, height=256, rng=rng, n_particles=4, classes=["A", "B"]
    )
    assert frames_dir == tmp_path / "frames"
    labels = json.loads((frames_dir / "labels.json").read_text(encoding="utf-8"))
    assert set(labels) == {"0000.png", "0001.png"}
    for name, items in labels.items():
        bgr = cv2.imread(str(frames_dir / name), cv2.IMREAD_COLOR)
        assert bgr is not None and bgr.shape == (256, 512, 3)
        assert len(items) == 4
        for it in items:
            assert it["cls"] in {"A", "B"}
            x, y, w, h = it["bbox"]
            assert x >= 0 and y >= 0 and x + w <= 512 and y + h <= 256 and w > 0 and h > 0
    rgb = cv2.cvtColor(cv2.imread(str(frames_dir / "0000.png")), cv2.COLOR_BGR2RGB)
    ps = sg.segment(rgb, None, _settings())
    assert 1 <= len(ps) <= 4
    with pytest.raises(ValueError):
        syn.make_frames(tmp_path, 1, width=16, height=256, rng=rng)
    with pytest.raises(ValueError):
        syn.make_frames(tmp_path, -1, rng=rng)


def test_make_belt():
    rng = np.random.default_rng(3)
    img, labels = syn.make_belt(rng, 256, 1024, 10, classes=["A", "C"])
    assert img.shape == (1024, 256, 3) and img.dtype == np.uint8
    assert len(labels) == 10
    for cls, (x, y, w, h) in labels:
        assert cls in {"A", "C"}
        assert x >= 0 and y >= 0 and x + w <= 256 and y + h <= 1024
    with pytest.raises(ValueError):
        syn.make_belt(rng, 256, 32, 1)


def test_cli_main_and_script_wrapper(tmp_path: Path, capsys):
    rc = syn.main(
        [
            "--out",
            str(tmp_path / "synth"),
            "--classes",
            "A,B",
            "--per-class",
            "2",
            "--frames",
            "1",
            "--width",
            "128",
            "--frame-height",
            "64",
            "--particles",
            "2",
            "--seed",
            "1",
        ]
    )
    assert rc == 0
    assert capsys.readouterr().out.strip() == str((tmp_path / "synth").resolve())
    assert len(list((tmp_path / "synth" / "samples" / "A").glob("*.png"))) == 2
    assert len(list((tmp_path / "synth" / "samples" / "B").glob("*.json"))) == 2
    assert (tmp_path / "synth" / "frames" / "0000.png").exists()
    assert (tmp_path / "synth" / "frames" / "labels.json").exists()
    assert syn.main(["--out", str(tmp_path / "x"), "--classes", " , "]) == 2
    assert syn.main(["--out", str(tmp_path / "y"), "--per-class", "0", "--width", "8"]) == 1

    script = REPO / "scripts" / "make_synthetic.py"
    spec = importlib.util.spec_from_file_location("make_synthetic_script", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main is syn.main


def test_cli_main_accepts_logging_reserved_class_names(tmp_path: Path, capsys):
    """类别名曾被直接当作 LogRecord 字段名：name / msg / args 等保留字会让 logging 抛 KeyError。"""
    argv = ["--out", str(tmp_path / "s"), "--classes", "name,msg,args", "--per-class", "1"]
    assert syn.main([*argv, "--frames", "0"]) == 0
    capsys.readouterr()
    for cls in ("name", "msg", "args"):
        assert len(list((tmp_path / "s" / "samples" / cls).glob("*.png"))) == 1


# --------------------------------------------------------------------------------------
# 先粗后细（大图只在有矿石的区域做原分辨率分割）
# --------------------------------------------------------------------------------------


def _busy_image(h: int = 900, w: int = 2048, seed: int = 3) -> np.ndarray:
    """蓝底 + 若干大小不一的椭圆"矿石" + 轻微噪声（含贴边、相邻、细小噪点）。"""
    rng = np.random.default_rng(seed)
    img = _canvas(h, w)
    for _ in range(14):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        ax, ay = int(rng.integers(15, 120)), int(rng.integers(15, 120))
        color = tuple(int(c) for c in rng.integers(120, 255, 3))
        cv2.ellipse(img, (cx, cy), (ax, ay), float(rng.integers(0, 180)), 0, 360, color, -1)
    for _ in range(40):  # 小噪点：过不了腐蚀 / 最小面积
        x, y = int(rng.integers(0, w - 2)), int(rng.integers(0, h - 2))
        img[y : y + 2, x : x + 2] = (255, 255, 255)
    noise = rng.integers(-3, 4, img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _pkey(p: sg.Particle):
    return (p.bbox, p.area)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("mode", ["color", "column"])
def test_coarse_to_fine_matches_full_frame(mode: str, split: bool):
    img = _busy_image()
    if mode == "column":
        bg = ColumnBackground()
        bg.learn([_canvas(64, img.shape[1])])
        st = CaptureSettings(bg_mode="column", split_touching=split)
    else:
        bg, st = None, _settings(split_touching=split)
    exact = sorted(sg.segment(img, bg, st, coarse_scale=1), key=_pkey)
    fast = sorted(sg.segment(img, bg, st, coarse_scale=4), key=_pkey)
    assert len(exact) >= 5
    assert [_pkey(p) for p in fast] == [_pkey(p) for p in exact]
    for a, b in zip(fast, exact, strict=True):
        assert np.array_equal(a.crop_rgba, b.crop_rgba)
        assert a.touches_top == b.touches_top and a.touches_bottom == b.touches_bottom
        assert a.centroid_x == pytest.approx(b.centroid_x) and a.centroid_y == pytest.approx(
            b.centroid_y
        )
    labels = [p.extra["label"] for p in fast]
    assert len(set(labels)) == len(labels)  # 各候选区域的编号不能撞


def test_coarse_auto_only_for_large_images(monkeypatch):
    calls: list[int] = []
    real = sg._find_components_coarse

    def spy(image, bg, settings, scale, **kw):
        calls.append(scale)
        return real(image, bg, settings, scale, **kw)

    monkeypatch.setattr(sg, "_find_components_coarse", spy)
    small = _canvas(200, 400)
    cv2.circle(small, (200, 100), 30, RED, -1)
    assert len(sg.segment(small, None, _settings())) == 1 and calls == []
    big = _canvas(512, 1024)
    cv2.circle(big, (500, 250), 30, RED, -1)
    assert len(sg.segment(big, None, _settings())) == 1 and calls == [sg.COARSE_SCALE]


def test_coarse_skips_whole_frame_foreground():
    """背景色没取对：整幅都是"前景"，粗找阶段直接丢弃，不再到原图上细算。"""
    img = _canvas(600, 1024)
    st = _settings(bg_color=[200, 200, 200], max_area_px=50_000)
    assert sg.segment(img, None, st, coarse_scale=4) == []
    assert sg.segment(img, None, st, coarse_scale=1) == []


def test_coarse_column_background_width_mismatch():
    bg = ColumnBackground()
    bg.learn([_canvas(16, 512)])
    with pytest.raises(ValueError, match="不一致"):
        sg.segment(_canvas(600, 1024), bg, CaptureSettings(bg_mode="column"))


def test_distance_at_matches_full_distance():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (40, 300, 3), dtype=np.uint8)
    bg = ColumnBackground()
    bg.learn([rng.integers(0, 255, (30, 300, 3), dtype=np.uint8)])
    full = bg.distance(img)
    assert np.allclose(bg.distance_at(np.ascontiguousarray(img[:, 50:120]), 50), full[:, 50:120])
    assert np.allclose(bg.distance_at(np.ascontiguousarray(img[::4, ::4]), 0, 4), full[::4, ::4])
    with pytest.raises(ValueError, match="超出背景宽度"):
        bg.distance_at(np.ascontiguousarray(img[:, :100]), 250)
    cb = ColorBackground(BLUE)
    assert np.allclose(
        cb.distance_at(np.ascontiguousarray(img[:, 7:90]), 7), cb.distance(img)[:, 7:90]
    )


# --------------------------------------------------------------------------------------
# 按轮廓凹口切开重叠的矿石
# --------------------------------------------------------------------------------------


def _overlap_pair(h: int = 420, w: int = 420) -> np.ndarray:
    """一大一小两个椭圆叠在一起：连接处很宽（没有细腰），外轮廓上有一对相对的凹口。"""
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (160, 160), (95, 130), 0, 0, 360, 255, -1)
    cv2.ellipse(m, (240, 290), (110, 55), -35, 0, 360, 255, -1)
    return m


def _assert_partition(parts: list[np.ndarray], m: np.ndarray) -> None:
    union = np.zeros(m.shape, bool)
    for p in parts:
        assert p.shape == m.shape and p.dtype == bool
        assert not (union & p).any()
        union |= p
    assert np.array_equal(union, m > 0)


def test_split_concave_separates_overlapping_pair():
    m = _overlap_pair()
    assert sg.split_touching_mask(m) is None  # 没有细腰，原来的拆粘连切不开
    parts = sg.split_concave_mask(m, min_piece=400)
    assert parts is not None and len(parts) == 2
    _assert_partition(parts, m)
    areas = sorted(int(p.sum()) for p in parts)
    assert areas[0] > 12000 and areas[1] > 30000
    for p in parts:  # 每块自己是连通的
        assert cv2.connectedComponents(p.astype(np.uint8), connectivity=8)[0] == 2


def test_split_concave_chain_of_three():
    m = np.zeros((300, 700), np.uint8)
    for cx in (130, 350, 570):
        cv2.circle(m, (cx, 150), 125, 255, -1)
    parts = sg.split_concave_mask(m, min_piece=400)
    assert parts is not None and len(parts) == 3
    _assert_partition(parts, m)


@pytest.mark.parametrize("shape", ["ellipse", "box", "crescent", "bean", "bumpy", "ring", "tiny"])
def test_split_concave_leaves_single_stones_alone(shape: str):
    m = np.zeros((300, 400), np.uint8)
    if shape == "ellipse":
        cv2.ellipse(m, (200, 150), (150, 80), 20, 0, 360, 255, -1)
    elif shape == "box":
        cv2.rectangle(m, (0, 0), (399, 299), 255, -1)  # 贴满 bbox
    elif shape == "crescent":  # 只有一个大凹口
        cv2.circle(m, (200, 150), 120, 255, -1)
        cv2.circle(m, (290, 150), 100, 0, -1)
    elif shape == "bean":
        cv2.ellipse(m, (200, 150), (160, 90), 0, 0, 360, 255, -1)
        cv2.circle(m, (200, 20), 70, 0, -1)
    elif shape == "bumpy":  # 椭圆 + 同一侧的几个凸起：凹口都朝同一边，不面对面
        cv2.ellipse(m, (200, 170), (150, 70), 0, 0, 360, 255, -1)
        for cx in (110, 200, 290):
            cv2.circle(m, (cx, 105), 30, 255, -1)
    elif shape == "ring":
        cv2.circle(m, (200, 150), 120, 255, -1)
        cv2.circle(m, (200, 150), 60, 0, -1)
    else:
        cv2.circle(m, (20, 20), 6, 255, -1)
    assert sg.split_concave_mask(m, min_piece=400) is None


def test_split_concave_rejects_bad_input():
    with pytest.raises(ValueError, match="二维"):
        sg.split_concave_mask(np.zeros((4, 4, 3), np.uint8))
    assert sg.split_concave_mask(np.zeros((20, 20), np.uint8)) is None


def _overlap_image(h: int, w: int, x: int, y: int, two_tone: bool) -> np.ndarray:
    """蓝底上放一对叠在一起的椭圆；``two_tone`` 时两块颜色不同（交界线看得见）。"""
    img = _canvas(h, w)
    big = np.zeros((420, 420), np.uint8)
    cv2.ellipse(big, (160, 160), (95, 130), 0, 0, 360, 255, -1)
    small = np.zeros((420, 420), np.uint8)
    cv2.ellipse(small, (240, 290), (110, 55), -35, 0, 360, 255, -1)
    view = img[y : y + 420, x : x + 420]
    view[small > 0] = (150, 150, 150) if two_tone else RED
    view[big > 0] = RED  # 大的压在小的上面
    return img


def test_segment_split_concave_switch():
    img = _overlap_image(480, 480, 30, 30, two_tone=True)
    off = sg.segment(img, None, _settings())
    assert len(off) == 1 and "split_from" not in off[0].extra
    on = sg.segment(img, None, _settings(split_concave=True))
    assert len(on) == 2
    assert {p.extra["split_from"] for p in on} == {off[0].extra["label"]}
    assert sum(p.area for p in on) == off[0].area
    # 切线沿看得见的交界线走：大椭圆完整留在一块里（直线会切掉它鼓出来的部分）
    big_area = int(np.count_nonzero(np.all(img == np.array(RED, np.uint8), axis=2)))
    assert max(p.area for p in on) == pytest.approx(big_area, rel=0.03)
    # 两个开关一起开：拆粘连切不开时退到按凹口切
    both = sg.segment(img, None, _settings(split_touching=True, split_concave=True))
    assert sorted(p.area for p in both) == sorted(p.area for p in on)
    # 大图的先粗后细路径结果相同
    big = _overlap_image(600, 1100, 300, 60, two_tone=True)
    a = sg.segment(big, None, _settings(split_concave=True), coarse_scale=1)
    b = sg.segment(big, None, _settings(split_concave=True), coarse_scale=4)
    assert len(a) == 2 and sorted(map(_pkey, a)) == sorted(map(_pkey, b))


def test_split_concave_needs_visible_boundary():
    """同一个形状但颜色均匀（没有交界线）：当成一块花生形的石头，不切。"""
    img = _overlap_image(480, 480, 30, 30, two_tone=False)
    assert len(sg.segment(img, None, _settings(split_concave=True))) == 1
    m = _overlap_pair()
    flat = np.full((*m.shape, 3), 120, np.uint8)
    assert sg.split_concave_mask(m, image=flat, min_piece=400) is None
    assert sg.split_concave_mask(m, min_piece=400) is not None  # 不给图像：只看形状，走直线
    with pytest.raises(ValueError, match="不一致"):
        sg.split_concave_mask(m, image=flat[:10], min_piece=400)


# ---------------------------------------------------------------------------- 相邻块复用粗找结果


def _stream_images(n_chunks: int, chunk: int, overlap: int, w: int = 1024):
    """模拟流水线：一条长图按 ``chunk`` 行切块，处理图 = 上一幅处理图尾部 ``overlap`` 行 + 新块。

    产出 ``(处理图, y_offset, overlap_used)``。
    """
    rng = np.random.default_rng(7)
    belt = _canvas(n_chunks * chunk, w)
    for _ in range(12):
        cx = int(rng.integers(60, w - 60))
        cy = int(rng.integers(40, n_chunks * chunk - 40))
        cv2.ellipse(
            belt,
            (cx, cy),
            (int(rng.integers(15, 45)), int(rng.integers(15, 120))),
            0,
            0,
            360,
            RED,
            -1,
        )
    tail = None
    for k in range(n_chunks):
        new = belt[k * chunk : (k + 1) * chunk]
        proc = new if tail is None else np.concatenate((tail, new), axis=0)
        used = 0 if tail is None else tail.shape[0]
        yield proc, k * chunk - used, used
        tail = proc[max(0, proc.shape[0] - overlap) :].copy()


def _key(parts):
    return [(p.bbox, p.area, p.trailing_y, p.crop_rgba.tobytes()) for p in parts]


@pytest.mark.parametrize("chunk,overlap", [(128, 768), (256, 512), (512, 768), (128, 0)])
def test_coarse_cache_matches_uncached(chunk, overlap):
    """带缓存逐块分割的结果与不带缓存逐字节一致，且稳定后每块都命中缓存。"""
    st = _settings()
    cache = sg.CoarseCache()
    n = 0
    for proc, y_off, _used in _stream_images(24, chunk, overlap):
        want = sg.segment(proc, None, st, coarse_scale=4)
        got = sg.segment(proc, None, st, coarse_scale=4, coarse_cache=cache, origin_line=y_off)
        assert _key(got) == _key(want)
        n += 1
    if overlap:
        assert cache.misses == 1 and cache.hits == n - 1
    else:
        assert cache.hits == 0 and cache.misses == n


def test_coarse_cache_invalidated_by_gap_threshold_and_misaligned_rows():
    st = _settings()
    cache = sg.CoarseCache()
    imgs = list(_stream_images(6, 128, 256))
    for proc, y_off, _ in imgs[:3]:
        sg.segment(proc, None, st, coarse_scale=4, coarse_cache=cache, origin_line=y_off)
    hits = cache.hits
    # 行号不连续（丢块）：不复用
    proc, y_off, _ = imgs[3]
    sg.segment(proc, None, st, coarse_scale=4, coarse_cache=cache, origin_line=y_off + 5000)
    assert cache.hits == hits
    # 阈值变了：不复用
    proc, y_off, _ = imgs[4]
    sg.segment(proc, None, st, coarse_scale=4, coarse_cache=cache, origin_line=y_off + 5000 + 128)
    hits = cache.hits
    st2 = _settings(bg_threshold=st.bg_threshold + 5)
    proc, y_off, _ = imgs[5]
    got = sg.segment(
        proc, None, st2, coarse_scale=4, coarse_cache=cache, origin_line=y_off + 5000 + 256
    )
    assert cache.hits == hits
    assert _key(got) == _key(sg.segment(proc, None, st2, coarse_scale=4))
    # 图高不是抽样间隔的整数倍：不缓存，结果仍然正确
    odd = np.ascontiguousarray(proc[:-2])
    got = sg.segment(odd, None, st, coarse_scale=4, coarse_cache=cache, origin_line=0)
    assert cache.raw is None
    assert _key(got) == _key(sg.segment(odd, None, st, coarse_scale=4))


@pytest.mark.parametrize("scale", [1, 4])
def test_skip_above_drops_only_particles_entirely_above(scale):
    img = _canvas(1024, 1024)
    cv2.circle(img, (200, 100), 40, RED, -1)  # 尾沿 140
    cv2.circle(img, (600, 500), 40, RED, -1)  # 尾沿 540
    cv2.circle(img, (850, 900), 40, RED, -1)  # 尾沿 940
    st = _settings()
    full = sg.segment(img, None, st, coarse_scale=scale)
    assert len(full) == 3
    for skip in (0, 100, 141, 300, 541, 800, 1024):
        got = sg.segment(img, None, st, coarse_scale=scale, skip_above=skip)
        must = [p for p in full if p.bbox[1] + p.bbox[3] > skip]
        # 该留的一个不少；多返回的只能是本来就在 skip 行之上的
        assert {p.bbox for p in must} <= {p.bbox for p in got} <= {p.bbox for p in full}
    assert sg.segment(img, None, st, coarse_scale=scale, skip_above=1024) == []
    assert len(sg.segment(img, None, st, coarse_scale=scale, skip_above=300)) == 2


def test_stitcher_results_unchanged_by_skip_and_cache():
    """接上拼接器：传 skip_above / 缓存 与不传，select 挑出的矿石完全一样。"""
    from oresorter.camera.base import Frame
    from oresorter.vision.stitch import ChunkStitcher

    st = _settings()
    rng = np.random.default_rng(3)
    chunk, n = 128, 40
    belt = _canvas(chunk * n, 1024)
    for _ in range(25):
        cx, cy = int(rng.integers(60, 960)), int(rng.integers(40, chunk * n - 40))
        cv2.ellipse(
            belt,
            (cx, cy),
            (int(rng.integers(15, 40)), int(rng.integers(15, 200))),
            0,
            0,
            360,
            RED,
            -1,
        )
    a, b = ChunkStitcher(768), ChunkStitcher(768)
    cache = sg.CoarseCache()
    total = 0
    for k in range(n):
        f = Frame(
            seq=k,
            line_start=k * chunk,
            image=belt[k * chunk : (k + 1) * chunk],
            ts=0.0,
            camera_id=1,
        )
        want = a.process(f, lambda im: sg.segment(im, None, st, coarse_scale=4))

        def seg(im):
            used = b.overlap_used
            return sg.segment(
                im,
                None,
                st,
                coarse_scale=4,
                skip_above=used - 1 if used > 0 else None,
                coarse_cache=cache,
                origin_line=b.y_offset,
            )

        got = b.process(f, seg)
        assert [(p.bbox, p.trailing_line, p.truncated) for p in got] == [
            (p.bbox, p.trailing_line, p.truncated) for p in want
        ]
        total += len(got)
    assert total >= 15 and cache.hits == n - 1
    sa, sb = a.stats(), b.stats()
    assert sb["selected"] == sa["selected"] and sb["deferred"] == sa["deferred"]
    assert sb["truncated"] == sa["truncated"] and sb["skipped_seen"] < sa["skipped_seen"]


# --------------------------------------------------------------------------------------
# lazy_bottom：还没过完的矿石只定位、不细算
# --------------------------------------------------------------------------------------


def _lazy_belt(seed: int, lines: int, width: int = 1024, stones: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    belt = np.empty((lines, width, 3), np.uint8)
    belt[:] = (0, 0, 255)
    for _ in range(stones):
        cx, cy = int(rng.integers(40, width - 40)), int(rng.integers(40, lines - 40))
        col = (int(rng.integers(120, 255)), int(rng.integers(20, 80)), int(rng.integers(10, 60)))
        if rng.random() < 0.5:
            axes = (int(rng.integers(8, 50)), int(rng.integers(8, 220)))
            cv2.ellipse(belt, (cx, cy), axes, float(rng.integers(0, 180)), 0, 360, col, -1)
        else:
            cv2.rectangle(
                belt,
                (cx, cy),
                (cx + int(rng.integers(6, 80)), cy + int(rng.integers(6, 300))),
                col,
                -1,
            )
    return belt


@pytest.mark.parametrize(("chunk", "overlap"), [(128, 768), (256, 768), (256, 256)])
def test_lazy_bottom_selects_same_particles_as_full(chunk, overlap):
    """逐块对比：开 lazy_bottom 后拼接器选出的矿石（外框、尾沿、面积、切图）与整幅细算完全一样。"""
    from oresorter.camera.base import Frame
    from oresorter.vision.stitch import ChunkStitcher

    st = CaptureSettings(bg_mode="color", bg_color=[0, 0, 255])
    total = stubs = 0
    for seed in range(6):
        belt = _lazy_belt(seed, chunk * 40)
        a, b = ChunkStitcher(overlap), ChunkStitcher(overlap)
        cache = sg.CoarseCache()
        for k in range(40):
            f = Frame(
                seq=k,
                line_start=k * chunk,
                image=belt[k * chunk : (k + 1) * chunk],
                ts=0.0,
                camera_id=1,
            )
            want = a.process(f, lambda im: sg.segment(im, None, st, coarse_scale=4))

            def seg(im, b=b, cache=cache):
                u = b.overlap_used
                return sg.segment(
                    im,
                    None,
                    st,
                    coarse_scale=4,
                    skip_above=u - 1 if u > 0 else None,
                    coarse_cache=cache,
                    origin_line=b.y_offset,
                    lazy_bottom=True,
                )

            got = b.process(f, seg)
            stubs += sum(1 for p in b.pending if p.extra.get("stub"))
            assert [(p.bbox, p.trailing_line, p.area) for p in got] == [
                (p.bbox, p.trailing_line, p.area) for p in want
            ]
            for g, w_ in zip(got, want, strict=True):
                assert not g.extra.get("stub")
                assert np.array_equal(g.crop_rgba, w_.crop_rgba)
                # 截断标记只允许偏保守：原来判截断的，这里一定也判截断
                assert g.truncated or not w_.truncated
            total += len(want)
    assert total > 100 and stubs > 100


def test_lazy_bottom_stub_shape_and_refine():
    st = CaptureSettings(bg_mode="color", bg_color=[0, 0, 255])
    img = np.empty((1024, 1024, 3), np.uint8)
    img[:] = (0, 0, 255)
    cv2.rectangle(img, (300, 700), (420, 1023), (220, 40, 30), -1)  # 触底，还没过完
    cv2.rectangle(img, (600, 200), (700, 400), (220, 40, 30), -1)  # 完整
    full = sg.segment(img, None, st, coarse_scale=4)
    lazy = sg.segment(img, None, st, coarse_scale=4, lazy_bottom=True)
    assert len(full) == len(lazy) == 2
    fb = next(p for p in full if p.touches_bottom)
    stub = next(p for p in lazy if p.extra.get("stub"))
    whole = next(p for p in lazy if not p.extra.get("stub"))
    assert stub.touches_bottom and stub.crop_rgba.size == 0
    x, y, w, h = stub.bbox
    fx, fy, fw, _ = fb.bbox
    assert y == fy and y + h == 1024  # 顶沿准确，下沿是图像底边
    assert x <= fx and x + w >= fx + fw and (fx - x) <= 16 and (x + w - fx - fw) <= 16
    assert whole.bbox == next(p for p in full if not p.touches_bottom).bbox
    parts = sg.segment_bottom_region(img, None, st, x, x + w - 1, y)
    assert len(parts) == 1
    assert parts[0].bbox == fb.bbox and parts[0].area == fb.area
    assert np.array_equal(parts[0].crop_rgba, fb.crop_rgba)


def test_lazy_bottom_computes_when_a_neighbour_has_just_finished():
    """两颗挨得很近（粗找连成一块）：一颗已经过完、一颗还没过完 → 不能偷懒，过完的那颗必须给出来。"""
    st = CaptureSettings(bg_mode="color", bg_color=[0, 0, 255])
    img = np.empty((1024, 1024, 3), np.uint8)
    img[:] = (0, 0, 255)
    cv2.rectangle(img, (300, 600), (400, 1023), (220, 40, 30), -1)  # 没过完
    cv2.rectangle(img, (406, 500), (500, 900), (220, 40, 30), -1)  # 已过完，离左边那颗 5 像素
    full = sg.segment(img, None, st, coarse_scale=4)
    assert len(full) == 2  # 细算能分开
    lazy = sg.segment(img, None, st, coarse_scale=4, lazy_bottom=True)
    assert sorted(p.bbox for p in lazy) == sorted(p.bbox for p in full)
    assert not any(p.extra.get("stub") for p in lazy)
    # 过完的那颗尾沿在 skip_above 之上时（上一块已经处理过），才可以只定位
    lazy2 = sg.segment(img, None, st, coarse_scale=4, lazy_bottom=True, skip_above=950)
    assert [bool(p.extra.get("stub")) for p in lazy2] == [True]


def test_lazy_bottom_off_when_splitting_enabled():
    st = CaptureSettings(bg_mode="color", bg_color=[0, 0, 255], split_touching=True)
    img = np.empty((1024, 1024, 3), np.uint8)
    img[:] = (0, 0, 255)
    cv2.rectangle(img, (300, 700), (420, 1023), (220, 40, 30), -1)
    parts = sg.segment(img, None, st, coarse_scale=4, lazy_bottom=True)
    # 外框、面积照常细算，只是没过完的先不切图；要用时补上，与直接切的一样
    assert len(parts) == 1 and not parts[0].extra.get("stub") and parts[0].crop_rgba.size == 0
    full = sg.segment(img, None, st, coarse_scale=4)
    assert (parts[0].bbox, parts[0].area) == (full[0].bbox, full[0].area)
    sg.ensure_crop(parts[0])
    assert np.array_equal(parts[0].crop_rgba, full[0].crop_rgba)
    sg.ensure_crop(parts[0])  # 再调一次不变
    assert np.array_equal(parts[0].crop_rgba, full[0].crop_rgba)


@pytest.mark.parametrize("thr", [0.0, 0.5, 1.0, 27.3, 40.0, 100.0, 255.0])
def test_exceeds_matches_distance(thr):
    """整数平方比较与"浮点距离 > 阈值"逐像素一致（含恰好等于阈值、阈值上限）。"""
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, (300, 257, 3), np.uint8)
    img[:, :100] = np.clip(np.int16([1, 11, 255]) + rng.integers(-9, 10, (300, 100, 3)), 0, 255)
    col = ColumnBackground()
    col.learn([np.broadcast_to(rng.integers(0, 256, (1, 600, 3), np.uint8), (8, 600, 3))])
    for bg, x0, step in ((ColorBackground((1, 11, 255)), 0, 1), (col, 30, 1), (col, 0, 2)):
        want = cv2.compare(bg.distance_at(img, x0, step), thr, cv2.CMP_GT)
        assert np.array_equal(bg.exceeds_at(img, thr, x0, step), want)


def test_only_component_matches_labelling():
    """只有一颗够大的时，不做标记得到的掩码、外框、面积、质心与连通域标记一致；不止一颗时返回 None。"""
    rng = np.random.default_rng(8)
    singles = several = 0
    for k in range(60):
        m = np.zeros((200, 220), np.uint8)
        cv2.circle(m, (100, 100), 60, 255, -1 if k % 3 else 12)  # 实心或圆环
        if k % 4 == 0:
            cv2.circle(m, (190, 30), 20, 255, -1)  # 第二颗够大的
        for _ in range(int(rng.integers(0, 25))):
            x, y, r = int(rng.integers(220)), int(rng.integers(200)), int(rng.integers(0, 6))
            cv2.circle(m, (x, y), r, 255, 1)
        n, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
        big = [i for i in range(1, n) if st[i][2] * st[i][3] >= 400]
        got = sg._only_component(m, 400)
        if len(big) != 1:
            assert got is None
            several += 1
            continue
        singles += 1
        assert got is not None and got[0] == 2
        assert np.array_equal(got[1] == 1, lab == big[0])
        assert np.array_equal(got[2][1], st[big[0]])
        assert np.allclose(got[3][1], ce[big[0]])
    assert singles > 20 and several > 5
    assert sg._only_component(np.zeros((9, 9), np.uint8), 4)[0] == 1


def test_fine_foreground_reused_between_chunks(monkeypatch):
    """没过完的矿石下一块只算新露出的行：比不用缓存少算很多像素，结果逐颗相同。"""
    from oresorter.camera.base import Frame
    from oresorter.vision.stitch import ChunkStitcher

    img = _canvas(256 * 8, 2048)
    # 上窄下宽：下一块里候选区域会往两边变宽
    cv2.fillPoly(img, [np.array([[600, 300], [700, 300], [900, 1000], [400, 1000]])], RED)
    cv2.circle(img, (1500, 900), 170, GREEN, -1)
    cfg = _settings(split_touching=True, split_concave=True)
    pixels = [0]
    orig = ColorBackground.exceeds_at

    def counted(self, image, *a, **k):
        pixels[0] += image.shape[0] * image.shape[1]
        return orig(self, image, *a, **k)

    monkeypatch.setattr(ColorBackground, "exceeds_at", counted)

    def run(reuse: bool):
        st, cache, out = ChunkStitcher(768), sg.CoarseCache(), []
        pixels[0] = 0
        for i in range(8):

            def seg(x: np.ndarray, st=st, cache=cache):
                if not reuse:
                    cache.fine = []
                return sg.segment(
                    x,
                    None,
                    cfg,
                    coarse_scale=4,
                    skip_above=st.overlap_used - 1 if st.overlap_used else None,
                    coarse_cache=cache,
                    origin_line=st.y_offset,
                    lazy_bottom=True,
                )

            for p in st.process(Frame(i, i * 256, img[i * 256 : (i + 1) * 256], 0.0, 1), seg):
                out.append((p.bbox, p.trailing_line, p.area, p.crop_rgba.tobytes()))
        return out, pixels[0]

    a, na = run(True)
    b, nb = run(False)
    assert len(a) == 2 and a == b
    assert na < 0.75 * nb


def test_dense_piles_chunked_matches_whole_image():
    """成堆的矿石开拆粘连：逐块处理与整幅处理相比不漏整颗，也没有重复输出。"""
    from oresorter.camera.base import Frame
    from oresorter.vision.stitch import ChunkStitcher

    rng = np.random.default_rng(1)
    img = np.empty((256 * 24, 4096, 3), np.uint8)
    img[:] = (1, 5, 143)
    for _ in range(18):
        cx, cy = int(rng.integers(300, 3800)), int(rng.integers(300, 256 * 24 - 1200))
        for _ in range(int(rng.integers(2, 5))):
            draw_particle(img, rng, cx, cy, int(rng.integers(260, 480)), (150, 140, 120))
            ang, d = rng.uniform(0, 6.28), rng.uniform(240, 360)
            cx = int(np.clip(cx + d * np.cos(ang), 300, 3800))
            cy = int(np.clip(cy + d * np.sin(ang), 300, 256 * 24 - 800))
    cfg = CaptureSettings(
        bg_mode="color", bg_color=[1, 5, 143], split_touching=True, split_concave=True
    )

    def overlap(a, b) -> float:
        w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
        h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
        inter = max(0, w) * max(0, h)
        return inter / (a[2] * a[3] + b[2] * b[3] - inter)

    whole = [p.bbox for p in sg.segment(img, None, cfg)]
    st, cache, out = ChunkStitcher(768), sg.CoarseCache(), []
    for i in range(24):
        frame = Frame(i, i * 256, img[i * 256 : (i + 1) * 256], 0.0, 1)

        def seg(x: np.ndarray):
            used = st.overlap_used
            return sg.segment(
                x,
                None,
                cfg,
                skip_above=used - 1 if used else None,
                coarse_cache=cache,
                origin_line=st.y_offset,
                lazy_bottom=True,
                done=st.done_regions,
            )

        for p in st.process(frame, seg):
            x, _, w, h = p.bbox
            out.append((x, p.trailing_line - h + 1, w, h))
    assert len(whole) > 20 and st.stats()["recovered"] > 0
    assert all(max(overlap(a, b) for b in out) > 0.12 for a in whole), "有矿石整颗没处理"
    assert not any(overlap(a, b) > 0.8 for i, a in enumerate(out) for b in out[:i]), "重复输出"


def test_done_stone_is_erased_before_splitting():
    """连成一片的两颗，上面那颗已处理过：只给出剩下那颗，不再拆一遍、也不再重复给出。"""
    img = _canvas(1024, 1024)
    cv2.circle(img, (400, 400), 150, RED, -1)
    cv2.circle(img, (400, 680), 150, RED, -1)
    cfg = _settings(split_touching=True)
    both = sg.segment(img, None, cfg, coarse_scale=4)
    assert len(both) == 2 and all("split_from" in p.extra for p in both)
    first = both[0]
    x, y, w, h = first.bbox
    m = cfg.margin_px
    done = [(x, y, first.crop_rgba[m : m + h, m : m + w, 3])]
    rest = sg.segment(img, None, cfg, coarse_scale=4, done=done)
    assert [(p.bbox, p.area) for p in rest] == [(both[1].bbox, both[1].area)]
    # 没开拆粘连时不扣，结果与不给 done 一样
    plain = _settings()
    a = sg.segment(img, None, plain, coarse_scale=4)
    b = sg.segment(img, None, plain, coarse_scale=4, done=done)
    assert [(p.bbox, p.area) for p in a] == [(p.bbox, p.area) for p in b]


def test_erase_done_clips_to_roi():
    mask = np.full((10, 10), 255, np.uint8)
    region = np.full((6, 6), 255, np.uint8)
    sg._erase_done(mask, 100, 50, [(97, 47, region), (108, 58, region), (0, -200, region)])
    want = np.full((10, 10), 255, np.uint8)
    want[:3, :3] = 0
    want[8:, 8:] = 0
    assert np.array_equal(mask, want)


def test_convex_stone_skips_splitting(monkeypatch):
    """轮廓没有凹口的单颗不走拆分；两颗相切的照拆。"""
    calls = []
    real = sg.split_touching_mask
    monkeypatch.setattr(
        sg, "split_touching_mask", lambda m, **k: calls.append(m.shape) or real(m, **k)
    )
    img = _canvas(600, 1000)
    cv2.ellipse(img, (200, 300), (150, 100), 20, 0, 360, RED, -1)
    cfg = _settings(split_touching=True, split_concave=True)
    assert len(sg.segment(img, None, cfg)) == 1 and calls == []
    cv2.circle(img, (600, 300), 100, RED, -1)
    cv2.circle(img, (790, 300), 100, RED, -1)
    assert len(sg.segment(img, None, cfg)) == 3 and len(calls) == 1


def _overlapping_row(n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """一排互相压着的圆石头：掩码连成一片，灰度图上看得见弯的交界线。"""
    h, w = 220, 130 * n + 80
    mask, gray = np.zeros((h, w), np.uint8), np.full((h, w), 20, np.uint8)
    for k in range(n):
        c = (100 + 130 * k, 110 + (-1) ** k * 8)
        cv2.circle(mask, c, 74, 255, -1)
        cv2.circle(gray, c, 74, 90 + 60 * (k % 2), -1)
    return mask, gray


def test_split_concave_many_pieces_partition_and_position_independent():
    """一长串要切好几刀：各块不重叠、并集等于原样；画布四周多出空白不影响切法。"""
    mask, gray = _overlapping_row()
    parts = sg.split_concave_mask(mask, image=gray, min_piece=400)
    assert parts is not None and len(parts) == 5
    assert np.array_equal(np.sum(parts, axis=0), (mask > 0).astype(int))
    pad = ((37, 11), (53, 29))
    big = sg.split_concave_mask(
        np.pad(mask, pad), image=np.pad(gray, pad, constant_values=20), min_piece=400
    )
    assert big is not None and len(big) == len(parts)
    want = {np.pad(p, pad).tobytes() for p in parts}
    assert {p.tobytes() for p in big} == want


def test_edge_path_follows_visible_curved_boundary():
    """切线沿看得见的弯交界线走，而不是两个凹口间的直线。"""
    mask, gray = np.zeros((240, 300), np.uint8), np.full((240, 300), 20, np.uint8)
    for x, v in ((180, 90), (110, 170)):  # 后画的在上面，交界线是它的轮廓
        cv2.circle(mask, (x, 120), 70, 255, -1)
        cv2.circle(gray, (x, 120), 70, v, -1)
    dy = np.sqrt(70.0**2 - 35.0**2)
    path = sg._edge_path(gray, mask, np.array([145.0, 120 - dy]), np.array([145.0, 120 + dy]))
    assert path is not None
    dist = np.hypot(path[:, 0] - 110, path[:, 1] - 120)
    assert np.abs(dist - 70).mean() < 3.0 and path[:, 0].max() > 172


# --------------------------------------------------------------------------------------
# 大块缩小了再按凹口切
# --------------------------------------------------------------------------------------


def test_concave_shrink_factor_grows_with_area():
    half = sg.SPLIT_HALF_MIN_AREA
    assert [sg._shrink_for(a) for a in (0, half - 1, half, 2 * half, 4 * half, 100 * half)] == [
        1,
        1,
        2,
        2,
        4,
        sg.CONCAVE_MAX_SHRINK,
    ]


@pytest.mark.parametrize("scale", [1.0, 1.6, 2.4])
def test_split_concave_shrunk_cut_matches_full_size(monkeypatch, scale: float):
    """大块在缩小的图上切：块数一样、每块自身连通、并集不变，和原尺寸上切的只在交界处差几个像素。"""
    h = w = int(420 * scale)
    m = np.zeros((h, w), np.uint8)
    for (cx, cy), (ax, ay), ang in (((160, 160), (95, 130), 0), ((240, 290), (110, 55), -35)):
        cv2.ellipse(
            m,
            (int(cx * scale), int(cy * scale)),
            (int(ax * scale), int(ay * scale)),
            ang,
            0,
            360,
            255,
            -1,
        )
    area = int(cv2.countNonZero(m))
    assert sg._shrink_for(area) >= 2
    got = sg.split_concave_mask(m, min_piece=400)
    monkeypatch.setattr(sg, "CONCAVE_MAX_SHRINK", 1)
    want = sg.split_concave_mask(m, min_piece=400)
    assert got is not None and want is not None and len(got) == len(want) == 2
    _assert_partition(got, m)
    for p in got:
        assert cv2.connectedComponents(p.astype(np.uint8), connectivity=8)[0] == 2
    got.sort(key=lambda p: int(p.sum()))
    want.sort(key=lambda p: int(p.sum()))
    for a, b in zip(got, want, strict=True):
        assert (a & b).sum() / (a | b).sum() > 0.97
