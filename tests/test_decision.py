"""吹气决策：阈值 / 类别 / 粒度 / 截断 / 无分类器各分支，以及 EjectItem 映射（offset_x、expand、越界跳过）。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from oresorter.camera.base import Frame
from oresorter.config import BlowParams, ValveParams
from oresorter.runtime import decision as D
from oresorter.runtime.decision import (
    Decision,
    LineClock,
    blow_window,
    decide,
    decide_batch,
    eject_items,
    eject_items_counted,
    size_norm,
)
from oresorter.vision.nozzle import NozzleMap
from oresorter.vision.segment import Particle

CLASSES = ["A", "B", "C"]
MAX_AREA = 10_000


def make_particle(
    *,
    x: int = 100,
    w: int = 20,
    h: int = 20,
    area: int = 400,
    truncated: bool = False,
    trailing_line: int = 1234,
) -> Particle:
    crop = np.zeros((10, 10, 4), np.uint8)
    return Particle(
        bbox=(x, 50, w, h),
        centroid_x=x + w / 2,
        centroid_y=60.0,
        area=area,
        trailing_y=69,
        crop_rgba=crop,
        truncated=truncated,
        trailing_line=trailing_line,
    )


def probs_for(cls: str, conf: float) -> np.ndarray:
    p = np.full(len(CLASSES), (1.0 - conf) / (len(CLASSES) - 1), np.float32)
    p[CLASSES.index(cls)] = conf
    return p


def blow_params(**over) -> BlowParams:
    base = {"classes": ["C"], "min_confidence": 128, "size_min": 0, "size_max": 255}
    base.update(over)
    return BlowParams(**base)


# --------------------------------------------------------------------------------------
# decide
# --------------------------------------------------------------------------------------


def test_blow_when_all_conditions_hold():
    d = decide(make_particle(), probs_for("C", 0.9), CLASSES, blow_params(), max_area_px=MAX_AREA)
    assert d == Decision(True, "C", pytest.approx(0.9), D.REASON_BLOW, pytest.approx(0.9))
    assert d.to_dict() == {"blow": True, "cls": "C", "conf": 0.9, "reason": "blow", "score": 0.9}


def test_class_not_selected():
    d = decide(make_particle(), probs_for("A", 0.95), CLASSES, blow_params(), max_area_px=MAX_AREA)
    assert d.blow is False and d.cls == "A" and d.reason == D.REASON_CLASS_NOT_SELECTED
    assert d.conf == pytest.approx(0.95)


def test_low_confidence_threshold_is_min_confidence_over_255():
    blow = blow_params(min_confidence=128)  # 阈值 0.50196
    low = decide(make_particle(), probs_for("C", 0.5), CLASSES, blow, max_area_px=MAX_AREA)
    assert low.blow is False and low.reason == D.REASON_LOW_CONFIDENCE
    ok = decide(make_particle(), probs_for("C", 0.51), CLASSES, blow, max_area_px=MAX_AREA)
    assert ok.blow is True
    # 0 → 任何置信度都过；255 → 几乎不可能
    assert decide(
        make_particle(),
        probs_for("C", 0.34),
        CLASSES,
        blow_params(min_confidence=0),
        max_area_px=MAX_AREA,
    ).blow
    assert (
        decide(
            make_particle(),
            probs_for("C", 0.999),
            CLASSES,
            blow_params(min_confidence=255),
            max_area_px=MAX_AREA,
        ).reason
        == D.REASON_LOW_CONFIDENCE
    )


def test_score_below_half_blows_stone_whose_top1_is_another_class():
    """分数 = 要吹的类别的概率：top-1 是好料、但有四成像 B 的，门槛放到四成以下就吹。"""
    two = ["A", "B"]
    probs = np.array([0.6, 0.4], np.float32)

    def at(conf: int) -> Decision:
        blow = BlowParams(classes=["B"], min_confidence=conf, size_min=0, size_max=255)
        return decide(make_particle(), probs, two, blow, max_area_px=MAX_AREA)

    kept = at(128)
    assert kept.blow is False and kept.reason == D.REASON_CLASS_NOT_SELECTED
    assert kept.cls == "A" and kept.conf == pytest.approx(0.6) and kept.score == pytest.approx(0.4)
    assert at(103).blow is False  # 103 / 255 = 0.404 > 0.4
    blown = at(102)  # 102 / 255 = 0.4
    assert blown.blow is True and blown.reason == D.REASON_BLOW
    assert blown.cls == "A" and blown.score == pytest.approx(0.4)
    assert at(0).blow is True


@pytest.mark.parametrize("conf", [128, 150, 180, 204, 230, 255])
def test_two_classes_at_128_and_above_same_as_top1_rule(conf):
    """两类、只吹一类、门槛 ≥ 128：结果与原来"top-1 是它且置信度够"逐颗相同。"""
    rng = np.random.default_rng(conf)
    blow = BlowParams(classes=["B"], min_confidence=conf, size_min=0, size_max=255)
    pb = np.concatenate([rng.random(400), np.arange(256) / 255.0, [0.5, 0.501, 0.502]])
    for b in pb.astype(np.float32):
        probs = np.array([np.float32(1.0) - b, b], np.float32)
        old = bool(int(np.argmax(probs)) == 1 and float(probs[1]) >= conf / 255.0)
        assert decide(make_particle(), probs, ["A", "B"], blow, max_area_px=MAX_AREA).blow is old


def test_score_sums_selected_classes():
    probs = np.array([0.3, 0.35, 0.35], np.float32)  # top-1 是 B（0.35），B + C = 0.7
    blow = blow_params(classes=["B", "C"], min_confidence=170)  # 门槛 0.667
    d = decide(make_particle(), probs, CLASSES, blow, max_area_px=MAX_AREA)
    assert d.blow is True and d.cls == "B" and d.score == pytest.approx(0.7)
    assert D.blow_score(probs, CLASSES, ["A", "B", "C"]) == pytest.approx(1.0)
    assert D.blow_score(probs, CLASSES, ["C"]) == float(probs[2])


@pytest.mark.parametrize("classes", [[], ["Z"]])
def test_nothing_selected_never_blows_even_at_zero_threshold(classes):
    blow = blow_params(classes=classes, min_confidence=0)
    d = decide(make_particle(), probs_for("C", 0.9), CLASSES, blow, max_area_px=MAX_AREA)
    assert d.blow is False and d.reason == D.REASON_CLASS_NOT_SELECTED and d.score == 0.0
    assert D.blow_score(probs_for("C", 0.9), CLASSES, classes) is None


def test_score_bin_agrees_with_threshold_comparison():
    """分布图按 score_bin 分格；"格号 ≥ 门槛"必须和实际的"分数 ≥ 门槛 / 255"逐个一致。"""
    rng = np.random.default_rng(7)
    scores = np.concatenate([rng.random(2000), np.arange(256) / 255.0, [0.0, 1.0]]).astype(
        np.float32
    )
    for s in scores:
        t = D.score_bin(float(s))
        assert 0 <= t <= 255
        for conf in (0, 1, t - 1, t, t + 1, 128, 255):
            if 0 <= conf <= 255:
                assert (t >= conf) is (float(s) >= conf / 255.0)


def test_size_norm_is_sqrt_of_area_ratio():
    assert size_norm(0, MAX_AREA) == 0
    assert size_norm(MAX_AREA, MAX_AREA) == 255
    assert size_norm(MAX_AREA * 5, MAX_AREA) == 255, "超过上限按上限计（滑块满刻度）"
    assert size_norm(MAX_AREA // 4, MAX_AREA) == round(255 * 0.5)
    assert size_norm(100, MAX_AREA) == round(255 * math.sqrt(0.01))
    vals = [size_norm(a, MAX_AREA) for a in range(0, MAX_AREA + 1, 250)]
    assert vals == sorted(vals), "单调"
    with pytest.raises(ValueError):
        size_norm(10, 0)
    with pytest.raises(ValueError):
        size_norm(-1, 10)


def test_size_out_of_range_branches():
    small = make_particle(area=100)  # size_norm ≈ 26
    big = make_particle(area=MAX_AREA)  # 255
    blow = blow_params(size_min=50, size_max=200)
    d1 = decide(small, probs_for("C", 0.9), CLASSES, blow, max_area_px=MAX_AREA)
    assert d1.blow is False and d1.reason == D.REASON_SIZE_OUT_OF_RANGE
    d2 = decide(big, probs_for("C", 0.9), CLASSES, blow, max_area_px=MAX_AREA)
    assert d2.blow is False and d2.reason == D.REASON_SIZE_OUT_OF_RANGE
    mid = make_particle(area=MAX_AREA // 4)  # 128
    assert decide(mid, probs_for("C", 0.9), CLASSES, blow, max_area_px=MAX_AREA).blow is True
    # 边界含端点
    edge = blow_params(size_min=128, size_max=128)
    assert decide(mid, probs_for("C", 0.9), CLASSES, edge, max_area_px=MAX_AREA).blow is True


def test_truncated_particle_not_blown_unless_allowed():
    p = make_particle(truncated=True)
    d = decide(p, probs_for("C", 0.99), CLASSES, blow_params(), max_area_px=MAX_AREA)
    assert d.blow is False and d.reason == D.REASON_TRUNCATED and d.cls == "C"
    d2 = decide(
        p, probs_for("C", 0.99), CLASSES, blow_params(), max_area_px=MAX_AREA, blow_truncated=True
    )
    assert d2.blow is True and d2.reason == D.REASON_BLOW


def test_reason_precedence_truncated_then_class_then_conf_then_size():
    # 截断 + 类别不选 + 低置信度 + 粒度越界：reason 报 truncated
    p = make_particle(truncated=True, area=1)
    blow = blow_params(size_min=200)
    assert (
        decide(p, probs_for("A", 0.4), CLASSES, blow, max_area_px=MAX_AREA).reason
        == D.REASON_TRUNCATED
    )
    p2 = make_particle(area=1)
    assert (
        decide(p2, probs_for("A", 0.4), CLASSES, blow, max_area_px=MAX_AREA).reason
        == D.REASON_CLASS_NOT_SELECTED
    )
    assert (
        decide(p2, probs_for("C", 0.4), CLASSES, blow, max_area_px=MAX_AREA).reason
        == D.REASON_LOW_CONFIDENCE
    )
    assert (
        decide(p2, probs_for("C", 0.9), CLASSES, blow, max_area_px=MAX_AREA).reason
        == D.REASON_SIZE_OUT_OF_RANGE
    )


def test_no_classifier_decision():
    d = Decision.no_classifier()
    assert d.blow is False and d.cls == "" and d.conf == 0.0 and d.reason == D.REASON_NO_CLASSIFIER
    assert D.REASON_NO_CLASSIFIER in D.REASONS and len(set(D.REASONS)) == 6


def test_decide_validates_shapes():
    p = make_particle()
    with pytest.raises(ValueError):
        decide(p, np.array([0.5, 0.5], np.float32), CLASSES, blow_params(), max_area_px=MAX_AREA)
    with pytest.raises(ValueError):
        decide(p, np.array([1.0], np.float32), [], blow_params(), max_area_px=MAX_AREA)
    with pytest.raises(ValueError):
        decide(p, probs_for("C", 0.9), CLASSES, blow_params(), max_area_px=0)


def test_decide_batch():
    parts = [make_particle(), make_particle(area=100), make_particle(truncated=True)]
    probs = np.stack([probs_for("C", 0.9), probs_for("C", 0.9), probs_for("C", 0.9)])
    blow = blow_params(size_min=50)
    out = decide_batch(parts, probs, CLASSES, blow, max_area_px=MAX_AREA)
    assert [d.reason for d in out] == [
        D.REASON_BLOW,
        D.REASON_SIZE_OUT_OF_RANGE,
        D.REASON_TRUNCATED,
    ]
    assert decide_batch([], np.zeros((0, 3)), CLASSES, blow, max_area_px=MAX_AREA) == []
    with pytest.raises(ValueError):
        decide_batch(parts, probs[:2], CLASSES, blow, max_area_px=MAX_AREA)
    with pytest.raises(ValueError):
        decide_batch(parts, probs[:, :2], CLASSES, blow, max_area_px=MAX_AREA)
    with pytest.raises(ValueError):
        decide_batch(parts, probs.reshape(-1), CLASSES, blow, max_area_px=MAX_AREA)


# --------------------------------------------------------------------------------------
# eject_items
# --------------------------------------------------------------------------------------


def _blown(n: int) -> list[Decision]:
    return [Decision(True, "C", 0.9, D.REASON_BLOW) for _ in range(n)]


VALVE = ValveParams(delay=100, lead=3.0, lag=2.0, min_blow=5.0, max_blow=200.0)
RATE = 1000.0  # 行/秒：1 行 = 1 ms，便于心算


def _line_time(line: int) -> float:
    """行号 → 时刻：第 ``line`` 行在 ``(line + 1) / RATE`` 秒扫描完。"""
    return (line + 1) / RATE


def _eject(parts, decisions, nm, **kw):
    kw.setdefault("line_time", _line_time)
    kw.setdefault("valve", VALVE)
    return eject_items(parts, decisions, nm, **kw)


def test_eject_items_offset_and_expand():
    nm = NozzleMap(0, 4096, 64)  # 每喷头 64 px
    p = make_particle(x=100, w=20, h=30, trailing_line=777)  # x_range (100, 119) → 喷头 2
    (it,) = _eject([p], _blown(1), nm, offset_x=0)
    assert (it.nozzle_first, it.nozzle_last) == (2, 2)
    # 头部行 = 777 − 30 + 1 = 748 → 0.749 s；尾部行 777 → 0.778 s
    assert it.t_open == pytest.approx(0.749 + 0.100 - 0.003)
    assert it.duration == pytest.approx((0.778 + 0.100 + 0.002) - it.t_open)
    # offset_x 是传感器坐标偏移：+64 → 喷头 3
    assert _eject([p], _blown(1), nm, offset_x=64)[0].nozzle_first == 3
    # 跨喷头：x 120~199 → 2~4（含 3 的边界 128、192）
    wide = make_particle(x=120, w=80, trailing_line=5)
    it = _eject([wide], _blown(1), nm, offset_x=0)[0]
    assert (it.nozzle_first, it.nozzle_last) == (2, 4)
    # expand=1 向两侧各扩一个
    it2 = _eject([wide], _blown(1), nm, offset_x=0, expand=1)[0]
    assert (it2.nozzle_first, it2.nozzle_last) == (1, 5)
    # 两侧裁到 1..n
    left = make_particle(x=0, w=10, trailing_line=1)
    it3 = _eject([left], _blown(1), nm, offset_x=0, expand=3)[0]
    assert (it3.nozzle_first, it3.nozzle_last) == (1, 4)


def test_blow_window_covers_head_to_tail_with_limits():
    # 长 40 ms 的矿石：提前 3 ms 开，尾部过后再吹 2 ms → 45 ms
    t_open, dur = blow_window(1.000, 1.040, VALVE)
    assert t_open == pytest.approx(1.000 + 0.100 - 0.003) and dur == pytest.approx(0.045)
    # 很短的矿石：不短于 min_blow
    _, dur = blow_window(1.000, 1.0005, VALVE.model_copy(update={"min_blow": 8.0}))
    assert dur == pytest.approx(0.008)
    # 特别长的：不长于 max_blow
    _, dur = blow_window(1.000, 2.000, VALVE)
    assert dur == pytest.approx(0.200)
    # 延时、提前量可调
    t_open, _ = blow_window(1.0, 1.01, VALVE.model_copy(update={"delay": 0, "lead": 0.0}))
    assert t_open == pytest.approx(1.0)


def _frame(line_end: int, ts: float, lines: int = 100):
    return Frame(seq=0, line_start=line_end - lines, image=np.zeros((lines, 4, 3), np.uint8), ts=ts)


def test_line_clock_estimates_rate_and_filters_jitter():
    clock = LineClock(nominal_rate_hz=1000.0)
    assert not clock.ready
    with pytest.raises(RuntimeError):
        clock.time_of(0)
    clock.update(_frame(100, 10.100))
    assert clock.ready and clock.rate == 1000.0, "只有一块：用标称行频"
    assert clock.time_of(99) == pytest.approx(10.100), "块的最后一行 ≈ 收到这一块的时刻"
    assert clock.time_of(0) == pytest.approx(10.001)
    # 实际行频只有 800（相机被曝光限制降了行频）：用时间戳估出来，而不是信配置
    clock.reset()
    for i in range(1, 21):
        clock.update(_frame(i * 100, 20.0 + i * 0.125))
    assert clock.rate == pytest.approx(800.0, rel=1e-6)
    assert clock.time_of(2000 - 1) == pytest.approx(22.5)
    assert clock.time_of(2000 - 1 - 80) == pytest.approx(22.4)
    # 个别块的时间戳偏晚（取图回调被调度晚了）不影响换算
    clock.reset()
    for i in range(1, 21):
        late = 0.030 if i in (7, 13) else 0.0
        clock.update(_frame(i * 100, 30.0 + i * 0.1 + late))
    assert clock.time_of(2000 - 1) == pytest.approx(32.0, abs=1e-6)
    # 行号倒退（重新开流）：自动重来
    clock.update(_frame(100, 40.0))
    assert clock.rate == 1000.0 and clock.time_of(99) == pytest.approx(40.0)


def test_eject_items_global_numbering_for_second_camera():
    nm = NozzleMap(0, 4096, 64, camera_index=1)
    p = make_particle(x=0, w=10, trailing_line=9)
    it = _eject([p], _blown(1), nm, offset_x=0)[0]
    assert (it.nozzle_first, it.nozzle_last) == (65, 65)


def test_eject_items_skips_out_of_range_unknown_line_and_not_blown():
    nm = NozzleMap(512, 1024, 8)  # 有效区 [512, 1024)
    outside = make_particle(x=100, w=20, trailing_line=1)
    inside = make_particle(x=600, w=20, trailing_line=2)
    unknown_line = make_particle(x=600, w=20, trailing_line=-1)
    not_blown = make_particle(x=700, w=20, trailing_line=3)
    decisions = [*_blown(3), Decision(False, "A", 0.9, D.REASON_CLASS_NOT_SELECTED)]
    items, skipped = eject_items_counted(
        [outside, inside, unknown_line, not_blown],
        decisions,
        nm,
        offset_x=0,
        line_time=_line_time,
        valve=VALVE,
    )
    assert len(items) == 1 and (items[0].nozzle_first, items[0].nozzle_last) == (2, 2)
    assert skipped == 2, "越界与无行号各算一次跳过；未吹的不算"
    # offset_x 把越界颗粒移进有效区
    items2, skipped2 = eject_items_counted(
        [outside], _blown(1), nm, offset_x=500, line_time=_line_time, valve=VALVE
    )
    assert len(items2) == 1 and skipped2 == 0
    with pytest.raises(ValueError):
        _eject([inside], [], nm, offset_x=0)
    # 部分相交只取相交部分
    straddle = make_particle(x=500, w=100, trailing_line=4)  # 500~599 ∩ [512,1024) → 喷头 1~2
    it = _eject([straddle], _blown(1), nm, offset_x=0)[0]
    assert (it.nozzle_first, it.nozzle_last) == (1, 2)


@pytest.mark.parametrize("rate", [21500.0, 20400.0])
def test_line_clock_ignores_late_frames(rate):
    """偶尔晚到的块不能影响推算的时刻：不只是晚到的那一块，它成为窗口里最老一块时也不行。"""
    clock = LineClock(nominal_rate_hz=21500.0)
    rng = np.random.default_rng(3)
    img = np.zeros((256, 2, 3), np.uint8)
    for k in range(600):
        late = 0.008 if rng.random() < 0.05 else rng.exponential(0.0002)
        ts = 50.0 + (k + 1) * 256 / rate + late
        clock.update(Frame(seq=k, line_start=k * 256, image=img, ts=ts, camera_id=1))
        if k >= 100:
            line = k * 256 + 100
            assert clock.time_of(line) == pytest.approx(50.0 + (line + 1) / rate, abs=0.0007)


def test_blow_window_fixed_duration_ignores_stone_length():
    v = VALVE.model_copy(update={"fixed_blow": 15.0, "min_blow": 30.0, "lag": 9.0})
    for tail in (1.001, 1.012, 1.080):  # 短、中、长的石头都吹一样久
        t_open, dur = blow_window(1.000, tail, v)
        assert t_open == pytest.approx(1.000 + 0.100 - 0.003) and dur == pytest.approx(0.015)
    with pytest.raises(ValueError, match="fixed_blow"):
        ValveParams(fixed_blow=100, max_blow=50, test_blow=20)


def _mask_particle(mask: np.ndarray, x: int, trailing_line: int, margin: int = 8) -> Particle:
    h, w = mask.shape
    crop = np.zeros((h + 2 * margin, w + 2 * margin, 4), np.uint8)
    crop[margin : margin + h, margin : margin + w, 3] = mask.astype(np.uint8) * 255
    return Particle(
        bbox=(x, 0, w, h),
        centroid_x=x + w / 2,
        centroid_y=h / 2,
        area=int(mask.sum()),
        trailing_y=h - 1,
        crop_rgba=crop,
        trailing_line=trailing_line,
    )


def _shape(p, nm, valve, **kw):
    head = p.trailing_line - p.bbox[3] + 1
    return D.shape_windows(
        p, nm, offset_x=0, head_line=head, line_time=lambda n: n / 1000.0, valve=valve, **kw
    )


def test_shape_windows_follow_the_stone_per_nozzle():
    """斜着的长条：每个喷头只在长条经过它的那一段开，而不是都从头吹到尾。"""
    nm = NozzleMap(0, 640, 10)  # 每个喷头 64 像素
    mask = np.zeros((300, 192), bool)
    for k in range(3):  # 三段台阶：喷头 2、3、4 各占 100 行
        mask[k * 100 : (k + 1) * 100, k * 64 : (k + 1) * 64] = True
    p = _mask_particle(mask, x=64, trailing_line=1299)
    v = ValveParams(delay=100, lead=3, lag=2, min_blow=5, max_blow=400, test_blow=20)
    wins = _shape(p, nm, v)
    assert [w[0] for w in wins] == [2, 3, 4]
    for k, (_, t_open, t_close) in enumerate(wins):
        assert t_open == pytest.approx((1000 + k * 100) / 1000 + 0.100 - 0.003)
        assert t_close == pytest.approx((1000 + k * 100 + 99) / 1000 + 0.100 + 0.002)
    # 各喷头时刻不同 → 三条指令；整颗一起吹只有一条、每个喷头都吹满 300 行
    assert len(D.windows_to_items(wins)) == 3
    box = _eject([p], _blown(1), nm, offset_x=0, valve=v)
    assert len(box) == 1 and box[0].duration == pytest.approx(0.299 + 0.005)
    shaped = _eject([p], _blown(1), nm, offset_x=0, valve=v.model_copy(update={"by_shape": True}))
    assert [(i.nozzle_first, i.nozzle_last) for i in shaped] == [(2, 2), (3, 3), (4, 4)]
    assert all(i.duration == pytest.approx(0.099 + 0.005) for i in shaped)


def test_shape_windows_skip_grazed_nozzle_merge_and_expand():
    nm = NozzleMap(0, 640, 10, camera_index=1)
    mask = np.ones((50, 140), bool)  # x 54~193：喷头 1 只沾 10 列，喷头 2、3 占满，喷头 4 只沾 2 列
    p = _mask_particle(mask, x=54, trailing_line=549)
    v = ValveParams(delay=100, lead=3, lag=2, min_blow=5, max_blow=200, test_blow=20)
    wins = _shape(p, nm, v)
    assert [w[0] for w in wins] == [12, 13], "沾边的两个不开；编号是全局的"
    items = D.windows_to_items(wins)
    assert len(items) == 1 and (items[0].nozzle_first, items[0].nozzle_last) == (12, 13)
    assert [w[0] for w in _shape(p, nm, v, expand=1)] == [11, 12, 13, 14]
    # 整颗都只沾边（很窄的石头骑在两个喷头中间）：留占得多的那个，不能一个都不开
    thin = _mask_particle(np.ones((50, 20), bool), x=58, trailing_line=549)
    assert [w[0] for w in _shape(thin, nm, v)] == [12]
    # 时刻差超过 1 ms 的相邻喷头不合并；不相邻的也不合并
    assert len(D.windows_to_items([(1, 1.0, 1.02), (2, 1.0005, 1.0205), (3, 1.003, 1.02)])) == 2
    assert len(D.windows_to_items([(1, 1.0, 1.02), (3, 1.0, 1.02)])) == 2
    # 完全在有效区之外
    out = _mask_particle(np.ones((50, 20), bool), x=700, trailing_line=549)
    assert _shape(out, nm, v) == []
