"""抢先吹（``valve.early_ms``）：矿石没过完相机就按已看到的部分先下发，整颗过完再补尾巴。"""

from __future__ import annotations

import itertools

import cv2
import numpy as np
import pytest

from oresorter.camera.base import Frame
from oresorter.config import BlowParams, CaptureSettings, ValveParams
from oresorter.mcu.link import EjectItem
from oresorter.runtime.decision import REASON_EARLY
from oresorter.runtime.pipeline import EARLY_EXTEND_GAP_S, ClassifySink
from oresorter.vision import segment as sg
from oresorter.vision.nozzle import NozzleMap
from oresorter.vision.stitch import ChunkStitcher

RATE = 21500.0
W = 1024
CHUNK = 128
CLASSES = ["A", "B", "C"]
BLUE, RED = (0, 0, 255), (220, 30, 30)


class _Clf:
    """按图块高度出结果的分类器替身：``tall_only`` 时只有够高的图判为 C（模拟"前半段看不出来"）。"""

    backend = "fake"
    image_size = 32
    classes = CLASSES

    def __init__(self, cls: str = "C"):
        self.cls = cls
        self.calls = 0
        self.items = 0

    def predict(self, batch: np.ndarray):
        self.calls += 1
        self.items += batch.shape[0]
        probs = np.full((batch.shape[0], 3), 0.05, np.float32)
        probs[:, CLASSES.index(self.cls)] = 0.9
        return probs, list(CLASSES)


def _belt(stones: list[tuple[int, int, int, int]], lines: int) -> np.ndarray:
    """``stones``：``(x0, y0, w, h)`` 的实心矩形矿石。"""
    img = np.empty((lines, W, 3), np.uint8)
    img[:] = BLUE
    for x0, y0, w, h in stones:
        cv2.rectangle(img, (x0, y0), (x0 + w - 1, y0 + h - 1), RED, -1)
    return img


def _run(
    belt: np.ndarray,
    valve: ValveParams,
    *,
    clf=None,
    enabled: bool = True,
    overlap: int = 768,
    lazy: bool = False,
    split_touching: bool = False,
    size_min: int = 0,
):
    """逐块喂给 拼接器 + 分选 sink，返回 ``(sink, [(块号, EjectItem)], 累计 blown, 全部 decisions)``。

    ``lazy=True`` 按运行时流水线的做法：没过完的矿石只定位不细算，抢先吹时再按需细算。
    """
    clf = clf if clf is not None else _Clf()
    st = CaptureSettings(
        bg_mode="color",
        bg_color=list(BLUE),
        erode_px=0,
        dilate_px=0,
        min_area_px=50,
        split_touching=split_touching,
    )
    sink = ClassifySink(
        clf,
        NozzleMap(0, W, 64),
        blow=BlowParams(classes=["C"], min_confidence=100, size_min=size_min),
        valve=lambda: valve,
        line_rate_hz=RATE,
        offset_x=0,
        max_area_px=2_000_000,
    )
    sink.set_blow_enabled(enabled)
    stitcher = ChunkStitcher(overlap)
    cache = sg.CoarseCache()
    out: list[tuple[int, EjectItem]] = []
    blown = 0
    decisions = []
    for k in range(belt.shape[0] // CHUNK):
        f = Frame(
            seq=k,
            line_start=k * CHUNK,
            image=belt[k * CHUNK : (k + 1) * CHUNK],
            ts=(k + 1) * CHUNK / RATE,
            camera_id=1,
        )
        proc: list[np.ndarray] = []

        def seg(im: np.ndarray, proc=proc):
            proc.append(im)
            if not lazy:
                return sg.segment(im, None, st)
            used = stitcher.overlap_used
            return sg.segment(
                im,
                None,
                st,
                coarse_scale=4,
                skip_above=used - 1 if used > 0 else None,
                coarse_cache=cache,
                origin_line=stitcher.y_offset,
                lazy_bottom=True,
            )

        def refine(p, proc=proc):
            x, y, w, _ = p.bbox
            return sg.segment_bottom_region(proc[0], None, st, x, x + w - 1, y)

        parts = stitcher.process(f, seg)
        res = sink.handle(f, parts, stitcher.pending, refine if lazy else None)
        out += [(k, it) for it in res.eject]
        blown += res.blown
        decisions += res.decisions or []
    return sink, out, blown, decisions


@pytest.fixture(params=[False, True], ids=["full", "lazy"])
def lazy(request) -> bool:
    return bool(request.param)


def _t(line: int) -> float:
    return (line + 1) / RATE


def test_off_by_default_waits_for_whole_stone(lazy):
    belt = _belt([(300, 200, 80, 600)], CHUNK * 12)
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5)
    assert v.early_ms == 0
    sink, items, blown, _ = _run(belt, v, lazy=lazy)
    assert sink.early_sent == 0 and blown == 1 and len(items) == 1
    k, it = items[0]
    assert k == (200 + 600) // CHUNK  # 尾部（第 799 行）所在的块之后那一块才发得出来
    assert it.t_open == pytest.approx(_t(200) + 0.057, abs=1e-4)
    assert it.t_open + it.duration == pytest.approx(_t(799) + 0.062, abs=1e-4)


def test_early_sends_before_stone_finishes_then_extends_to_real_tail(lazy):
    belt = _belt([(300, 200, 80, 600)], CHUNK * 12)
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, early_ms=10)  # 10 ms ≈ 215 行
    sink, items, blown, decisions = _run(belt, v, lazy=lazy)
    assert sink.early_sent == 1 and sink.early_extended == 1 and blown == 1
    assert len(items) == 2
    (k1, first), (k2, ext) = items
    # 露出 215 行以上的第一块就发：第 3 块结束时看到第 200~511 行（312 行），上一块只有 184 行
    assert k1 == 3 and k2 == (200 + 600) // CHUNK
    assert first.t_open == pytest.approx(_t(200) + 0.057, abs=1e-4)
    assert first.t_open + first.duration == pytest.approx(_t(511) + 0.062, abs=1e-4)
    # 补发的尾巴：同样的喷头，紧接着前一段，吹到真实尾部
    assert (ext.nozzle_first, ext.nozzle_last) == (first.nozzle_first, first.nozzle_last)
    assert ext.t_open == pytest.approx(first.t_open + first.duration + EARLY_EXTEND_GAP_S, abs=1e-6)
    assert ext.t_open + ext.duration == pytest.approx(_t(799) + 0.062, abs=1e-4)
    assert [d.blow for d in decisions] == [True]
    assert sink._early == []  # 对上号后记录清掉


def test_early_single_item_when_min_blow_covers_the_stone(lazy):
    belt = _belt([(300, 200, 80, 600)], CHUNK * 12)
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=40, early_ms=10)  # 石头长 28 ms < 40 ms
    sink, items, blown, _ = _run(belt, v, lazy=lazy)
    assert sink.early_sent == 1 and sink.early_extended == 0 and blown == 1
    assert len(items) == 1 and items[0][0] == 3
    assert items[0][1].duration == pytest.approx(0.040, abs=1e-6)


def test_short_stone_goes_through_normal_path(lazy):
    belt = _belt([(300, 200, 80, 100)], CHUNK * 8)  # 100 行，不到 215 行
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, early_ms=10)
    sink, items, blown, _ = _run(belt, v, lazy=lazy)
    assert sink.early_sent == 0 and blown == 1 and len(items) == 1


def test_no_duplicates_with_several_stones(lazy):
    stones = [(100, 150, 60, 500), (400, 300, 90, 90), (700, 180, 70, 700), (850, 900, 50, 260)]
    belt = _belt(stones, CHUNK * 16)
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, early_ms=8)
    sink, items, blown, _ = _run(belt, v, lazy=lazy)
    _, off_items, off_blown, _ = _run(belt, v.model_copy(update={"early_ms": 0.0}), lazy=lazy)
    assert blown == off_blown == 4
    assert sink.early_sent == 3 and len(off_items) == 4

    # 每颗石头：抢先吹与不抢先吹，总的吹气区间（最早开阀 ~ 最晚关阀）一致，喷头一致
    def cover(its):
        d: dict[tuple[int, int], tuple[float, float]] = {}
        for _, it in its:
            key = (it.nozzle_first, it.nozzle_last)
            a, b = d.get(key, (it.t_open, it.t_open + it.duration))
            d[key] = (min(a, it.t_open), max(b, it.t_open + it.duration))
        return d

    got, want = cover(items), cover(off_items)
    assert got.keys() == want.keys()
    for key in want:
        assert got[key][0] == pytest.approx(want[key][0], abs=1e-4)
        # 关阀时刻：差不到"间隙 + 最短补发时长"（3 ms）的尾巴不补发，所以允许早这么多，但不会更晚
        assert want[key][1] - 0.003 - 1e-4 <= got[key][1] <= want[key][1] + 1e-4
    # 抢先吹的那三颗都比等整颗过完更早发出
    first_chunk = {}
    for k, it in items:
        first_chunk.setdefault((it.nozzle_first, it.nozzle_last), k)
    off_chunk = {(it.nozzle_first, it.nozzle_last): k for k, it in off_items}
    assert sum(first_chunk[key] < off_chunk[key] for key in off_chunk) == 3


def test_early_not_blown_falls_back_to_full_decision(lazy):
    belt = _belt([(300, 200, 80, 600)], CHUNK * 12)
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, early_ms=10)
    sink, items, blown, _ = _run(belt, v, clf=_Clf("A"))  # A 不在吹气类别里
    assert sink.early_sent == 0 and items == [] and blown == 0
    assert sink._early == []


def test_early_blow_is_not_withdrawn_by_full_decision(lazy):
    """抢先判为吹的：整颗过完时不再分类（省一次推理），类别记抢先判断的那个。"""
    belt = _belt([(300, 200, 80, 600)], CHUNK * 12)
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, early_ms=10)
    clf = _Clf()
    sink, items, blown, decisions = _run(belt, v, clf=clf, lazy=lazy)
    assert sink.early_sent == 1 and blown == 1 and len(items) == 2
    assert clf.calls == 1 and clf.items == 1
    assert [(d.blow, d.cls, d.reason) for d in decisions] == [(True, "C", REASON_EARLY)]


def test_lazy_does_not_reclassify_a_stone_judged_not_to_blow_until_it_finishes():
    belt = _belt([(300, 200, 80, 900)], CHUNK * 14)
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, early_ms=10)
    clf = _Clf("A")
    sink, items, blown, decisions = _run(belt, v, clf=clf, lazy=True)
    assert items == [] and blown == 0 and sink.early_sent == 0
    assert clf.calls == 2  # 抢先一次 + 整颗过完一次，中间那几块不重复算
    assert [(d.blow, d.cls) for d in decisions] == [(False, "A")]


def test_lazy_refines_stub_only_when_needed():
    """抢先吹关着时，没过完的矿石一次都不细算（不调用 refine）。"""
    belt = _belt([(300, 200, 80, 600)], CHUNK * 12)
    calls = []
    orig = sg.segment_bottom_region
    try:
        sg.segment_bottom_region = lambda *a, **k: calls.append(1) or orig(*a, **k)
        _run(belt, ValveParams(delay=60, min_blow=5), lazy=True)
        assert calls == []
        _run(belt, ValveParams(delay=60, min_blow=5, early_ms=10), lazy=True)
        assert len(calls) == 1
    finally:
        sg.segment_bottom_region = orig


def test_blow_disabled_means_no_early(lazy):
    belt = _belt([(300, 200, 80, 600)], CHUNK * 12)
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, early_ms=10)
    sink, items, blown, _ = _run(belt, v, enabled=False, lazy=lazy)
    assert sink.early_sent == 0 and items == [] and blown == 0


def test_stitcher_pending_lists_stones_still_passing():
    belt = _belt([(300, 200, 80, 600)], CHUNK * 12)
    st = CaptureSettings(
        bg_mode="color", bg_color=list(BLUE), erode_px=0, dilate_px=0, min_area_px=50
    )
    stitcher = ChunkStitcher(768)
    seen = []
    for k in range(12):
        f = Frame(
            seq=k,
            line_start=k * CHUNK,
            image=belt[k * CHUNK : (k + 1) * CHUNK],
            ts=0.0,
            camera_id=1,
        )
        done = stitcher.process(f, lambda im: sg.segment(im, None, st))
        seen.append((len(done), [(p.extra["head_line"], p.height) for p in stitcher.pending]))
    assert seen[0] == (0, [])
    assert seen[1] == (0, [(200, 56)])
    assert seen[3] == (0, [(200, 312)])
    assert seen[5] == (0, [(200, 568)])
    assert seen[6] == (1, [])  # 整颗过完：进入 select 的结果，不再 pending
    stitcher.reset()
    assert stitcher.pending == []


def test_early_with_splitting_classifies_a_real_crop(monkeypatch):
    """开了拆粘连时没过完的矿石先不切图；抢先吹拿去分类之前要补上，不能拿空图去判。"""
    seen: list[tuple[int, ...]] = []
    orig = sg.ensure_crop

    def spy(p):
        assert p.crop_rgba.size == 0
        orig(p)
        seen.append(p.crop_rgba.shape)

    monkeypatch.setattr("oresorter.runtime.pipeline.ensure_crop", spy)
    belt = _belt([(300, 200, 80, 600)], CHUNK * 12)
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, early_ms=10)
    sink, items, blown, _ = _run(belt, v, lazy=True, split_touching=True)
    assert sink.early_sent == 1 and blown == 1 and len(items) == 2
    assert len(seen) == 1 and seen[0][0] > 200 and seen[0][1] > 80


class _ClfByColour:
    """偏红的判 C（吹），其余判 A。"""

    backend = "fake"
    image_size = 32
    classes = CLASSES

    def predict(self, batch: np.ndarray):
        probs = np.full((batch.shape[0], 3), 0.05, np.float32)
        for i, x in enumerate(batch):
            red = float((x[0] * 0.229 + 0.485).mean() - (x[1] * 0.224 + 0.456).mean())
            probs[i, 2 if red > 0.02 else 0] = 0.9
        return probs, list(CLASSES)


@pytest.mark.parametrize("phase", range(0, CHUNK, 16))
def test_neighbour_early_blow_is_not_taken_by_a_good_stone(lazy, phase):
    """L 形的好石头旁边紧挨着一颗该吹的（外框互相重叠，该吹的靠左、记录排在前面）：只吹该吹的那颗，好的不能对上它的记录。"""
    belt = _belt([], CHUNK * 14)
    y = 200 + phase
    grey, red = (150, 150, 150), (220, 30, 30)
    cv2.rectangle(belt, (300, y + 60), (460, y + 700), red, -1)
    cv2.rectangle(belt, (480, y), (600, y + 560), grey, -1)
    cv2.rectangle(belt, (400, y), (600, y + 40), grey, -1)
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, early_ms=8)
    _, _, blown, decisions = _run(belt, v, clf=_ClfByColour(), lazy=lazy)
    assert len(decisions) == 2 and blown == 1
    assert sorted(d.cls for d in decisions) == ["A", "C"]


def test_fixed_blow_sends_one_item_and_never_extends(lazy):
    """固定时长：抢先吹的那一条就是全部，石头再长也不补发；不开抢先吹时开关时刻完全一样。"""
    belt = _belt([(300, 200, 80, 600)], CHUNK * 12)
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, fixed_blow=15, early_ms=10)
    sink, items, blown, _ = _run(belt, v, lazy=lazy)
    assert sink.early_sent == 1 and sink.early_extended == 0 and blown == 1 and len(items) == 1
    assert items[0][1].t_open == pytest.approx(_t(200) + 0.057, abs=1e-4)
    assert items[0][1].duration == pytest.approx(0.015, abs=1e-6)
    _, off, _, _ = _run(belt, v.model_copy(update={"early_ms": 0.0}), lazy=lazy)
    assert len(off) == 1 and off[0][1].duration == pytest.approx(0.015, abs=1e-6)
    assert off[0][1].t_open == pytest.approx(items[0][1].t_open, abs=1e-4)


@pytest.mark.parametrize("early_ms", [0.0, 10.0])
def test_by_shape_each_nozzle_opens_only_while_the_stone_passes(lazy, early_ms):
    """斜着的长条 + 按形状吹：每个喷头的吹气只盖住长条经过它的那一段；开不开抢先吹，合起来都一样。"""
    belt = _belt([], CHUNK * 12)
    cv2.fillPoly(belt, [np.array([(300, 200), (379, 200), (579, 799), (500, 799)])], RED)
    nm = NozzleMap(0, W, 64)
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, early_ms=early_ms, by_shape=True)
    sink, items, blown, decisions = _run(belt, v, lazy=lazy)
    assert blown == 1 and len(decisions) == 1
    assert (sink.early_sent == 1) == (early_ms > 0)
    spans: dict[int, list[tuple[float, float]]] = {}
    for _, it in items:
        for z in range(it.nozzle_first, it.nozzle_last + 1):
            spans.setdefault(z, []).append((it.t_open, it.t_open + it.duration))
    red = (belt[:, :, 0] > 128) & (belt[:, :, 2] < 128)
    checked = 0
    for z in range(1, 65):
        a, b = nm.range_of(z)
        rows = np.flatnonzero(red[:, a : b + 1].any(axis=1))
        cover = red[:, a : b + 1].any(axis=0).mean() if rows.size else 0.0
        if cover < 0.1:
            assert z not in spans or cover > 0, "没碰到的喷头不能开"
            continue
        if cover < 0.5:
            continue  # 沾边的喷头开不开都可以
        checked += 1
        got = sorted(spans[z])
        want_open, want_close = _t(rows[0]) + 0.057, _t(rows[-1]) + 0.062
        assert got[0][0] == pytest.approx(want_open, abs=5e-4)
        # 抢先吹补尾巴时，不到 2 ms 的尾巴不补（再加 1 ms 间隙），所以最多少吹 3 ms
        short = 0.003 if early_ms > 0 else 0.0
        assert want_close - short - 5e-4 <= got[-1][1] <= want_close + 5e-4
        for (_, c0), (o1, _) in itertools.pairwise(got):
            assert 0 < o1 - c0 <= 0.0011, "同一个喷头的两段不重叠，中间最多断 1 ms"
        # 长条经过一个喷头约 13 ms（加提前滞后 18 ms），整颗一起吹是 33 ms
        assert got[-1][1] - got[0][0] < 0.020
    assert checked >= 10
    # 对照：整颗一起吹时每个喷头都吹满头到尾
    _, box, _, _ = _run(belt, v.model_copy(update={"by_shape": False}), lazy=lazy)
    # 整颗一起吹 + 抢先吹时，喷头按抢先看到的那部分定（19~31），后半段才经过的 32~37 不会开；按形状吹没有这个问题
    assert {(it.nozzle_first, it.nozzle_last) for _, it in box} == {(19, 31 if early_ms else 37)}
    assert max(spans) == 37
    t0, t1 = min(it.t_open for _, it in box), max(it.t_open + it.duration for _, it in box)
    assert t1 - t0 == pytest.approx(599 / RATE + 0.005, abs=1e-3)


# ---- 横跨整条皮带的前景不是矿石（2026-12-29 现场：每次开始分选 64 个喷阀一起响一声）----
def _all_nozzles(items) -> set[int]:
    return {z for _, it in items for z in range(it.nozzle_first, it.nozzle_last + 1)}


@pytest.mark.parametrize("by_shape", [False, True])
def test_whole_picture_foreground_is_not_blown_early(lazy, by_shape):
    """画面和背景完全对不上（灯灭了 / 背景要重学）：整幅都是"前景"，一直不结束。

    改之前：露出 early_ms 以上就按一颗矿石抢先吹，全部喷头同时开一次。
    """
    belt = np.empty((CHUNK * 12, W, 3), np.uint8)
    belt[:] = RED
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, early_ms=8, by_shape=by_shape)
    sink, items, blown, _ = _run(belt, v, lazy=lazy, split_touching=True)
    assert items == [] and blown == 0 and sink.early_sent == 0
    assert sink.full_width_skipped >= 1


@pytest.mark.parametrize("early_ms", [0.0, 8.0])
def test_full_width_band_at_start_is_not_blown(lazy, early_ms):
    """刚开始采集时头两块图不正常（整幅都是前景），之后恢复：这一条"横带"过完后也不能吹。"""
    belt = _belt([], CHUNK * 12)
    belt[: CHUNK * 2] = RED
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, early_ms=early_ms, by_shape=True)
    sink, items, blown, decisions = _run(belt, v, lazy=lazy)
    assert items == [] and blown == 0
    assert sink.full_width_skipped >= 1
    assert all(not d.blow for d in decisions)


def test_wide_stone_that_leaves_room_on_the_belt_is_still_blown(lazy):
    """占了半条皮带宽的大块照常吹：只有几乎盖满全部喷头的才算画面异常。"""
    belt = _belt([(100, 200, W // 2, 300)], CHUNK * 12)
    v = ValveParams(delay=60, lead=3, lag=2, min_blow=5, early_ms=8, by_shape=True)
    sink, items, blown, _ = _run(belt, v, lazy=lazy)
    assert blown == 1 and sink.full_width_skipped == 0
    hit = _all_nozzles(items)
    assert 30 <= len(hit) <= 36
