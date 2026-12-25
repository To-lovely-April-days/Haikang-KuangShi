"""看邻居定宽窄（``valve.neighbor``）：要吹的矿石前后空着就多吹，有好料的一侧收窄。"""

from __future__ import annotations

import itertools

import cv2
import numpy as np
import pytest

from oresorter.config import ValveParams
from oresorter.runtime.neighbor import PIECE_GAP_S, NeighborPlanner
from tests.test_early_eject import BLUE, CHUNK, CLASSES, RATE, RED, W, _run, _t

GREEN = (30, 200, 30)
MS = RATE / 1000.0
"""每毫秒多少行。"""


def _v(**kw) -> ValveParams:
    base = {"delay": 60, "lead": 6, "lag": 5, "min_blow": 15, "by_shape": True, "neighbor": True}
    return ValveParams(**{**base, **kw})


def _lt(line: int) -> float:
    return (line + 1) / RATE


# ---------------------------------------------------------------- 排程本身


def test_free_on_both_sides_gets_the_widest_window_after_the_next_chunk():
    """前后都空：提前给足；后面先只发到看清的地方，下一块到了再补到最宽。"""
    nb, v = NeighborPlanner(), _v()
    nb.begin(1000, [], t_floor=0.0)
    ((z, t_open, t_close),) = nb.windows([(5, 700, 950)], _lt, v)
    assert z == 5
    assert t_open == pytest.approx(_lt(700) + 0.060 - 0.012)
    # 后面只看到第 999 行：离尾部 49 行 ≈ 2.3 ms，减去 3 ms 的间隔不够，按最窄的 2 ms
    assert t_close == pytest.approx(_lt(950) + 0.060 + 0.002)
    assert nb.commit(5, t_open, t_close) == [(t_open, t_close)]
    nb.track(5, 700, 950, t_close)
    assert nb.finish(_lt, v) == []  # 这一块登记的，这一块不补
    nb.begin(1256, [], t_floor=0.0)
    ((z2, a, b),) = nb.finish(_lt, v)
    assert z2 == 5 and a == pytest.approx(t_close + PIECE_GAP_S)
    assert b == pytest.approx(_lt(950) + 0.060 + 0.010)
    assert nb.extended == 1
    nb.begin(1512, [], t_floor=0.0)
    assert nb.finish(_lt, v) == []  # 已经到最宽，不再补


def test_tail_is_widened_step_by_step_when_chunks_are_short():
    """每块图行数少、一块看不了多远：看清多少补多少，不到 2 ms 的先攒着。"""
    nb, v = NeighborPlanner(), _v()
    nb.begin(1000, [], t_floor=0.0)
    ((_, t_open, t_close),) = nb.windows([(5, 700, 998)], _lt, v)
    nb.commit(5, t_open, t_close)
    nb.track(5, 700, 998, t_close)
    nb.finish(_lt, v)
    tail = _lt(998) + 0.060
    nb.begin(1128, [], t_floor=0.0)  # 后面看清 6 ms：能滞后 3 ms，比已发的只多 1 ms，先不发
    assert nb.finish(_lt, v) == []
    nb.begin(1256, [], t_floor=0.0)  # 看清 12 ms：滞后 9 ms
    ((_, a, b),) = nb.finish(_lt, v)
    assert a == pytest.approx(t_close + PIECE_GAP_S) and b == pytest.approx(tail + 0.009, abs=1e-4)
    nb.begin(1384, [], t_floor=0.0)  # 再往后只多 1 ms，不值得发；已经看清，不再留着
    assert nb.finish(_lt, v) == []
    # 相机已经扫到关阀时刻之后还没看清的（一直被没过完的矿石挡着）：不再补
    nb.begin(1384, [(5, 5, 1400, 1)], t_floor=0.0)
    ((_, o2, c2),) = nb.windows([(5, 1100, 1390)], _lt, v)
    nb.track(5, 1100, 1390, c2)
    nb.finish(_lt, v)
    nb.begin(1390 + round(70 * MS), [], t_floor=0.0)
    assert nb.finish(_lt, v) == [] and o2 < c2


def test_good_stone_ahead_and_behind_narrow_each_side():
    nb, v = NeighborPlanner(), _v()
    nb.begin(3000, [], t_floor=0.0)
    head, tail = 1000, 1200
    ahead = head - round(7 * MS)  # 前面的好料在 7 ms 之前结束
    behind = tail + round(4 * MS)  # 后面的好料 4 ms 之后开始
    nb.add_good([(5, ahead - 100, ahead), (5, behind, behind + 100), (9, tail, tail + 50)])
    ((_, t_open, t_close),) = nb.windows([(5, head, tail)], _lt, v)
    # 前面：7 − 3 = 4 ms；后面：4 − 3 = 1 ms，不到最窄的 2 ms 按 2 ms
    assert t_open == pytest.approx(_lt(head) + 0.060 - 0.004, abs=1e-4)
    assert t_close == pytest.approx(_lt(tail) + 0.060 + 0.002, abs=1e-4)
    # 别的喷头上的好料不相干
    ((_, o6, c6),) = nb.windows([(6, head, tail)], _lt, v)
    assert o6 == pytest.approx(_lt(head) + 0.060 - 0.012) and c6 == pytest.approx(
        _lt(tail) + 0.060 + 0.010
    )
    # 好料已经知道在后面：下一块也不补
    nb.track(5, head, tail, t_close)
    nb.finish(_lt, v)
    nb.begin(3256, [], t_floor=0.0)
    assert nb.finish(_lt, v) == []


def test_good_stone_beside_means_tightest_on_both_sides_and_shortest_blow():
    nb, v = NeighborPlanner(), _v(neighbor_min_blow=9)
    nb.begin(3000, [], t_floor=0.0)
    nb.add_good([(5, 900, 1100)])
    ((_, t_open, t_close),) = nb.windows([(5, 1000, 1040)], _lt, v)  # 40 行 ≈ 1.9 ms
    assert t_open == pytest.approx(_lt(1000) + 0.060 - 0.003)
    assert t_close == pytest.approx(t_open + 0.009)  # 3 + 1.9 + 2 不到 9 ms，补到 9 ms


def test_unfinished_stone_counts_as_good_until_it_is_judged():
    """后面有一颗还没过完的：先让着它；它自己抢先吹时不拿自己当邻居。"""
    nb, v = NeighborPlanner(), _v()
    nb.begin(2000, [(4, 6, 1300, 77)], t_floor=0.0)
    ((_, t_open, t_close),) = nb.windows([(5, 1000, 1200)], _lt, v)
    assert t_close == pytest.approx(_lt(1200) + 0.060 + 0.002, abs=1e-4)  # 100 行 ≈ 4.7 ms − 3
    ((_, _, wide),) = nb.windows([(7, 1000, 1200)], _lt, v)  # 它不占 7 号喷头
    assert wide == pytest.approx(_lt(1200) + 0.060 + 0.010)
    ((_, own_open, _),) = nb.windows([(5, 1300, 1999)], _lt, v, owner=77)
    assert own_open == pytest.approx(_lt(1300) + 0.060 - 0.012)
    # 并排的没过完的矿石：两边都按最窄
    nb.begin(2000, [(5, 5, 1100, 78)], t_floor=0.0)
    ((_, t_open, t_close),) = nb.windows([(5, 1000, 1200)], _lt, v)
    assert t_open == pytest.approx(_lt(1000) + 0.060 - 0.003)
    assert t_close == pytest.approx(_lt(1200) + 0.060 + 0.002)
    # 下一块它判成了要吹的（不再是没定论的）：补到最宽
    nb.track(5, 1000, 1200, t_close)
    nb.finish(_lt, v)
    nb.begin(2256, [], t_floor=0.0)
    ((_, _, b),) = nb.finish(_lt, v)
    assert b == pytest.approx(_lt(1200) + 0.060 + 0.010)


def test_commit_never_lets_a_command_cut_another_one_short():
    """同一个阀后开的指令会接管前一条：被盖住的不发，会被接管的等对方关了再补。"""
    nb = NeighborPlanner()
    assert nb.commit(3, 1.000, 1.020) == [(1.000, 1.020)]
    assert nb.commit(3, 1.005, 1.015) == []  # 整段都在已发的里面
    assert nb.commit(4, 1.005, 1.015) == [(1.005, 1.015)]  # 别的阀不相干
    assert nb.commit(3, 1.010, 1.030) == [(1.010, 1.030)]  # 接管并且关得更晚：照发
    # 先发了一条短的 [2.010, 2.014]，再来一条把它包在中间的：到 2.010 为止，等它关了再补
    assert nb.commit(7, 2.010, 2.014) == [(2.010, 2.014)]
    got = nb.commit(7, 2.000, 2.030)
    assert got == [(2.000, 2.010), (pytest.approx(2.014 + PIECE_GAP_S), 2.030)]
    # 已发的那条在中途开、关得更晚：只发前面那一段
    assert nb.commit(8, 3.010, 3.040) == [(3.010, 3.040)]
    assert nb.commit(8, 3.000, 3.020) == [(3.000, 3.010)]
    # 过期的已发指令不再记
    nb.begin(100, [], t_floor=5.0)
    assert nb.commit(3, 1.005, 1.015) == [(1.005, 1.015)]


def test_line_numbers_going_back_start_over():
    nb, v = NeighborPlanner(), _v()
    nb.begin(5000, [], t_floor=0.0)
    nb.add_good([(5, 4000, 4100)])
    nb.track(5, 4500, 4600, 1.0)
    nb.finish(_lt, v)
    nb.begin(256, [], t_floor=0.0)  # 重新开流
    assert nb.finish(_lt, v) == []
    ((_, t_open, _),) = nb.windows([(5, 100, 200)], _lt, v)
    assert t_open == pytest.approx(_lt(100) + 0.060 - 0.012)


def test_settings_are_checked():
    with pytest.raises(ValueError, match="neighbor_lead_min"):
        ValveParams(neighbor_lead_min=13)
    with pytest.raises(ValueError, match="neighbor_lag_min"):
        ValveParams(neighbor_lag_min=11)
    with pytest.raises(ValueError, match="neighbor_min_blow"):
        ValveParams(neighbor_min_blow=50, max_blow=40)
    assert ValveParams().neighbor is False


# ---------------------------------------------------------------- 接进分选


class _ColorClf:
    """红的判 C（要吹），绿的判 A（好料）。"""

    backend = "fake"
    image_size = 32
    classes = CLASSES

    def predict(self, batch: np.ndarray):
        probs = np.full((batch.shape[0], 3), 0.05, np.float32)
        for i, q in enumerate(batch):
            red = float((q[0] * 0.229 + 0.485).mean()) > float((q[1] * 0.224 + 0.456).mean())
            probs[i, 2 if red else 0] = 0.9
        return probs, list(CLASSES)


def _scene(stones: list[tuple[int, int, int, int, tuple[int, int, int]]], lines: int) -> np.ndarray:
    img = np.empty((lines, W, 3), np.uint8)
    img[:] = BLUE
    for x0, y0, w, h, color in stones:
        cv2.rectangle(img, (x0, y0), (x0 + w - 1, y0 + h - 1), color, -1)
    return img


def _spans(items) -> dict[int, list[tuple[float, float]]]:
    out: dict[int, list[tuple[float, float]]] = {}
    for _, it in items:
        for z in range(it.nozzle_first, it.nozzle_last + 1):
            out.setdefault(z, []).append((it.t_open, it.t_open + it.duration))
    return {z: sorted(v) for z, v in out.items()}


def _play(stones, v: ValveParams, lazy: bool, lines: int = CHUNK * 14):
    sink, items, blown, decisions = _run(_scene(stones, lines), v, clf=_ColorClf(), lazy=lazy)
    return sink, _spans(items), blown, decisions


@pytest.fixture(params=[False, True], ids=["full", "lazy"])
def lazy(request) -> bool:
    return bool(request.param)


@pytest.mark.parametrize("early_ms", [0.0, 8.0])
def test_lone_stone_is_blown_wide_in_two_steps(lazy, early_ms):
    """一颗孤零零的要吹的矿石：提前 12 ms 开，先发一段，后面看清了补到滞后 10 ms。"""
    stone = (320, 500, 64, 240, RED)  # 喷头 21~24
    v = _v(early_ms=early_ms)
    sink, spans, blown, _ = _play([stone], v, lazy)
    assert blown == 1 and sorted(spans) == [21, 22, 23, 24]
    assert sink.neighbor_extended >= 1
    want_open, want_close = _t(500) + 0.060 - 0.012, _t(739) + 0.060 + 0.010
    for got in spans.values():
        assert len(got) >= 2, "后面那一段是补发的"
        assert got[0][0] == pytest.approx(want_open, abs=5e-4)
        assert want_close - 0.0035 <= got[-1][1] <= want_close + 5e-4
        for (_, c0), (o1, _) in itertools.pairwise(got):
            assert 0 < o1 - c0 <= 0.0011, "同一个喷头的几段不重叠，中间最多断 1 ms"
    # 对照：开关关着时就是提前 6、滞后 5，一条发完
    off, plain, _, _ = _play([stone], v.model_copy(update={"neighbor": False, "early_ms": 0}), lazy)
    assert off.neighbor_extended == 0
    assert plain[21] == [
        (pytest.approx(_t(500) + 0.054, abs=5e-4), pytest.approx(_t(739) + 0.065, abs=5e-4))
    ]


@pytest.mark.parametrize("early_ms", [0.0, 8.0])
def test_good_stone_right_behind_is_spared(lazy, early_ms):
    """要吹的后面 4 ms 紧跟一颗好料：关阀只滞后 2 ms，不补；开关关着时滞后 5 ms 会吹到好料头上。"""
    gap = round(4 * MS)
    bad = (320, 500, 64, 240, RED)
    good = (320, 740 + gap, 64, 240, GREEN)
    _, spans, blown, decisions = _play([bad, good], _v(early_ms=early_ms), lazy)
    assert blown == 1 and len(decisions) == 2
    good_head = _t(740 + gap) + 0.060
    for z in (21, 22, 23, 24):
        assert spans[z][-1][1] == pytest.approx(_t(739) + 0.062, abs=5e-4)
        assert spans[z][-1][1] <= good_head - 0.0015
        assert spans[z][0][0] == pytest.approx(_t(500) + 0.048, abs=5e-4)  # 前面空着，照样提前 12
    _, plain, _, _ = _play([bad, good], _v(neighbor=False), lazy)
    assert plain[21][-1][1] > good_head


def test_good_stone_ahead_narrows_the_lead(lazy):
    """前面 6 ms 处有好料：只提前 3 ms（6 − 3）；隔着别的喷头的好料不管。"""
    gap = round(6 * MS)
    good = (320, 300, 64, 200, GREEN)  # 喷头 21~24
    far = (640, 300, 64, 200, GREEN)  # 喷头 41~44
    bad = (320, 500 + gap, 128, 240, RED)  # 喷头 21~28，其中 25~28 前面空着
    _, spans, blown, _ = _play([good, far, bad], _v(), lazy)
    assert blown == 1
    head = _t(500 + gap) + 0.060
    for z in (21, 22, 23, 24):
        assert spans[z][0][0] == pytest.approx(head - 0.003, abs=5e-4)
    for z in (25, 26, 27, 28):
        assert spans[z][0][0] == pytest.approx(head - 0.012, abs=5e-4)
    assert not set(spans) & {41, 42, 43, 44}


def test_everything_blown_leaves_no_gap_and_nothing_is_cut_short(lazy):
    """全是要吹的、一颗接一颗：每颗从头前 3 ms 到尾后 2 ms 之间阀一直开着（后开的指令接管也不会早关）。"""
    stones = [(320, 300 + k * 300, 64, 240, RED) for k in range(4)]  # 两颗之间隔 60 行 ≈ 2.8 ms
    _, spans, blown, _ = _play(stones, _v(), lazy)
    assert blown == 4
    for z in (21, 22, 23, 24):
        # 按阀板的做法算实际打开的时间：到点接管，吹满自己的时长
        segs = sorted(spans[z])
        air: list[tuple[float, float]] = []
        for i, (o, c) in enumerate(segs):
            end = c if i == len(segs) - 1 else min(c, max(segs[i + 1][0], o))
            if end > o:
                air.append((o, end))
        for _, y0, _, h, _ in stones:
            lo, hi = _t(y0) + 0.060 - 0.003, _t(y0 + h - 1) + 0.060 + 0.002
            covered = sum(max(0.0, min(b, hi) - max(a, lo)) for a, b in air)
            assert covered >= (hi - lo) - 0.0012, "中间最多断 1 ms"


def test_switch_needs_shape_blowing_and_no_fixed_duration(lazy):
    """没开按形状吹、或设了维持吹气时长时，开关不起作用。"""
    stones = [(320, 500, 64, 240, RED), (320, 740 + 90, 64, 240, GREEN)]
    for extra in ({"by_shape": False}, {"fixed_blow": 12.0}):
        on = _play(stones, _v(**extra), lazy)
        off = _play(stones, _v(neighbor=False, **extra), lazy)
        assert on[1] == off[1] and on[0].neighbor_extended == 0


def test_size_out_of_range_stone_is_not_protected(lazy):
    """粒度不在范围里的（该吹但不值得吹）不算好料：前面的照样滞后到最宽；换成好料就收窄。"""
    gap = round(4 * MS)
    big = (320, 500, 64, 240, RED)
    for color, lag in ((RED, 0.010), (GREEN, 0.002)):
        scene = _scene([big, (320, 740 + gap, 64, 60, color)], CHUNK * 14)
        _, items, blown, decisions = _run(scene, _v(), clf=_ColorClf(), lazy=lazy, size_min=15)
        assert blown == 1 and len(decisions) == 2
        reasons = sorted(d.reason for d in decisions)
        assert reasons == (
            ["blow", "size_out_of_range"] if color == RED else ["blow", "class_not_selected"]
        )
        spans = _spans(items)
        assert spans[21][-1][1] == pytest.approx(_t(739) + 0.060 + lag, abs=6e-4)
