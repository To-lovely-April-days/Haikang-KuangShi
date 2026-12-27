"""吹气决策（docs/01 §4.2、§9 blow 分组）：分类概率 → ``Decision``，再映射为下位机 ``EjectItem``。

规则（``decide``）：每颗矿石有一个 **分数** ``score`` = 模型给"要吹的类别"（``blow.classes``）的概率之和
（0~1，"像要吹的类别的程度"）；**吹气** 当且仅当

1. 颗粒未被截断（``particle.truncated`` 为真时半颗矿石的颜色/粒度都不可信，默认不吹，
   可用 ``blow_truncated=True`` 放开）；
2. ``score ≥ blow.min_confidence / 255``（一个要吹的类别都没选、或选的类别模型里没有 → 不吹）；
3. ``blow.size_min ≤ size_norm ≤ blow.size_max``，其中

   ``size_norm = round(255 · sqrt(min(area, max_area_px) / max_area_px))``

   用面积的平方根（≈ 等效直径）而不是面积本身做归一化，使 HMI 调整页 0~255 的"粒度"滑块与
   颗粒的线尺度近似线性对应（面积是尺度的平方，直接按面积映射时滑块前半段几乎全是小颗粒）。
   ``max_area_px`` 取采集设置的 ``capture.max_area_px``。**滑块的确切含义待客户确认**（docs/01 §11 #5）。

不要求 top-1 就是要吹的类别：模型说"六成像好料、四成像 B"的矿石，门槛调到 102（40%）以下就会吹。
只选了一个要吹的类别、模型一共两类时，门槛 ≥ 128 的结果与"top-1 是它且置信度够"完全相同；门槛低于 128
才是新放开的范围，门槛为 0 = 粒度范围内的全吹。

``cls`` / ``conf`` 仍是 top-1 类别与置信度（统计、显示用），所以会有"``cls`` 不在 ``blow.classes`` 里却吹了"的
矿石——它的 ``score`` 过了门槛。

``reason`` 取值：``blow / class_not_selected / low_confidence / size_out_of_range / truncated / no_classifier``。
分数不够时：top-1 是要吹的类别 → ``low_confidence``，否则 → ``class_not_selected``。
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from oresorter.log import get_logger
from oresorter.mcu.link import EjectItem
from oresorter.vision.segment import ensure_crop

if TYPE_CHECKING:
    from oresorter.camera.base import Frame
    from oresorter.config import BlowParams, ValveParams
    from oresorter.vision.nozzle import NozzleMap
    from oresorter.vision.segment import Particle

log = get_logger(__name__)

REASON_BLOW = "blow"
REASON_CLASS_NOT_SELECTED = "class_not_selected"
REASON_LOW_CONFIDENCE = "low_confidence"
REASON_SIZE_OUT_OF_RANGE = "size_out_of_range"
REASON_TRUNCATED = "truncated"
REASON_NO_CLASSIFIER = "no_classifier"
REASON_EARLY = "early"
"""抢先吹（``valve.early_ms``）：整颗过完之前已按前半段判为吹并下发，整颗的判断不再改变它。"""
REASONS: tuple[str, ...] = (
    REASON_BLOW,
    REASON_CLASS_NOT_SELECTED,
    REASON_LOW_CONFIDENCE,
    REASON_SIZE_OUT_OF_RANGE,
    REASON_TRUNCATED,
    REASON_NO_CLASSIFIER,
)

SIZE_SCALE = 255
"""粒度滑块满刻度。"""


@dataclass(slots=True)
class Decision:
    """一颗矿石的决策结果。``cls`` / ``conf`` 为 top-1 类别与置信度（无分类器时为 ``""`` / 0）。"""

    blow: bool
    cls: str
    conf: float
    reason: str
    score: float = 0.0
    """要吹的类别的概率之和（0~1）；吹不吹看它够不够门槛。没有分类器时为 0。"""

    @classmethod
    def no_classifier(cls) -> Decision:
        """未部署分类器时的占位决策：不吹。"""
        return cls(blow=False, cls="", conf=0.0, reason=REASON_NO_CLASSIFIER)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["conf"] = round(float(self.conf), 4)
        d["score"] = round(float(self.score), 4)
        return d


def size_norm(area: int, max_area_px: int) -> int:
    """面积 → 0~255 粒度刻度：``round(255 · sqrt(min(area, max) / max))``。

    Raises:
        ValueError: ``max_area_px ≤ 0`` 或 ``area < 0``。
    """
    if max_area_px <= 0:
        raise ValueError(f"max_area_px 必须 > 0，得到 {max_area_px}")
    if area < 0:
        raise ValueError(f"area 不能为负，得到 {area}")
    ratio = min(int(area), int(max_area_px)) / float(max_area_px)
    return round(SIZE_SCALE * math.sqrt(ratio))


def confidence_threshold(blow: BlowParams) -> float:
    """``min_confidence``（0~255）→ 概率阈值（0~1）。"""
    return float(blow.min_confidence) / 255.0


def score_bin(score: float) -> int:
    """分数（0~1）→ 0~255 的整数刻度：最大的 ``t`` 使 ``t / 255 ≤ score``。

    与门槛的比较完全一致：``score ≥ min_confidence / 255`` 当且仅当 ``score_bin(score) ≥ min_confidence``。
    画分数分布、数"按这个门槛会吹几颗"都用它，免得和实际吹的差一两颗。
    """
    t = int(float(score) * SIZE_SCALE)
    t = max(0, min(SIZE_SCALE, t))
    if t < SIZE_SCALE and (t + 1) / float(SIZE_SCALE) <= score:
        t += 1
    elif t > 0 and t / float(SIZE_SCALE) > score:
        t -= 1
    return t


def _top1(probs: np.ndarray, classes: Sequence[str]) -> tuple[int, float]:
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    if len(classes) == 0:
        raise ValueError("classes 不能为空")
    if p.shape[0] != len(classes):
        raise ValueError(f"probs 长度 {p.shape[0]} 与 classes 数量 {len(classes)} 不一致")
    idx = int(np.argmax(p))
    return idx, float(p[idx])


def blow_score(
    probs: np.ndarray, classes: Sequence[str], blow_classes: Sequence[str]
) -> float | None:
    """要吹的类别的概率之和（0~1）；``blow_classes`` 里没有一个是模型认识的类别时返回 ``None``。"""
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    wanted = set(blow_classes)
    picked = [i for i, c in enumerate(classes) if c in wanted]
    if not picked:
        return None
    if len(picked) == 1:
        return float(p[picked[0]])  # 单个类别不做求和，保持与模型输出逐位相同
    return min(1.0, float(p[picked].sum(dtype=np.float64)))


def decide(
    particle: Particle,
    probs: np.ndarray,
    classes: Sequence[str],
    blow: BlowParams,
    *,
    max_area_px: int,
    blow_truncated: bool = False,
) -> Decision:
    """单颗决策（规则见模块 docstring）。

    Args:
        particle: 分割得到的颗粒。
        probs: ``(C,)`` 概率。
        classes: 长度 C 的类别名（模型输出顺序）。
        blow: 吹气参数（要吹的类别、分数门槛、粒度范围）。
        max_area_px: 粒度归一化的面积上限（``capture.max_area_px``）。
        blow_truncated: 截断颗粒是否允许吹（默认不吹）。

    Raises:
        ValueError: 形状不符或 ``max_area_px ≤ 0``。
    """
    idx, conf = _top1(probs, classes)
    cls = str(classes[idx])
    found = blow_score(probs, classes, blow.classes)
    score = 0.0 if found is None else found
    if particle.truncated and not blow_truncated:
        return Decision(False, cls, conf, REASON_TRUNCATED, score)
    if found is None:
        return Decision(False, cls, conf, REASON_CLASS_NOT_SELECTED, score)
    if score < confidence_threshold(blow):
        reason = REASON_LOW_CONFIDENCE if cls in blow.classes else REASON_CLASS_NOT_SELECTED
        return Decision(False, cls, conf, reason, score)
    s = size_norm(particle.area, max_area_px)
    if not (int(blow.size_min) <= s <= int(blow.size_max)):
        return Decision(False, cls, conf, REASON_SIZE_OUT_OF_RANGE, score)
    return Decision(True, cls, conf, REASON_BLOW, score)


def decide_batch(
    particles: Sequence[Particle],
    probs: np.ndarray,
    classes: Sequence[str],
    blow: BlowParams,
    *,
    max_area_px: int,
    blow_truncated: bool = False,
) -> list[Decision]:
    """批量决策：``probs`` 为 ``(N, C)``，``N == len(particles)``。空输入返回空列表。"""
    n = len(particles)
    p = np.asarray(probs, dtype=np.float32)
    if n == 0:
        return []
    if p.ndim != 2 or p.shape[0] != n:
        raise ValueError(f"probs 形状应为 ({n}, C)，得到 {p.shape}")
    if p.shape[1] != len(classes):
        raise ValueError(f"probs 列数 {p.shape[1]} 与 classes 数量 {len(classes)} 不一致")
    return [
        decide(
            particle,
            p[i],
            classes,
            blow,
            max_area_px=max_area_px,
            blow_truncated=blow_truncated,
        )
        for i, particle in enumerate(particles)
    ]


LINE_CLOCK_WINDOW = 64
"""行时钟：用最近多少块估计"行号 → 时刻"。"""

LINE_CLOCK_MIN_SPAN_S = 0.2
"""行时钟：窗口跨度不到这么长时，行频用标称值（两块之间的时间差太短，估不准）。"""


class LineClock:
    """全局行号 → 主机时刻（``time.monotonic()`` 秒）。

    每块图只有一个时间戳 ``frame.ts``（收到整块的时刻），块内各行的时刻要按行频反推：
    ``t(line) = base + line / rate``。

    取图回调被调度得晚只会让 ``ts`` 偏大，不会偏小，所以真实的"行号—时刻"直线贴着窗口内各点的
    **下沿**：取各点下凸包上跨过窗口中点的那条边，斜率给出 ``rate``，截距给出 ``base``，晚到的块不参与。
    不能用首尾两块直接相除：首块晚到几毫秒就会把行频算高，外推到最新一行时几乎原样变成"提前几毫秒开阀"。

    不直接用配置里的行频，是因为相机实际行频可能和设定值不同（曝光过长时相机会自己降行频）；
    窗口太短时退回标称值，``base`` 取各块 ``ts − line_end / rate`` 的最小值。

    ``frame.ts`` 里固定的一段延迟（相机出图、网络传输）没法从这里知道，它被并进现场标定的
    ``valve.delay`` 里。行号不连续（重新开流）时自动重来。
    """

    def __init__(self, nominal_rate_hz: float, window: int = LINE_CLOCK_WINDOW):
        self.nominal_rate = max(1.0, float(nominal_rate_hz))
        self._frames: deque[tuple[int, float]] = deque(maxlen=int(window))  # (line_end, ts)
        self._rate = self.nominal_rate
        self._base: float | None = None

    @property
    def rate(self) -> float:
        """当前采用的行频（Hz）。"""
        return self._rate

    @property
    def ready(self) -> bool:
        return self._base is not None

    def reset(self) -> None:
        self._frames.clear()
        self._rate = self.nominal_rate
        self._base = None

    def update(self, frame: Frame) -> None:
        line_end, ts = int(frame.line_end), float(frame.ts)
        if self._frames and (line_end <= self._frames[-1][0] or ts < self._frames[-1][1]):
            self.reset()  # 行号或时间倒退：重新开流了
        self._frames.append((line_end, ts))
        l0, t0 = self._frames[0]
        span = ts - t0
        if span >= LINE_CLOCK_MIN_SPAN_S and line_end > l0:
            (xa, ta), (xb, tb) = self._lower_edge()
            if tb > ta:
                self._rate = (xb - xa) / (tb - ta)
                self._base = ta - xa / self._rate
                return
        self._rate = self.nominal_rate
        self._base = min(t - le / self._rate for le, t in self._frames)

    def _lower_edge(self) -> tuple[tuple[int, float], tuple[int, float]]:
        """窗口内各点 ``(行号, 时刻)`` 的下凸包上，跨过行号中点的那条边。至少要有两块。"""
        hull: list[tuple[int, float]] = []
        for x, t in self._frames:  # 行号严格递增，直接单调链
            while len(hull) >= 2:
                (x1, t1), (x2, t2) = hull[-2], hull[-1]
                if (t2 - t1) * (x - x1) < (t - t1) * (x2 - x1):
                    break
                hull.pop()
            hull.append((x, t))
        mid = (self._frames[0][0] + self._frames[-1][0]) / 2.0
        k = next(i for i in range(1, len(hull)) if hull[i][0] >= mid)
        return hull[k - 1], hull[k]

    def time_of(self, line: int) -> float:
        """行 ``line`` 扫描完成的时刻。

        Raises:
            RuntimeError: 还没有收到过任何一块。
        """
        if self._base is None:
            raise RuntimeError("行时钟尚未初始化")
        return self._base + (int(line) + 1) / self._rate


def blow_window(t_head: float, t_tail: float, valve: ValveParams) -> tuple[float, float]:
    """一颗矿石的开阀时刻与时长（秒），见 docs/04 v0.2 §6.3。

    ``t_open = T_head + delay − lead``，``t_close = T_tail + delay + lag``，
    时长不短于 ``min_blow``、不长于 ``max_blow``。
    ``fixed_blow > 0`` 时不看尾部：``t_close = t_open + fixed_blow``，每颗吹一样久。
    """
    delay = valve.delay / 1000.0
    t_open = t_head + delay - valve.lead / 1000.0
    if valve.fixed_blow > 0:
        return t_open, min(valve.fixed_blow, valve.max_blow) / 1000.0
    t_close = t_tail + delay + valve.lag / 1000.0
    duration = min(max(t_close - t_open, valve.min_blow / 1000.0), valve.max_blow / 1000.0)
    return t_open, duration


SHAPE_MIN_COVER = 0.25
"""按形状吹：矿石在一个喷头的像素范围里占的列数不到这个比例，这个喷头就不开（只沾到一点边）。"""
SHAPE_MERGE_S = 0.001
"""按形状吹：相邻喷头的开、关时刻都差不到这么多就合成一条指令。"""

ShapeWindow = tuple[int, float, float]
"""``(全局喷头号, 开阀时刻, 关阀时刻)``，主机时钟，秒。"""


Strip = tuple[int, float, int, int]
"""``(本机喷头号, 占的比例, 第一行全局行号, 最后一行全局行号)``：矿石经过一个喷头的那一段。"""


def shape_strips(
    p: Particle, nozzle_map: NozzleMap, *, offset_x: int, head_line: int
) -> list[Strip]:
    """把矿石的掩码按喷头的像素范围竖着切成条：每个沾到的喷头一条，按喷头号升序。

    ``head_line`` 是 bbox 顶行的全局行号。完全落在起始/结束像素之外时返回空列表。
    """
    ensure_crop(p)
    off = int(offset_x)
    x, _, w, h = p.bbox
    span = nozzle_map.span(x + off, x + w - 1 + off, 0)
    if span is None:
        return []
    alpha = p.crop_rgba[:, :, 3]
    m = (alpha.shape[0] - h) // 2
    mask = alpha[m : m + h, m : m + w] > 0
    found: list[Strip] = []
    for z in range(span[0], span[1] + 1):
        pa, pb = nozzle_map.range_of(z)
        a, b = max(pa - off - x, 0), min(pb - off - x, w - 1)
        if b < a:
            continue
        strip = mask[:, a : b + 1]
        rows = np.flatnonzero(strip.any(axis=1))
        if rows.size == 0:
            continue
        cover = float(strip.any(axis=0).sum()) / (pb - pa + 1)
        found.append((z, cover, int(head_line) + int(rows[0]), int(head_line) + int(rows[-1])))
    return found


def kept_strips(found: Sequence[Strip]) -> list[Strip]:
    """要开的喷头：占的列数不到 ``SHAPE_MIN_COVER`` 的不开，至少留占得最多的那一个。"""
    if not found:
        return []
    return [f for f in found if f[1] >= SHAPE_MIN_COVER] or [max(found, key=lambda f: f[1])]


def shape_windows(
    p: Particle,
    nozzle_map: NozzleMap,
    *,
    offset_x: int,
    head_line: int,
    line_time: Callable[[int], float],
    valve: ValveParams,
    expand: int = 0,
) -> list[ShapeWindow]:
    """按形状吹：矿石占到的每个喷头各自的开、关时刻，按喷头号升序。

    把矿石的掩码按喷头的像素范围竖着切成条（:func:`shape_strips`），每一条里矿石的第一行、最后一行
    就是它经过这个喷头的头和尾，再由 :func:`blow_window` 换成时刻。这样斜着的、不规则的矿石不会让
    边上的喷头从头吹到尾。占的列数不到喷头宽度 ``SHAPE_MIN_COVER`` 的喷头不开（至少留占得最多的那一个）；
    ``expand`` 向两侧多开的喷头沿用最外侧那个喷头的时刻。``head_line`` 是 bbox 顶行的全局行号。
    完全落在起始/结束像素之外时返回空列表。
    """
    kept = kept_strips(shape_strips(p, nozzle_map, offset_x=offset_x, head_line=head_line))
    if not kept:
        return []
    out: dict[int, tuple[float, float]] = {}
    for z, _, l0, l1 in kept:
        t_open, dur = blow_window(line_time(l0), line_time(l1), valve)
        out[z] = (t_open, t_open + dur)
    lo, hi = min(out), max(out)
    for e in range(1, int(expand) + 1):
        if lo - e >= 1:
            out[lo - e] = out[lo]
        if hi + e <= nozzle_map.n:
            out[hi + e] = out[hi]
    return [(nozzle_map.to_global(z), *out[z]) for z in sorted(out)]


def windows_to_items(wins: Sequence[ShapeWindow], tol: float = SHAPE_MERGE_S) -> list[EjectItem]:
    """逐喷头的时间窗 → 喷阀条目：相邻喷头的开、关时刻与这一组第一个都差不到 ``tol`` 的合成一条（取并集）。"""
    items: list[EjectItem] = []
    group: list[ShapeWindow] = []

    def flush() -> None:
        if group:
            t_open = min(g[1] for g in group)
            t_close = max(g[2] for g in group)
            items.append(EjectItem(t_open, t_close - t_open, group[0][0], group[-1][0]))
            group.clear()

    for win in sorted(wins):
        if group and (
            win[0] != group[-1][0] + 1
            or abs(win[1] - group[0][1]) > tol
            or abs(win[2] - group[0][2]) > tol
        ):
            flush()
        group.append(win)
    flush()
    return items


def eject_items_counted(
    particles: Sequence[Particle],
    decisions: Sequence[Decision],
    nozzle_map: NozzleMap,
    *,
    offset_x: int,
    line_time: Callable[[int], float],
    valve: ValveParams,
    expand: int = 0,
) -> tuple[list[EjectItem], int]:
    """``blow=True`` 的颗粒 → ``EjectItem`` 列表，并返回被跳过的数量。

    颗粒 ``x_range`` 是 **图像列号**，加上相机 ``offset_x`` 才是传感器坐标（喷头映射的坐标系）。
    头部行号 = ``trailing_line − 高度 + 1``；``line_time`` 把行号换成主机时刻（``LineClock.time_of``），
    再由 :func:`blow_window` 得到开阀时刻与时长——从头部到达喷嘴吹到尾部离开。
    ``valve.by_shape`` 时改为逐喷头计算（:func:`shape_windows`），一颗矿石可能对应几条。
    跳过：``nozzle_map.global_span`` 为 ``None``（颗粒完全落在起始/结束像素之外）、
    ``trailing_line < 0``（拼接器未填写全局行号，无法定时）。

    Raises:
        ValueError: ``particles`` 与 ``decisions`` 长度不一致。
    """
    if len(particles) != len(decisions):
        raise ValueError(f"particles({len(particles)}) 与 decisions({len(decisions)}) 长度不一致")
    items: list[EjectItem] = []
    skipped = 0
    off = int(offset_x)
    for p, d in zip(particles, decisions, strict=True):
        if not d.blow:
            continue
        if p.trailing_line < 0:
            skipped += 1
            log.debug("颗粒无全局行号，跳过喷阀", extra={"bbox": list(p.bbox)})
            continue
        x0, x1 = p.x_range
        span = nozzle_map.global_span(x0 + off, x1 + off, expand)
        if span is None:
            skipped += 1
            log.debug(
                "颗粒不在喷头映射有效区内，跳过",
                extra={"x_range": [x0 + off, x1 + off], "trailing_line": p.trailing_line},
            )
            continue
        tail = int(p.trailing_line)
        head = tail - int(p.bbox[3]) + 1
        if valve.by_shape:
            items += windows_to_items(
                shape_windows(
                    p,
                    nozzle_map,
                    offset_x=off,
                    head_line=head,
                    line_time=line_time,
                    valve=valve,
                    expand=expand,
                )
            )
            continue
        t_open, duration = blow_window(line_time(head), line_time(tail), valve)
        items.append(
            EjectItem(
                t_open=t_open,
                duration=duration,
                nozzle_first=int(span[0]),
                nozzle_last=int(span[1]),
            )
        )
    return items, skipped


def eject_items(
    particles: Sequence[Particle],
    decisions: Sequence[Decision],
    nozzle_map: NozzleMap,
    *,
    offset_x: int,
    line_time: Callable[[int], float],
    valve: ValveParams,
    expand: int = 0,
) -> list[EjectItem]:
    """同 :func:`eject_items_counted`，只返回 ``EjectItem`` 列表。"""
    items, _ = eject_items_counted(
        particles,
        decisions,
        nozzle_map,
        offset_x=offset_x,
        line_time=line_time,
        valve=valve,
        expand=expand,
    )
    return items
