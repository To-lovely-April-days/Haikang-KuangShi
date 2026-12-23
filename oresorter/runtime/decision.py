"""吹气决策（docs/01 §4.2、§9 blow 分组）：分类概率 → ``Decision``，再映射为下位机 ``EjectItem``。

规则（``decide``）：取 top-1 类别与置信度；**吹气** 当且仅当

1. 颗粒未被截断（``particle.truncated`` 为真时半颗矿石的颜色/粒度都不可信，默认不吹，
   可用 ``blow_truncated=True`` 放开）；
2. ``cls ∈ blow.classes``；
3. ``conf ≥ blow.min_confidence / 255``；
4. ``blow.size_min ≤ size_norm ≤ blow.size_max``，其中

   ``size_norm = round(255 · sqrt(min(area, max_area_px) / max_area_px))``

   用面积的平方根（≈ 等效直径）而不是面积本身做归一化，使 HMI 调整页 0~255 的"粒度"滑块与
   颗粒的线尺度近似线性对应（面积是尺度的平方，直接按面积映射时滑块前半段几乎全是小颗粒）。
   ``max_area_px`` 取采集设置的 ``capture.max_area_px``。**滑块的确切含义待客户确认**（docs/01 §11 #5）。

``reason`` 取值：``blow / class_not_selected / low_confidence / size_out_of_range / truncated / no_classifier``。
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

    @classmethod
    def no_classifier(cls) -> Decision:
        """未部署分类器时的占位决策：不吹。"""
        return cls(blow=False, cls="", conf=0.0, reason=REASON_NO_CLASSIFIER)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["conf"] = round(float(self.conf), 4)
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


def _top1(probs: np.ndarray, classes: Sequence[str]) -> tuple[int, float]:
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    if len(classes) == 0:
        raise ValueError("classes 不能为空")
    if p.shape[0] != len(classes):
        raise ValueError(f"probs 长度 {p.shape[0]} 与 classes 数量 {len(classes)} 不一致")
    idx = int(np.argmax(p))
    return idx, float(p[idx])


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
        blow: 吹气参数（类别集合、置信度阈值、粒度范围）。
        max_area_px: 粒度归一化的面积上限（``capture.max_area_px``）。
        blow_truncated: 截断颗粒是否允许吹（默认不吹）。

    Raises:
        ValueError: 形状不符或 ``max_area_px ≤ 0``。
    """
    idx, conf = _top1(probs, classes)
    cls = str(classes[idx])
    if particle.truncated and not blow_truncated:
        return Decision(False, cls, conf, REASON_TRUNCATED)
    if cls not in blow.classes:
        return Decision(False, cls, conf, REASON_CLASS_NOT_SELECTED)
    if conf < confidence_threshold(blow):
        return Decision(False, cls, conf, REASON_LOW_CONFIDENCE)
    s = size_norm(particle.area, max_area_px)
    if not (int(blow.size_min) <= s <= int(blow.size_max)):
        return Decision(False, cls, conf, REASON_SIZE_OUT_OF_RANGE)
    return Decision(True, cls, conf, REASON_BLOW)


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
    """
    delay = valve.delay / 1000.0
    t_open = t_head + delay - valve.lead / 1000.0
    t_close = t_tail + delay + valve.lag / 1000.0
    duration = min(max(t_close - t_open, valve.min_blow / 1000.0), valve.max_blow / 1000.0)
    return t_open, duration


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
