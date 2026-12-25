"""看邻居定宽窄（``valve.neighbor``，须同时打开按形状吹）：一颗要吹的矿石，开阀提前多少、关阀滞后多少，
看它在这个喷头上前后有没有好料——

* 前面 / 后面空着：提前、滞后放宽（最多 ``neighbor_lead_max`` / ``neighbor_lag_max``），矿石到得比预计
  早几毫秒、晚几毫秒也吹得到；
* 前面 / 后面有好料：只吹到离好料 ``neighbor_guard`` 的地方为止，最窄收到 ``neighbor_lead_min`` /
  ``neighbor_lag_min``；好料和它在这个喷头上并排时两边都按最窄；
* 一条不短于 ``neighbor_min_blow``。

"好料"指判了不吹的矿石（类别没选中、置信度不够、被截断）；粒度不在范围内的是"该吹但不值得吹"的，
被气带到也无妨，不算。

难处在后面那一侧：一颗矿石过完相机时，它后面只看到了这一块图的底边为止，再往后有没有好料还不知道；
还没过完相机的矿石也还没判断。阀板收到的指令不能撤回，所以分两步：

1. 先按已经看清的范围发（没看到的、没判断的一律当好料让着）；
2. 后面几块图到了、看得更远了，再把能放宽的那一段补发（:meth:`NeighborPlanner.finish`），
   直到后面看清为止。

同一个阀上，后开的指令到点会接管前一条并吹满自己的时长（阀板固件的行为）。接管的那条如果关得更早，
前一条就被提前关掉了，所以每条指令发出前都对照这个阀已发的指令（:meth:`NeighborPlanner.commit`）：
已经被盖住的不发，会被接管的在接管之后把剩下的补上。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from oresorter.runtime.decision import kept_strips, shape_strips

if TYPE_CHECKING:
    from oresorter.config import ValveParams
    from oresorter.vision.nozzle import NozzleMap
    from oresorter.vision.segment import Particle

NEIGHBOR_KEEP_LINES = 8192
"""好料的位置记到它离开这么多行之后。"""
NEIGHBOR_KEEP_S = 1.0
"""已发指令记到关阀这么久之后。"""
PIECE_GAP_S = 0.001
"""补发的一段比前一段的关阀时刻晚这么久开阀（同 ``pipeline.EARLY_EXTEND_GAP_S``：1 ms 的间隙电磁阀来不及动作）。"""
PIECE_MIN_S = 0.002
"""短于它的一段不发。"""

Lane = tuple[int, int, int]
"""``(本机喷头号, 第一行全局行号, 最后一行全局行号)``：矿石经过一个喷头的那一段。"""
Unknown = tuple[int, int, int, int]
"""``(本机喷头号起, 本机喷头号止, 头部全局行号, 标识)``：还没过完相机、还没有定论的矿石，从头部起往后都算它的。"""
LaneWindow = tuple[int, float, float]
"""``(本机喷头号, 开阀时刻, 关阀时刻)``，主机时钟，秒。"""


def blow_lanes(
    p: Particle, nozzle_map: NozzleMap, *, offset_x: int, head_line: int, expand: int = 0
) -> list[Lane]:
    """要吹的矿石开哪些喷头、各自从哪行到哪行（同按形状吹：只沾到一点边的不开，``expand`` 沿用最外侧的行）。"""
    kept = kept_strips(shape_strips(p, nozzle_map, offset_x=offset_x, head_line=head_line))
    if not kept:
        return []
    out = {z: (l0, l1) for z, _, l0, l1 in kept}
    lo, hi = min(out), max(out)
    for e in range(1, int(expand) + 1):
        if lo - e >= 1:
            out[lo - e] = out[lo]
        if hi + e <= nozzle_map.n:
            out[hi + e] = out[hi]
    return [(z, *out[z]) for z in sorted(out)]


def good_lanes(p: Particle, nozzle_map: NozzleMap, *, offset_x: int, head_line: int) -> list[Lane]:
    """好料占到的每个喷头（沾到一点边的也算），各自从哪行到哪行。"""
    return [
        (z, l0, l1)
        for z, _, l0, l1 in shape_strips(p, nozzle_map, offset_x=offset_x, head_line=head_line)
    ]


@dataclass(slots=True)
class _Tail:
    """一条已经发出、后面那一侧可能还能放宽的指令。"""

    z: int
    first: int
    last: int
    close: float
    """已经发到什么时刻关阀。"""


class NeighborPlanner:
    """一台相机的"看邻居定宽窄"排程。只在处理线程里用，不加锁。

    每块图的调用顺序：:meth:`begin` → :meth:`add_good`（这一块判了不吹的）→ 要吹的逐颗
    :meth:`windows` + :meth:`commit`（整颗过完的再 :meth:`track`）→ :meth:`finish`。
    """

    def __init__(self) -> None:
        self._goods: dict[int, list[tuple[int, int]]] = {}
        self._unknown: list[Unknown] = []
        self._frontier = 0
        self._sent: dict[int, list[tuple[float, float]]] = {}
        self._tails: list[_Tail] = []
        self._new_tails: list[_Tail] = []
        self.extended = 0
        """累计补发了多少段。"""

    def reset(self) -> None:
        """忘掉好料位置、已发指令和待补的尾巴（重新开流、换喷头映射、开关关掉时）。计数不清。"""
        self._goods.clear()
        self._unknown = []
        self._frontier = 0
        self._sent.clear()
        self._tails = []
        self._new_tails = []

    @property
    def idle(self) -> bool:
        """没有任何记着的东西。"""
        return not (self._goods or self._sent or self._tails or self._new_tails or self._unknown)

    def begin(self, frontier: int, unknown: Iterable[Unknown], *, t_floor: float) -> None:
        """新的一块图：``frontier`` 是还没看到的第一行（块的末行 + 1），``unknown`` 是还没过完的矿石。

        ``t_floor`` 之前就关阀的已发指令不再记。行号倒退（重新开流）时全部重来。
        """
        frontier = int(frontier)
        if frontier < self._frontier:
            self.reset()
        self._frontier = frontier
        self._unknown = list(unknown)
        floor = frontier - NEIGHBOR_KEEP_LINES
        for z in list(self._goods):
            kept = [g for g in self._goods[z] if g[1] >= floor]
            if kept:
                self._goods[z] = kept
            else:
                del self._goods[z]
        for z in list(self._sent):
            live = [w for w in self._sent[z] if w[1] >= t_floor]
            if live:
                self._sent[z] = live
            else:
                del self._sent[z]

    def add_good(self, lanes: Iterable[Lane]) -> None:
        """记下一颗好料占的位置。"""
        for z, l0, l1 in lanes:
            self._goods.setdefault(int(z), []).append((int(l0), int(l1)))

    def _around(self, z: int, first: int, last: int, owner: int | None):
        """这个喷头上 ``[first, last]`` 前后的情况。

        返回 ``(并排的好料, 前面最近的好料末行, 后面最近的好料首行, 并排的没定论的, 后面没定论的首行)``，
        没有的为 None；"后面没定论的首行"至少有还没看到的第一行。
        """
        beside = False
        prev: int | None = None
        nxt: int | None = None
        for a, b in self._goods.get(z, ()):
            if b < first:
                prev = b if prev is None else max(prev, b)
            elif a > last:
                nxt = a if nxt is None else min(nxt, a)
            else:
                beside = True
        beside_unknown = False
        nxt_unknown = max(self._frontier, last + 1)
        for z0, z1, head, who in self._unknown:
            if who == owner or not z0 <= z <= z1:
                continue
            if head <= last:
                beside_unknown = True
            else:
                nxt_unknown = min(nxt_unknown, head)
        return beside, prev, nxt, beside_unknown, nxt_unknown

    def _lag(
        self,
        z: int,
        first: int,
        last: int,
        owner: int | None,
        line_time: Callable[[int], float],
        valve: ValveParams,
    ) -> tuple[float, bool]:
        """关阀滞后多少秒（按此刻看清的范围），以及后面看清之后是不是还可能放宽。"""
        lo, hi = valve.neighbor_lag_min / 1000.0, valve.neighbor_lag_max / 1000.0
        guard = valve.neighbor_guard / 1000.0
        beside, _, nxt, beside_unknown, nxt_unknown = self._around(z, first, last, owner)
        if beside:
            return lo, False
        t_tail = line_time(last)
        known = hi if nxt is None else min(max(line_time(nxt) - t_tail - guard, lo), hi)
        if beside_unknown:
            return lo, known > lo
        seen = min(max(line_time(nxt_unknown) - t_tail - guard, lo), hi)
        return min(known, seen), seen < known

    def windows(
        self,
        lanes: Sequence[Lane],
        line_time: Callable[[int], float],
        valve: ValveParams,
        owner: int | None = None,
    ) -> list[LaneWindow]:
        """一颗要吹的矿石每个喷头想要的开、关时刻（按此刻看清的范围），与 ``lanes`` 一一对应。

        ``owner``：这颗矿石自己在 ``unknown`` 里的标识（还没过完就抢先吹时），不拿它自己当邻居。
        """
        delay = valve.delay / 1000.0
        lead_lo, lead_hi = valve.neighbor_lead_min / 1000.0, valve.neighbor_lead_max / 1000.0
        guard = valve.neighbor_guard / 1000.0
        shortest = valve.neighbor_min_blow / 1000.0
        longest = valve.max_blow / 1000.0
        out: list[LaneWindow] = []
        for z, first, last in lanes:
            beside, prev, _, beside_unknown, _ = self._around(z, first, last, owner)
            t_head, t_tail = line_time(first), line_time(last)
            if beside or beside_unknown:
                lead = lead_lo
            elif prev is None:
                lead = lead_hi
            else:
                lead = min(max(t_head - line_time(prev) - guard, lead_lo), lead_hi)
            t_open = t_head + delay - lead
            t_close = t_tail + delay + self._lag(z, first, last, owner, line_time, valve)[0]
            t_close = min(max(t_close, t_open + shortest), t_open + longest)
            out.append((z, t_open, t_close))
        return out

    def commit(self, z: int, t_open: float, t_close: float) -> list[tuple[float, float]]:
        """对照这个阀已发的指令，把想要的 ``[t_open, t_close]`` 变成真正要发的几段，并记下。

        * 已发的某条从头到尾盖住了它：不发；
        * 已发的某条会在中途开阀接管：这一段只到接管为止；接管的那条关得更早的，等它关了再补一段。

        这样阀实际打开的时间是"已发的 ∪ 想要的"，谁也不会被提前关掉。
        """
        pieces: list[tuple[float, float]] = []
        start: float | None = t_open
        sent = self._sent.setdefault(int(z), [])
        for s_open, s_close in sorted(sent):
            if start is None:
                break
            if s_close <= start or s_open >= t_close:
                continue
            if s_open <= start:
                if s_close >= t_close:
                    start = None  # 开着的那条一直盖到最后
                continue  # 接管它并且关得更晚：照发
            if s_open - start >= PIECE_MIN_S:
                pieces.append((start, s_open))
            start = s_close + PIECE_GAP_S if s_close < t_close else None
            if start is not None and t_close - start < PIECE_MIN_S:
                start = None
        if start is not None and t_close - start >= min(PIECE_MIN_S, t_close - t_open):
            pieces.append((start, t_close))
        sent.extend(pieces)
        return pieces

    def track(self, z: int, first: int, last: int, close: float) -> None:
        """整颗过完的矿石：记下这个喷头已经发到什么时刻关阀，后面几块图到了再看能不能放宽。"""
        self._new_tails.append(_Tail(int(z), int(first), int(last), float(close)))

    def finish(self, line_time: Callable[[int], float], valve: ValveParams) -> list[LaneWindow]:
        """之前几块图发出的指令，后面那一侧现在看得更远了：能放宽的补发一段。这一块登记的留到下一块。

        一条指令一直留到后面看清为止（没有没定论的东西挡着了），或者相机已经扫到它关阀之后
        （矿石早过了喷头，再补也没用）。
        """
        delay = valve.delay / 1000.0
        now = line_time(self._frontier)
        out: list[LaneWindow] = []
        keep: list[_Tail] = []
        for t in self._tails:
            if now >= t.close:
                continue
            lag, may_grow = self._lag(t.z, t.first, t.last, None, line_time, valve)
            want = line_time(t.last) + delay + lag
            start = t.close + PIECE_GAP_S
            if want - start >= PIECE_MIN_S:
                for a, b in self.commit(t.z, start, want):
                    out.append((t.z, a, b))
                    self.extended += 1
                t.close = want
            if may_grow:
                keep.append(t)
        self._tails, self._new_tails = keep + self._new_tails, []
        return out
