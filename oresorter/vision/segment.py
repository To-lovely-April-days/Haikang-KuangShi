"""分割：背景差分 → 阈值 → 形态学 → 连通域 → 带 mask 裁切，输出 ``Particle`` 列表（docs/01 §5.3）。

**本文件的 ``Particle`` 是 vision / runtime / data / api 共用契约**，字段只增不删。
坐标系：bbox / 质心 / trailing_y 均在传入 ``segment()`` 的图像坐标系内（可能是 stitcher 拼好的处理图），
``trailing_line`` 为全局行号，由 ``stitch.ChunkStitcher.select`` 填写。

流程（``segment``）：

1. ``dist = bg.distance(image)``（Lab 颜色距离，见 ``vision.background``）；
2. ``mask = dist > bg_threshold``，再按 ``erode_px`` 腐蚀（去噪）、``dilate_px`` 膨胀（填洞/连接），椭圆核；
3. ``cv2.connectedComponentsWithStats``（8 连通），按 ``[min_area_px, max_area_px]`` 过滤
   （``max_area_px`` 实际在第 4 步之后对每个碎片应用，使粘成一团而超限的合格矿石仍能被拆开，
   见 ``_find_components``）；
4. ``split_touching`` 为真时对每个连通域做 距离变换 → 局部极大作种子 → 鞍点水位分离，拆开粘连颗粒
   （``split_touching_mask``）；
5. 每个连通域生成一个 ``Particle``：bbox 不含 margin；``crop_rgba`` 以 bbox 向外扩 ``margin_px`` 裁切，
   越界部分 RGB 用背景填充、alpha=0；alpha 只对 **本连通域** 的像素为 255；
6. 返回按 ``trailing_y``（尾沿行）升序，同行按 x 升序。

性能：所有逐颗粒操作只在 bbox ROI 上进行，不对整图重复运算。大图（≥ ``COARSE_MIN_PIXELS``）走
"先粗后细"：第 1 步先在每 ``COARSE_SCALE`` 个像素抽一个的缩小图上找出可能有矿石的区域，第 1~4 步只在
这些区域的原图上做（见 ``_find_components_coarse``）。掩码、裁切图仍然是原分辨率，代价只与矿石面积有关，
空皮带部分几乎不花时间。
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from oresorter.log import get_logger
from oresorter.vision.background import ColorBackground, ColumnBackground

if TYPE_CHECKING:
    from oresorter.config import CaptureSettings

log = get_logger(__name__)

Background = ColumnBackground | ColorBackground

DoneRegion = tuple[int, int, np.ndarray]
"""已经处理过的一颗矿石 ``(x, y, 掩码)``：掩码左上角在图像里的位置，非 0 处是这颗矿石。"""

SPLIT_MIN_PEAK_PX = 3.0
"""拆粘连：距离变换峰值小于此值（颗粒半径太小）不尝试拆分。"""

SPLIT_SADDLE_RATIO = 0.7
"""拆粘连：一个局部极大只有在它与更高峰之间的分离水位（鞍点 + 1）≤ 该比例 × 自身峰值时才算一颗
独立颗粒，否则视为同一颗矿石轮廓上的凸起。合成实验（默认 erode 1 / dilate 2）：相切/轻微重叠的
两颗圆颗粒比例中位数 0.47、九成以内 ≤ 0.65；"椭圆 + 3 个凸起"的不规则单颗最低 0.75。
待现场图确认的调参项。"""

SPLIT_LOCAL_MAX_RADIUS_PX = 16
"""拆粘连：局部极大搜索窗口在原分辨率上允许的最大半径；更大时先按整数倍 max-pool 下采样再搜索，
使代价与颗粒大小无关（椭圆核膨胀的代价 ∝ 半径²，半径 150 时单次已要 400 ms）。"""


CONCAVE_MIN_DEPTH_PX = 6.0
"""按凹口切分：凹口深度的下限（像素），再小的是轮廓毛刺。"""

CONCAVE_MIN_DEPTH_RATIO = 0.05
"""按凹口切分：凹口深度不小于 该比例 × 等效直径（同面积圆的直径）才算数。"""

CONCAVE_FACING_COS = 0.5
"""按凹口切分：凹口的凹入方向与两凹口连线的夹角余弦下限（两个凹口要大致面对面）。"""

CONCAVE_MAX_CUT_RATIO = 0.7
"""按凹口切分：``切线长 / (切线长 + 两凹口深度之和)`` 的上限；越小越保守（越不容易误切）。"""

CONCAVE_MAX_CUT_DIAM = 0.6
"""按凹口切分：切线长度不超过 该比例 × 等效直径（从正中间横穿整块石头的不算粘连）。"""

CONCAVE_MIN_INSIDE = 0.95
"""按凹口切分：切线上落在石头内部的像素比例下限。"""

CONCAVE_PATH_HALF_WIDTH = 0.6
"""按凹口切分：沿交界线找切线时，允许偏离两凹口连线的最大距离（× 连线长）。"""

CONCAVE_PATH_SLOPE = 2
"""按凹口切分：切线每沿连线前进 1 像素，垂直方向最多偏移的像素数。"""

CONCAVE_PATH_SIGMA = 2.0
"""按凹口切分：求梯度前的高斯平滑（压掉石头表面的细纹理，留下交界线）。"""

CONCAVE_PATH_MIN_BASE = 2.0
"""按凹口切分：石头内部梯度中位数（Sobel 幅值，8 位灰度）的下限。"""

CONCAVE_PATH_MIN_EDGE = 2.6
"""按凹口切分：切线上的平均梯度至少是石头内部梯度中位数的几倍才算"有明显交界线"，否则不切。
现场一张重叠样本实测：真交界线 3.3，花生形单块石头腰部的假切线 2.1。样本太少，待更多现场图校准。"""

CONCAVE_MIN_PIECE_RATIO = 0.15
"""按凹口切分：切出的较小一块至少占被切那块面积的比例；更小的是石头上的凸起，不是另一块石头。"""

CONCAVE_MIN_PIECE_PX = 64
"""按凹口切分：切出的每一块的最小面积下限（实际取它与 ``min_area_px`` 的较大者）。"""

CONCAVE_MAX_PARTS = 6
"""按凹口切分：一个连通域最多切成几块。"""

CONCAVE_MAX_SHRINK = 4
"""按凹口切分：大块最多缩小到几分之一再算（见 ``_shrink_for``）。"""

CONCAVE_SHRINK_CONTEXT = 2
"""按凹口切分：缩小时在这一团的外框之外多带几格（缩小后的像素）图像。"""

COARSE_SCALE = 4
"""先粗后细：粗找阶段横竖各每隔多少像素抽一个。4 时粗找的像素数是原图的 1/16。"""

COARSE_MIN_PIXELS = 512 * 1024
"""像素数不小于它的图才走先粗后细；小图直接整幅处理（粗找的固定开销不划算）。"""

FINE_WORKERS = max(1, min(4, (os.cpu_count() or 1) - 1))
"""几颗矿石同时到原图上细算时用几个线程（留一个核给采集和通信）；1 = 不并行。"""

_FINE_POOL: ThreadPoolExecutor | None = None


def _fine_pool() -> ThreadPoolExecutor:
    """细算用的线程池（整个进程共用一个，第一次用到时才建）。"""
    global _FINE_POOL
    if _FINE_POOL is None:
        _FINE_POOL = ThreadPoolExecutor(max_workers=FINE_WORKERS, thread_name_prefix="seg-fine")
    return _FINE_POOL


STUB_TOP_ROWS = 32
"""``lazy_bottom`` 给没过完的矿石定顶沿时，在候选区域顶部细看多少行。"""

SPLIT_HALF_MIN_AREA = 20_000
"""拆粘连：连通域面积不小于它（约 160 像素见方）时在缩小一半的掩码上找峰和鞍点，计算量约为 1/4；
归属再放大回原分辨率，交界处与原尺寸计算最多差一两个像素。"""

SPLIT_SKIP_SOLIDITY = 0.95
"""拆分前先看轮廓：面积 / 凸包面积不小于它的连通域没有凹进去的地方，是单颗，不必再拆。
两颗相切的圆是 0.88；轻微重叠的也有明显凹口。"""

COARSE_OVERSIZE_FACTOR = 2.0
"""粗找时一个区域的前景估计面积超过 ``max_area_px`` 的这个倍数就直接丢弃（背景没取对时整幅画面
都是"前景"，不值得再到原图上细算；留 2 倍余量是因为抽样估计的面积有误差）。开了拆粘连时不丢弃。"""


@dataclass(slots=True)
class Particle:
    """一颗矿石。"""

    bbox: tuple[int, int, int, int]
    """``(x, y, w, h)``，不含 margin 外扩，图像坐标。"""
    centroid_x: float
    centroid_y: float
    area: int
    """mask 像素数。"""
    trailing_y: int
    """块内尾沿行 = ``y + h - 1``（最后被扫到的一行）。"""
    crop_rgba: np.ndarray
    """``(h + 2·margin, w + 2·margin, 4) uint8``，alpha 即 mask（255 前景）。"""
    touches_top: bool = False
    touches_bottom: bool = False
    truncated: bool = False
    """对象长度超过 overlap 被截断（stitch 标记）。"""
    trailing_line: int = -1
    """全局尾沿行号（stitch.select 填写；-1 = 未知）。"""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> int:
        return self.bbox[2]

    @property
    def height(self) -> int:
        return self.bbox[3]

    @property
    def x_range(self) -> tuple[int, int]:
        """``(x0, x1)`` 闭区间，用于喷头 span。"""
        return self.bbox[0], self.bbox[0] + self.bbox[2] - 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "centroid": [round(self.centroid_x, 1), round(self.centroid_y, 1)],
            "area_px": int(self.area),
            "trailing_line": int(self.trailing_line),
        }


@dataclass(slots=True)
class _FinePatch:
    """原图上一块矩形的前景判定（形态学之前），坐标是列号和全局行号。"""

    x0: int
    line0: int
    fg: np.ndarray
    """``uint8 (h, w)``，0/255，与背景的距离是否超过阈值。"""


@dataclass(slots=True)
class CoarseCache:
    """连续多块之间复用"粗找"结果的缓存（运行时流水线用，见 :func:`segment` 的 ``coarse_cache``）。

    流水线每来一块新图，处理图 = 上一幅处理图的尾部若干行 + 新块。尾部那些行的粗掩码上一次已经算过，
    只有新块需要算（算与背景的 Lab 距离是空皮带时的主要开销）。缓存记住上一幅处理图的粗掩码和它
    末行的全局行号；下一幅图的起始行号落在其中、且抽样网格对得上时，重叠部分直接取用。

    非线程安全，由处理线程独占；背景或分割参数变化后由 ``key`` 不一致自动失效，也可以 ``reset()``。
    """

    key: tuple[Any, ...] | None = None
    raw: np.ndarray | None = None
    """上一幅处理图的粗掩码（未膨胀），``(h // scale, ceil(w / scale)) uint8``。"""
    end_line: int = 0
    """上一幅处理图末行的全局行号 + 1。"""
    scale: int = 0
    latest: np.ndarray | None = None
    """最近一幅处理图的粗掩码（不管能不能给下一幅复用）；算占用率用。"""
    hits: int = 0
    misses: int = 0
    fine: list[_FinePatch] = field(default_factory=list)
    """上一幅处理图里到原图上细算过的各块（同一个 ``key`` 下）；没过完的矿石下一幅只算新露出的行。"""

    def reset(self) -> None:
        """清空（断块、背景或参数变化后调用；不清计数）。"""
        self.key = None
        self.raw = None
        self.latest = None
        self.end_line = 0
        self.fine = []

    def coverage(self, lines: int, x0: int, x1: int) -> float | None:
        """最近一幅处理图最后 ``lines`` 行、列 ``[x0, x1)`` 内的前景比例；没走粗找时返回 None。

        掩码是分割时现成的，这里只数一遍（4096 宽、256 行时约 6 万个点，微秒级）。
        """
        m = self.latest
        if m is None or self.scale < 1:
            return None
        s = self.scale
        rows = max(1, min(m.shape[0], int(lines) // s))
        part = m[m.shape[0] - rows :, max(0, x0 // s) : max(1, x1 // s)]
        return cv2.countNonZero(part) / part.size if part.size else None


@dataclass(slots=True)
class _Component:
    """连通域中间结果（ROI 内的 mask + 统计量）。"""

    label: int
    bbox: tuple[int, int, int, int]
    area: int
    cx: float
    cy: float
    mask: np.ndarray
    """bbox 大小的 bool 掩码。"""
    split_from: int | None = None
    stub: bool = False
    """只有粗找得到的大致位置、没有到原图上细算（见 :func:`segment` 的 ``lazy_bottom``）。"""


# --------------------------------------------------------------------------------------
# 背景与前景掩码
# --------------------------------------------------------------------------------------


def resolve_background(bg: Background | None, settings: CaptureSettings) -> Background:
    """确定分割用的背景对象。

    - ``bg`` 为 ``None``：``color`` 模式用 ``ColorBackground(settings.bg_color)``；``column`` 模式抛 ``ValueError``；
    - ``bg`` 是未学习的 ``ColumnBackground``：抛 ``ValueError``。
    """
    if bg is None:
        if settings.bg_mode == "color":
            return ColorBackground(settings.bg_color)
        raise ValueError("bg_mode 为 column 但未提供列背景，请先学习背景")
    if not bg.ready:
        raise ValueError("列背景尚未学习，请先学习背景")
    return bg


def _ellipse_kernel(radius_px: int) -> np.ndarray:
    size = 2 * int(radius_px) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _check_rgb(image: np.ndarray) -> tuple[int, int]:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"期望 (h, w, 3) RGB 图像，得到 shape={getattr(image, 'shape', None)}")
    if image.dtype != np.uint8:
        raise ValueError(f"期望 uint8 图像，得到 {image.dtype}")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("空图像")
    return int(image.shape[0]), int(image.shape[1])


def mask_from_distance(dist: np.ndarray, settings: CaptureSettings) -> np.ndarray:
    """距离图 → 前景掩码 ``uint8 (0/255)``：阈值 → 腐蚀（``erode_px``）→ 膨胀（``dilate_px``），椭圆核。"""
    return _clean_mask(cv2.compare(dist, float(settings.bg_threshold), cv2.CMP_GT), settings)


def _clean_mask(mask: np.ndarray, settings: CaptureSettings) -> np.ndarray:
    """逐像素前景判定 → 腐蚀（``erode_px``）→ 膨胀（``dilate_px``）；都为 0 时原样返回同一个数组。"""
    if settings.erode_px > 0:
        mask = cv2.erode(mask, _ellipse_kernel(settings.erode_px))
    if settings.dilate_px > 0:
        mask = cv2.dilate(mask, _ellipse_kernel(settings.dilate_px))
    return mask


def foreground_mask(
    image: np.ndarray, bg: Background | None, settings: CaptureSettings
) -> np.ndarray:
    """前景掩码 ``uint8 (h, w)``，0/255。供预览 / 调参 / ``ColumnBackground.adapt`` 使用。"""
    _check_rgb(image)
    bg = resolve_background(bg, settings)
    return mask_from_distance(bg.distance(image), settings)


# --------------------------------------------------------------------------------------
# 拆粘连
# --------------------------------------------------------------------------------------


def _maxpool(a: np.ndarray, s: int) -> np.ndarray:
    """按 ``s×s`` 块取最大值下采样（右/下边缘补 0 到整数倍）。"""
    h, w = a.shape
    hp, wp = -(-h // s) * s, -(-w // s) * s
    if (hp, wp) != (h, w):
        a = cv2.copyMakeBorder(a, 0, hp - h, 0, wp - w, cv2.BORDER_CONSTANT, value=0)
    return a.reshape(hp // s, s, wp // s, s).max(axis=(1, 3))


def _seed_mask(
    dist: np.ndarray, fg: np.ndarray, r: int, min_peak: float = SPLIT_MIN_PEAK_PX
) -> np.ndarray:
    """局部极大种子掩码 ``uint8 (h, w)``。

    窗口半径 ``r`` 内的最大值且 ≥ ``min_peak`` 的像素，再按半径 ``r // 2`` 膨胀合并相邻极大
    （椭圆中心的平台 / 离散误差不会产生多个种子），最后与前景 ``fg`` 相交。

    ``r > SPLIT_LOCAL_MAX_RADIUS_PX`` 时先按整数倍 ``s`` max-pool 下采样再搜索（块内任一像素达到
    邻域最大值即整块为候选），然后放大回原分辨率。种子只决定"有几个峰、各在哪一带"，峰的精确位置
    之后在原分辨率的 ``dist`` 上重新取 argmax，所以下采样不影响鞍点与边界的计算。
    """
    h, w = dist.shape
    s = max(1, -(-r // SPLIT_LOCAL_MAX_RADIUS_PX))
    small = dist if s == 1 else _maxpool(dist, s)
    local_max = cv2.dilate(small, _ellipse_kernel(max(1, -(-r // s))))
    peaks = cv2.compare(small, local_max, cv2.CMP_GE)
    peaks = cv2.bitwise_and(peaks, cv2.compare(small, float(min_peak), cv2.CMP_GE))
    peaks = cv2.dilate(peaks, _ellipse_kernel(max(1, (r // 2) // s)))
    if s > 1:
        peaks = np.ascontiguousarray(np.repeat(np.repeat(peaks, s, axis=0), s, axis=1)[:h, :w])
    return cv2.bitwise_and(peaks, fg)


class _LevelLabels:
    """``dist >= level`` 二值图上各峰所在的连通域编号，按水位缓存（鞍点搜索会反复查询同一水位）。"""

    def __init__(self, dist: np.ndarray, peak_pos: Sequence[tuple[int, int]]) -> None:
        self._dist = dist
        self._peaks = list(peak_pos)
        self._cache: dict[int, list[int]] = {}

    def ids(self, level: int) -> list[int]:
        got = self._cache.get(level)
        if got is None:
            _, cc = cv2.connectedComponents(
                cv2.compare(self._dist, float(level), cv2.CMP_GE),
                connectivity=8,
                ltype=cv2.CV_32S,
            )
            got = [int(cc[y, x]) for y, x in self._peaks]
            self._cache[level] = got
        return got

    def isolated(self, level: int, i: int, others: Sequence[int]) -> bool:
        """峰 ``i`` 在该水位上是否与 ``others`` 中的每个峰都不在同一连通域。"""
        ids = self.ids(level)
        return ids[i] > 0 and all(ids[j] != ids[i] for j in others)

    def lowest_isolating(self, i: int, others: Sequence[int], hi: int) -> int | None:
        """``[1, hi]`` 内使峰 ``i`` 与 ``others`` 分开的最低整数水位（鞍点水位 + 1）；``hi`` 也分不开则 ``None``。

        分离性随水位单调（水位越高连通域越小），故可二分。
        """
        lo = 1
        if hi < lo or not self.isolated(hi, i, others):
            return None
        while lo < hi:
            mid = (lo + hi) // 2
            if self.isolated(mid, i, others):
                hi = mid
            else:
                lo = mid + 1
        return lo


def _shrink_for(area: int) -> int:
    """按凹口切一个面积为 ``area`` 的连通域时先缩小几倍：小的不缩，``SPLIT_HALF_MIN_AREA`` 起缩一半，
    越大缩得越多（缩小后的面积不低于 ``SPLIT_HALF_MIN_AREA / 4``），最多 ``CONCAVE_MAX_SHRINK`` 倍。"""
    return max(1, min(CONCAVE_MAX_SHRINK, math.isqrt(4 * int(area) // SPLIT_HALF_MIN_AREA)))


def split_touching_mask(
    roi_mask: np.ndarray, *, max_area: int | None = None
) -> list[np.ndarray] | None:
    """用 距离变换 + 局部极大种子 + 鞍点水位 把一个连通域拆成多个粘连颗粒。

    Args:
        roi_mask: 单个连通域的 bool / uint8 二维掩码（bbox 大小，bbox 外视为背景）。
        max_area: 单颗面积上限（``CaptureSettings.max_area_px``）。给出时，内切圆面积已超过它的实心大块
            （皮带边条、石板、整帧前景）不是合格矿石的粘连，直接判为不可拆。

    Returns:
        拆出的若干 bool 掩码（与输入同形状、互不重叠、并集 = 输入）；不可拆（只有一个独立的峰、太小、
        实心大块）返回 ``None``。

    Raises:
        ValueError: 掩码不是二维。

    算法（等价于在距离图上做标记分水岭，但对凸颗粒的边界位置更稳定）：

    1. 掩码补一圈 0 后做 ``cv2.distanceTransform``（L2）：每个前景像素到边缘的距离，峰值 ``dmax`` ≈
       最大内切圆半径。补圈是因为 bbox 外本就是背景；否则矩形颗粒 / 贯穿处理图的长条 / 整帧前景这类
       掩码里没有 0 像素，``distanceTransform`` 会返回 ≈65535，后续窗口半径随之爆炸；
    2. 局部极大作种子（``_seed_mask``，窗口半径 ``r = round(dmax / 2)``，大窗口在下采样图上搜索）；
       每个种子取其内距离最大的像素作为"峰"；
    3. **鞍点深度判据**：按峰值降序，每个峰二分查找它与所有更高峰分开的最低水位 ``L_i``（= 鞍点 + 1）；
       只有 ``L_i ≤ SPLIT_SADDLE_RATIO × 峰值`` 的峰才算一颗独立颗粒，否则它只是同一颗矿石轮廓上的
       凸起（不规则单颗不过拆）；最高峰总是保留；
    4. 按 ``L_i`` 从高到低，把 ``dist >= L_i`` 中含峰 ``i`` 的连通域（去掉已被更高水位的种子占用的像素）
       作为长大后的种子，即每颗颗粒去掉接触颈部的主体；分离性保证各种子互不重叠且都含自己的峰；
    5. 其余像素按 **最近种子** 归属（``cv2.distanceTransformWithLabels``），并集不丢像素。

    不用 ``cv2.watershed``：它以相邻像素颜色差作为淹没优先级，在平滑的距离图上边界位置取决于
    处理顺序，两颗等大相切圆会被切成明显不等的两半。
    """
    m = np.asarray(roi_mask)
    if m.ndim != 2:
        raise ValueError(f"roi_mask 必须是二维掩码，得到 shape={m.shape}")
    m = np.ascontiguousarray((m > 0).astype(np.uint8) * 255)
    h, w = m.shape
    if h < 3 or w < 3:
        return None
    s = 2 if cv2.countNonZero(m) >= SPLIT_HALF_MIN_AREA else 1
    if s == 1:
        got = _touching_owner(m, SPLIT_MIN_PEAK_PX, max_area)
    else:
        small = cv2.resize(m, (-(-w // s), -(-h // s)), interpolation=cv2.INTER_NEAREST)
        got = _touching_owner(
            small, SPLIT_MIN_PEAK_PX / s, None if max_area is None else max_area / (s * s)
        )
    if got is None:
        return None
    owner, n_parts = got
    if s > 1:
        owner = np.repeat(np.repeat(owner, s, axis=0), s, axis=1)[:h, :w]
    inside = m > 0
    parts = [p for p in (inside & (owner == k) for k in range(n_parts)) if p.any()]
    return parts if len(parts) >= 2 else None


def _touching_owner(
    m: np.ndarray, min_peak: float, max_area: float | None
) -> tuple[np.ndarray, int] | None:
    """``split_touching_mask`` 的第 1~5 步：返回 ``(每个像素归哪一颗, 颗数)``，不可拆返回 ``None``。

    ``m`` 是 uint8 (0/255) 掩码；归属图覆盖整幅（背景像素也有归属，调用方自己与掩码相交）。
    """
    h, w = m.shape
    padded = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = np.ascontiguousarray(cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1])
    dmax = float(dist.max())
    if dmax < min_peak or dmax > max(h, w):  # 后者补圈后不可能出现，纯防御
        return None
    if max_area is not None and math.pi * dmax * dmax > max_area:
        return None
    r = max(1, round(dmax / 2))
    n_seeds, seeds, sstats, _ = cv2.connectedComponentsWithStats(
        _seed_mask(dist, m, r, min_peak), connectivity=8, ltype=cv2.CV_32S
    )
    if n_seeds <= 2:  # 含背景 0
        return None

    # 每个种子取其内距离最大的像素作为"峰"（只在种子 bbox 内找）
    peak_pos: list[tuple[int, int]] = []
    peak_val: list[float] = []
    for k in range(1, int(n_seeds)):
        sx, sy, sw, sh = (int(v) for v in sstats[k][:4])
        sub = dist[sy : sy + sh, sx : sx + sw]
        masked = np.where(seeds[sy : sy + sh, sx : sx + sw] == k, sub, -1.0)
        dy, dx = divmod(int(np.argmax(masked)), sw)
        peak_pos.append((sy + dy, sx + dx))
        peak_val.append(float(dist[sy + dy, sx + dx]))

    # 鞍点深度判据：峰值降序，每个峰与所有更高峰的最低分离水位 L_i 必须 ≤ ratio × 峰值
    levels = _LevelLabels(dist, peak_pos)
    order = sorted(range(len(peak_val)), key=lambda i: -peak_val[i])
    kept: list[tuple[int, int]] = []  # (L_i, 峰下标)
    for rank, i in enumerate(order):
        if rank == 0:
            continue
        # 分离性随水位单调：在判据允许的最高水位上还分不开就不必再找（多数假峰一次就排除）
        level = levels.lowest_isolating(
            i, order[:rank], math.floor(SPLIT_SADDLE_RATIO * peak_val[i])
        )
        if level is not None:
            kept.append((level, i))
    if not kept:
        return None
    kept.append((max(lv for lv, _ in kept), order[0]))  # 最高峰：与所有保留峰分开的最低水位

    # 按水位从高到低长出种子，互不重叠
    taken = np.zeros((h, w), bool)
    seed_masks: list[np.ndarray] = []
    for level, i in sorted(kept, key=lambda t: -t[0]):
        _, cc = cv2.connectedComponents(
            cv2.compare(dist, float(level), cv2.CMP_GE), connectivity=8, ltype=cv2.CV_32S
        )
        y, x = peak_pos[i]
        seed = (cc == cc[y, x]) & ~taken
        taken |= seed
        seed_masks.append(seed)

    # 其余像素按最近种子归属。按像素编号而不是按连通域编号：两个种子紧挨着时后者会把它们当成一个，
    # 结果是整团原样返回两份
    _, vlabels = cv2.distanceTransformWithLabels(
        cv2.bitwise_not(taken.astype(np.uint8) * 255),
        cv2.DIST_L2,
        5,
        labelType=cv2.DIST_LABEL_PIXEL,
    )
    lut = np.zeros(int(vlabels.max()) + 1, np.uint8)
    for k, seed in enumerate(seed_masks):
        lut[vlabels[seed]] = k
    return lut[vlabels], len(seed_masks)


def _find_notches(
    pts: np.ndarray, hull_idx: np.ndarray, min_depth: float
) -> list[tuple[np.ndarray, float, np.ndarray]]:
    """轮廓上的凹口列表 ``(最深点, 深度, 指向石头内部的单位方向)``。

    不用 ``cv2.convexityDefects``：它每条凸包边只给一个最深点，而一条凸包边可以跨过好几个凹口
    （三块石头排成一排、顶部共线时，中间那块的顶点不在凸包上，两个凹口只报一个）。这里对每条凸包边
    下面的轮廓弧递归：取离弦最远的点作为凹口，再分别对"弦起点→凹口""凹口→弦终点"两段继续找。
    """
    n = len(pts)
    order = np.sort(np.unique(hull_idx.astype(np.int64)))
    out: list[tuple[np.ndarray, float, np.ndarray]] = []
    if len(order) < 2:
        return out
    # 先一次算出每条凸包边下面的弧离弦最远有多远：绝大多数边下面没有够深的凹口，不必逐条进循环
    first = int(order[0])
    ring = np.roll(pts, -first, axis=0)  # 让第一个凸包点排在最前，每条边对应连续的一段
    starts = order - first
    ends = np.append(starts[1:], n)
    edge = np.repeat(np.arange(len(order)), ends - starts)
    pa = ring[starts][edge]
    ch = ring[ends % n][edge] - pa
    rel0 = ring - pa
    dist = (ch[:, 0] * rel0[:, 1] - ch[:, 1] * rel0[:, 0]) / np.maximum(
        np.hypot(ch[:, 0], ch[:, 1]), 1e-6
    )
    sign = np.where(np.add.reduceat(dist, starts) >= 0, 1.0, -1.0)
    deepest = np.maximum.reduceat(dist * sign[edge], starts)
    for k in np.flatnonzero((deepest >= min_depth) & (ends - starts >= 3)):
        a = int(order[k])
        b = int(order[(k + 1) % len(order)])
        if b <= a:
            b += n
        arc = pts[np.arange(a, b + 1) % n]
        side = 0.0  # 这条凸包边上"内部"在弦的哪一侧（叉积符号），由整段弧定一次
        stack = [(0, len(arc) - 1)]
        while stack:
            i, j = stack.pop()
            if j - i < 2:
                continue
            chord = arc[j] - arc[i]
            length = float(np.hypot(*chord))
            if length < 1e-6:
                continue
            rel = arc[i + 1 : j] - arc[i]
            cross = (chord[0] * rel[:, 1] - chord[1] * rel[:, 0]) / length
            if side == 0.0:
                side = 1.0 if float(cross.sum()) >= 0 else -1.0
            depth = cross * side
            f = int(depth.argmax())
            if depth[f] < min_depth:
                continue
            normal = np.array([-chord[1], chord[0]]) / length * side
            out.append((arc[i + 1 + f].copy(), float(depth[f]), normal))
            stack.append((i, i + 1 + f))
            stack.append((i + 1 + f, j))
    return out


def _edge_path(
    gray: np.ndarray, m: np.ndarray, p0: np.ndarray, p1: np.ndarray, scale: int = 1
) -> np.ndarray | None:
    """两个凹口之间沿"看得见的交界线"走的切线（折线点 ``(n, 2) float``）；交界线不明显返回 ``None``。

    两块石头叠在一起时真实的边界是上面那块的轮廓，是弯的，直线会把它鼓出来的部分划给另一块。
    做法：把连线两侧 ``CONCAVE_PATH_HALF_WIDTH × 连线长`` 的带状区域重采样成"沿连线 t × 垂直偏移 o"
    的网格，代价取灰度梯度的倒数（梯度大 = 交界线 = 便宜），石头外面代价极高；从 ``o=0`` 出发、到
    ``o=0`` 结束，相邻两步偏移变化不超过 ``CONCAVE_PATH_SLOPE``，动态规划求代价最小的路径。
    路径上的平均梯度不到石头内部梯度中位数的 ``CONCAVE_PATH_MIN_EDGE`` 倍时认为没有明显交界线。

    ``scale``：``gray`` / ``m`` / 两个端点是原图缩小了多少倍之后的（见 ``split_concave_mask``）；
    以像素计的几个尺寸（平滑半径、"离外轮廓多远算内部"、最短连线）跟着缩小，对应原图上同样的大小。
    """
    seg = p1 - p0
    length = float(np.hypot(*seg))
    n = round(length)
    if n * scale < 8:
        return None
    half = max(-(-4 // scale), round(CONCAVE_PATH_HALF_WIDTH * length))
    u = seg / length
    v = np.array([-u[1], u[0]])
    # 只在带状区域的外接框上算梯度
    corners = np.array([p0 + v * half, p0 - v * half, p1 + v * half, p1 - v * half])
    x0 = max(0, int(corners[:, 0].min()) - 8)
    y0 = max(0, int(corners[:, 1].min()) - 8)
    x1 = min(gray.shape[1], int(corners[:, 0].max()) + 9)
    y1 = min(gray.shape[0], int(corners[:, 1].max()) + 9)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    g = cv2.GaussianBlur(gray[y0:y1, x0:x1], (0, 0), CONCAVE_PATH_SIGMA / scale).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    sub_m = m[y0:y1, x0:x1]
    k_in = 2 * (6 // scale) + 1
    inner = cv2.erode(sub_m, np.ones((k_in, k_in), np.uint8)) > 0  # 离外轮廓 ≥ 6 像素（原图）的内部
    if not inner.any():
        return None
    # 下限：表面完全均匀（合成图、过曝）时中位数接近 0，任何一点梯度都会被放大成"明显交界线"
    # 缩小 scale 倍后同一条边每个像素的灰度差是原来的 scale 倍，下限跟着放大
    base = max(float(np.median(mag[inner])), CONCAVE_PATH_MIN_BASE * scale)
    t = np.arange(n + 1, dtype=np.float32)[None, :]
    o = np.arange(-half, half + 1, dtype=np.float32)[:, None]
    xs = (p0[0] - x0 + u[0] * t + v[0] * o).astype(np.float32)
    ys = (p0[1] - y0 + u[1] * t + v[1] * o).astype(np.float32)
    edge = cv2.remap(mag, xs, ys, cv2.INTER_LINEAR, borderValue=0)
    inside = cv2.remap(sub_m, xs, ys, cv2.INTER_NEAREST, borderValue=0) > 0
    cost = 1.0 / (1.0 + edge / base)
    cost[~inside] = 50.0
    rows = 2 * half + 1
    # 每一步从相邻 2·slope+1 个偏移转移过来：totals[k] 是走到第 k 步各偏移的最小总代价（两端补 inf）。
    # 前推时只求最小值、不记来路，回溯时只对路径上的点重算一次来路，结果一样而快得多
    slope = CONCAVE_PATH_SLOPE
    width = 2 * slope + 1
    totals = np.full((n + 1, rows + 2 * slope), np.inf, np.float32)
    totals[0, slope + half] = 0.0
    # windows[k, d] = 上一步偏移变化 d − slope 对应的那一段（共享内存的视图）
    windows = np.lib.stride_tricks.sliding_window_view(totals, rows, axis=1)
    penalty = (0.02 * np.abs(np.arange(-slope, slope + 1)))[:, None].astype(np.float32)
    moves = np.empty((width, rows), np.float32)
    cost_t = np.ascontiguousarray(cost.T)
    for k in range(1, n + 1):
        np.add(windows[k - 1], penalty, out=moves)
        row = totals[k, slope : slope + rows]
        np.minimum.reduce(moves, axis=0, out=row)
        row += cost_t[k]
    idx = half
    offs = np.empty(n + 1, np.int64)
    offs[n] = idx
    pen = penalty[::-1, 0]
    for k in range(n, 0, -1):
        # 并列时取偏移较大的来路
        idx += slope - int((totals[k - 1, idx : idx + width][::-1] + pen).argmin())
        offs[k - 1] = idx
    steps = np.arange(n + 1)
    # 只统计离外轮廓有一点距离的路径点：两端贴着外轮廓，那里的梯度本来就大，会虚高
    away = (
        cv2.remap(inner.astype(np.uint8), xs, ys, cv2.INTER_NEAREST, borderValue=0)[offs, steps] > 0
    )
    if int(away.sum()) < max(-(-4 // scale), n // 4):
        return None
    strength = float(edge[offs, steps][away].mean()) / base
    log.debug("凹口切线", extra={"edge_strength": round(strength, 2), "length": n})
    if strength < CONCAVE_PATH_MIN_EDGE:
        return None
    off = (offs - half).astype(np.float64)
    return np.stack([p0[0] + u[0] * steps + v[0] * off, p0[1] + u[1] * steps + v[1] * off], axis=1)


_Piece = tuple[np.ndarray, int, int]
"""一块掩码 ``(uint8 0/255, x, y)``：只截到自己的外框再补一圈 0，``(x, y)`` 是左上角在整块画布里的位置。"""


def _tight_piece(mask: np.ndarray, ox: int, oy: int) -> _Piece:
    """把画布 ``(ox, oy)`` 处的 bool / uint8 掩码截到自己的外框（四周补一圈 0）。"""
    m = mask.view(np.uint8) if mask.dtype == bool else mask
    x, y, w, h = cv2.boundingRect(m)
    crop = cv2.compare(m[y : y + h, x : x + w], 0, cv2.CMP_NE)
    return cv2.copyMakeBorder(crop, 1, 1, 1, 1, cv2.BORDER_CONSTANT), ox + x - 1, oy + y - 1


def _concave_cut(
    piece: _Piece,
    min_piece: int,
    gray_of: Callable[[], np.ndarray] | None = None,
    scale: int = 1,
) -> tuple[_Piece, _Piece] | None:
    """在一个连通域上找一条"凹口对凹口"的切线并切开；找不到合格的切线返回 ``None``。

    只在这一块自己的外框里算（一大堆要切好几刀，每刀都算整堆的话，切得越多越慢）。``gray`` 是整块画布的
    灰度图（给出时切线沿看得见的交界线走，见 ``_edge_path``；没有时用直线），以"用到时才算"的函数给出：
    多数连通域找不到一对相对的凹口，用不着它。判据见 ``split_concave_mask``。
    ``scale``：这一块和灰度图是原图缩小了多少倍之后的；``min_piece`` 已经按缩小后的像素给。
    """
    m, ox, oy = piece
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.countNonZero(m))
    if len(cnt) < 8 or area < 2 * min_piece:
        return None
    hull_idx = cv2.convexHull(cnt, returnPoints=False)
    if hull_idx is None or len(hull_idx) < 3:
        return None
    eq_diam = math.sqrt(4.0 * area / math.pi)
    min_depth = max(CONCAVE_MIN_DEPTH_PX / scale, CONCAVE_MIN_DEPTH_RATIO * eq_diam)
    notches = _find_notches(cnt[:, 0, :].astype(np.float64), hull_idx.ravel(), min_depth)
    if len(notches) < 2:
        return None
    # 两两配对一次算完（凹口多时逐对算很慢）；并列时取靠前的一对，与逐对比较的结果一样
    pts = np.array([q[0] for q in notches])
    deep = np.array([q[1] for q in notches])
    inward = np.array([q[2] for q in notches])
    ii, jj = np.triu_indices(len(notches), 1)
    seg = pts[jj] - pts[ii]
    length = np.hypot(seg[:, 0], seg[:, 1])
    u = seg / np.maximum(length, 1e-9)[:, None]
    ratio = length / (length + deep[ii] + deep[jj])
    ok = (
        (length >= 2.0 / scale)
        # 两个凹口要"面对面"：各自的凹入方向都大致指向对方
        & ((inward[ii] * u).sum(axis=1) >= CONCAVE_FACING_COS)
        & ((inward[jj] * -u).sum(axis=1) >= CONCAVE_FACING_COS)
        & (ratio <= CONCAVE_MAX_CUT_RATIO)
        & (length <= CONCAVE_MAX_CUT_DIAM * eq_diam)
    )
    if not ok.any():
        return None
    k = int(np.where(ok, ratio, np.inf).argmin())
    pi, pj = pts[ii[k]], pts[jj[k]]
    a_pt = (round(pi[0]), round(pi[1]))
    b_pt = (round(pj[0]), round(pj[1]))
    # 切线必须基本都在石头内部（穿过背景说明这两个凹口并不相对）
    line = np.zeros_like(m)
    cv2.line(line, a_pt, b_pt, 255, 1)
    on_line = cv2.countNonZero(line)
    if on_line == 0 or cv2.countNonZero(cv2.bitwise_and(line, m)) < CONCAVE_MIN_INSIDE * on_line:
        return None
    cut = m.copy()
    if gray_of is None:
        cv2.line(cut, a_pt, b_pt, 0, 3)
    else:
        # 有图像时必须看得见交界线才切：花生形 / 哑铃形的单块石头也有一对相对的凹口，但中间没有交界线
        # 梯度要用到这一块外面的像素，所以在整块画布上算
        gray = gray_of()
        canvas = np.zeros(gray.shape, np.uint8)
        canvas[oy : oy + m.shape[0], ox : ox + m.shape[1]] = m
        shift = np.array([ox, oy], np.float64)
        path = _edge_path(gray, canvas, pi + shift, pj + shift, scale)
        if path is None:
            return None
        cv2.polylines(cut, [np.rint(path - shift).astype(np.int32)], False, 0, 3)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cut, connectivity=4, ltype=cv2.CV_32S)
    piece_floor = max(float(min_piece), CONCAVE_MIN_PIECE_RATIO * area)
    big = [k for k in range(1, int(n)) if int(stats[k, cv2.CC_STAT_AREA]) >= min_piece]
    if len(big) != 2 or any(int(stats[k, cv2.CC_STAT_AREA]) < piece_floor for k in big):
        return None
    # 被切线抹掉的像素和切出来的小碎屑按最近的一块归属，保证两块的并集等于原掩码
    lut = np.full(int(n), 255, np.uint8)
    lut[big] = 0
    seeds = lut[labels]
    _, nearest = cv2.distanceTransformWithLabels(
        seeds, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    second = np.zeros(int(nearest.max()) + 1, bool)
    second[nearest[labels == big[1]]] = True
    is_second = second[nearest]
    fg = m > 0
    return _tight_piece(~is_second & fg, ox, oy), _tight_piece(is_second & fg, ox, oy)


def split_concave_mask(
    roi_mask: np.ndarray,
    *,
    image: np.ndarray | None = None,
    min_piece: int = 0,
    max_parts: int = CONCAVE_MAX_PARTS,
) -> list[np.ndarray] | None:
    """按轮廓凹口把重叠 / 粘在一起的矿石切开（``split_touching_mask`` 靠"细腰"，这里靠"凹口"）。

    两块石头叠在一起时连接处可以很宽（没有细腰），但外轮廓上一定有一对相对的凹口。做法：

    1. 取外轮廓与凸包，在每条凸包边下面的轮廓弧上找凹口（``_find_notches``）；深度不小于
       ``max(CONCAVE_MIN_DEPTH_PX, CONCAVE_MIN_DEPTH_RATIO × 等效直径)`` 的才算凹口；
    2. 两两配对，要求：两个凹口面对面（凹入方向与连线夹角余弦 ≥ ``CONCAVE_FACING_COS``）；
       切线相对凹口深度足够短（``长 / (长 + 两凹口深度) ≤ CONCAVE_MAX_CUT_RATIO``）且不超过
       ``CONCAVE_MAX_CUT_DIAM × 等效直径``；切线基本都在石头内部；取比值最小的一对；
    3. 切开：给了 ``image``（与掩码同尺寸的 RGB 图）时，切线在两个凹口之间沿看得见的交界线走
       （``_edge_path``，上面那块石头鼓出来的部分不会被划给下面那块），找不到明显的交界线就不切
       （花生形 / 哑铃形的单块石头有凹口但没有交界线）；没给 ``image`` 时走直线。
       必须恰好得到两块，且每块面积 ≥ ``min_piece``、≥ ``CONCAVE_MIN_PIECE_RATIO`` × 被切那块的
       面积（太小的是石头上的凸起，不是另一块石头）；
    4. 对切出的每一块递归，最多 ``max_parts`` 块。

    面积不小于 ``SPLIT_HALF_MIN_AREA`` 的连通域在缩小的掩码和灰度图上做以上各步（以像素计的门槛跟着
    缩小），切出的归属再放大回原尺寸。缩小倍数随面积增大（2 倍起，最多 ``CONCAVE_MAX_SHRINK`` 倍，
    缩小后的面积不低于 ``SPLIT_HALF_MIN_AREA / 4``）：交界处与原尺寸计算差几个像素，计算量降到几分之一
    ——几颗粘成一大团时，原尺寸上切一次要好几毫秒，是矿石密集时处理跟不上的主要原因。

    只有一个凹口（如月牙形、豆形的单块石头）不会被切。

    Returns:
        若干 bool 掩码（与输入同形状、互不重叠、并集 = 输入）；不可切返回 ``None``。

    Raises:
        ValueError: 掩码不是二维。
    """
    m = np.asarray(roi_mask)
    if m.ndim != 2:
        raise ValueError(f"roi_mask 必须是二维掩码，得到 shape={m.shape}")
    if image is not None and image.shape[:2] != m.shape:
        raise ValueError(f"image 尺寸 {image.shape[:2]} 与掩码 {m.shape} 不一致")
    h, w = m.shape
    full = cv2.compare(m.view(np.uint8) if m.dtype == bool else m, 0, cv2.CMP_NE)
    area = cv2.countNonZero(full)
    if area == 0:
        return None
    # 大块在缩小的掩码和灰度图上找凹口、走交界线，归属再放大回原尺寸；越大缩得越多，
    # 缩小后的面积保持在 SPLIT_HALF_MIN_AREA / 4 以上（约 70 像素见方，凹口和交界线仍然看得清）
    s = _shrink_for(area)
    x0 = y0 = 0
    x1, y1 = w, h
    work = full
    if s > 1:
        # 缩小用的网格从这一团自己的外框起算（往外多带 CONCAVE_SHRINK_CONTEXT 格图像，交界线贴近外框时
        # 梯度才算得对）：同一团矿石不管落在画布的什么位置，切法都一样
        bx, by, bw, bh = cv2.boundingRect(full)
        ctx = CONCAVE_SHRINK_CONTEXT
        x0, y0 = bx - s * min(ctx, bx // s), by - s * min(ctx, by // s)
        x1, y1 = min(w, bx + bw + s * ctx), min(h, by + bh + s * ctx)
        work = np.ascontiguousarray(full[y0:y1:s, x0:x1:s])
    hs, ws = work.shape
    gray_of: Callable[[], np.ndarray] | None = None
    if image is not None:
        made: list[np.ndarray] = []

        def gray_of() -> np.ndarray:
            if not made:
                g = image[y0:y1, x0:x1]
                if g.ndim == 3:
                    g = cv2.cvtColor(np.ascontiguousarray(g[:, :, :3]), cv2.COLOR_RGB2GRAY)
                if s > 1:
                    # 每 s×s 个像素取平均。先把边补齐到 s 的整数倍：不是整数倍时 INTER_AREA 走的是
                    # 慢几十倍的通用算法
                    g = cv2.copyMakeBorder(
                        g, 0, hs * s - (y1 - y0), 0, ws * s - (x1 - x0), cv2.BORDER_REPLICATE
                    )
                    g = cv2.resize(g, (ws, hs), interpolation=cv2.INTER_AREA)
                made.append(cv2.copyMakeBorder(g, 1, 1, 1, 1, cv2.BORDER_REPLICATE))
            return made[0]

    floor = max(1, max(int(min_piece), CONCAVE_MIN_PIECE_PX) // (s * s))
    done: list[_Piece] = []
    # 画布比输入四周各大 1 像素；每块自带一圈 0，贴着 bbox 边的轮廓也能正常求凸包缺陷
    todo = [_tight_piece(work, 1, 1)]
    while todo:
        cur = todo.pop()
        pair = (
            None if len(done) + len(todo) + 2 > max_parts else _concave_cut(cur, floor, gray_of, s)
        )
        if pair is None:
            done.append(cur)
        else:
            todo.extend(pair)
    if len(done) < 2:
        return None
    if s == 1:
        out = []
        for pm, ox, oy in done:
            canvas = np.zeros((h + 2, w + 2), bool)
            canvas[oy : oy + pm.shape[0], ox : ox + pm.shape[1]] = pm > 0
            out.append(np.ascontiguousarray(canvas[1:-1, 1:-1]))
        return out
    owner = np.zeros((hs + 2, ws + 2), np.uint8)  # 0 = 不属于任何一块，k + 1 = 第 k 块
    for k, (pm, ox, oy) in enumerate(done):
        owner[oy : oy + pm.shape[0], ox : ox + pm.shape[1]][pm > 0] = k + 1
    # 原图掩码边缘有些像素缩小时没取到（几个像素宽）：先让每个位置都有归属（取最近的一块）再放大
    owner = _nearest_owner(owner[1:-1, 1:-1])
    owner = np.repeat(np.repeat(owner, s, axis=0), s, axis=1)[: y1 - y0, : x1 - x0]
    owner = _reattach_crumbs(cv2.bitwise_and(owner, full[y0:y1, x0:x1]), len(done))
    parts = []
    for k in range(len(done)):
        canvas = np.zeros((h, w), bool)
        canvas[y0:y1, x0:x1] = owner == k + 1
        if canvas.any():
            parts.append(canvas)
    return parts if len(parts) >= 2 else None


def _nearest_owner(owner: np.ndarray) -> np.ndarray:
    """``owner``（uint8，0 = 还没有归属）里每个 0 换成离它最近的非 0 值；至少要有一个非 0。"""
    _, nearest = cv2.distanceTransformWithLabels(
        cv2.compare(owner, 0, cv2.CMP_EQ), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    of_label = np.zeros(int(nearest.max()) + 1, np.uint8)
    have = owner > 0
    of_label[nearest[have]] = owner[have]
    return of_label[nearest]


def _reattach_crumbs(owner: np.ndarray, n: int) -> np.ndarray:
    """放大回原尺寸后，切口附近可能有几个像素与自己那一块不相连：每块只留最大的一片，零碎的并给紧挨着的那块。

    ``owner``：uint8，0 = 背景，``1..n`` = 各块。返回同样含义的数组（每块自身连通，并集不变）。
    """
    # 绝大多数时候没有零碎：先沿外轮廓数一下各有几片（比逐像素标记快一个量级），都只有一片就原样返回
    masks = [cv2.compare(owner, k, cv2.CMP_EQ) for k in range(1, n + 1)]
    pieces = [
        len(cv2.findContours(q, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]) for q in masks
    ]
    if max(pieces) <= 1:
        return owner
    keep = np.zeros_like(owner)
    for k, (mine, cnt) in enumerate(zip(masks, pieces, strict=True), start=1):
        if cnt <= 1:
            keep[mine > 0] = k
            continue
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            mine, connectivity=8, ltype=cv2.CV_32S
        )
        keep[labels == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())] = k
    return np.where(owner > 0, _nearest_owner(keep), 0).astype(np.uint8)


def _component_from_mask(
    mask: np.ndarray, x_off: int, y_off: int, label: int, split_from: int | None
) -> _Component:
    """由 ROI 内的 bool 掩码构造 ``_Component``（bbox 收紧到掩码范围）。"""
    rows = np.flatnonzero(mask.any(axis=1))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    cols = np.flatnonzero(mask[y0:y1].any(axis=0))
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    tight = np.ascontiguousarray(mask[y0:y1, x0:x1])
    mom = cv2.moments(tight.view(np.uint8), binaryImage=True)
    area = int(mom["m00"])
    return _Component(
        label=label,
        bbox=(x_off + x0, y_off + y0, x1 - x0, y1 - y0),
        area=area,
        cx=mom["m10"] / area + x0 + x_off,
        cy=mom["m01"] / area + y0 + y_off,
        mask=tight,
        split_from=split_from,
    )


# --------------------------------------------------------------------------------------
# 分割主流程
# --------------------------------------------------------------------------------------


def _is_convex(roi_mask: np.ndarray) -> bool:
    """轮廓几乎没有凹口（见 ``SPLIT_SKIP_SOLIDITY``）；``roi_mask`` 是单个连通域。"""
    contours, _ = cv2.findContours(
        roi_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    outline = max(contours, key=len)
    hull = cv2.contourArea(cv2.convexHull(outline))
    return hull > 0 and cv2.contourArea(outline) >= SPLIT_SKIP_SOLIDITY * hull


def _erase_done(mask: np.ndarray, x0: int, y0: int, done: Sequence[DoneRegion]) -> None:
    """把处理过的矿石从 ROI 掩码里原地扣掉；``(x0, y0)`` 是 ROI 左上角在图像里的位置。"""
    h, w = mask.shape
    for dx, dy, dm in done:
        ax, ay = dx - x0, dy - y0
        xa, ya = max(0, ax), max(0, ay)
        xb, yb = min(w, ax + dm.shape[1]), min(h, ay + dm.shape[0])
        if xa < xb and ya < yb:
            mask[ya:yb, xa:xb][dm[ya - ay : yb - ay, xa - ax : xb - ax] > 0] = 0


def _only_component(
    mask: np.ndarray, min_area: int
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray] | None:
    """候选区域里只有一颗够大的连通域时（最常见），不做连通域标记，直接给出与它等价的结果。

    ``findContours`` 沿边走一圈就知道有几块，比逐像素标记快一个量级。外接框比 ``min_area`` 还小的碎屑
    本来就要丢弃，先擦掉（碎屑的洞里只可能是更小的碎屑，一起擦掉不影响结果）。剩下不止一块时返回 None，
    照常标记。返回值依次对应 ``connectedComponentsWithStats`` 的四个输出。
    """
    # RETR_CCOMP：洞里的小岛也算外层轮廓；RETR_EXTERNAL 会漏掉它们
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    big: tuple[int, int, int, int] | None = None
    specks: list[tuple[int, tuple[int, int, int, int]]] = []
    for i, c in enumerate(contours):
        if tree[0][i][3] >= 0:
            continue  # 洞的轮廓
        x, y, w, h = cv2.boundingRect(c)
        if w * h < min_area:
            specks.append((i, (x, y, w, h)))
        elif big is not None:
            return None
        else:
            big = (x, y, w, h)
    if big is None:
        zero = np.zeros((1, 5), np.int32)
        return 1, mask, zero, np.zeros((1, 2), np.float64)
    if specks:
        mask = mask.copy()
        for i, _ in specks:
            cv2.drawContours(mask, contours, i, 0, cv2.FILLED)
    x, y, w, h = big
    labels = cv2.compare(mask, 0, cv2.CMP_GT) & 1
    mom = cv2.moments(labels[y : y + h, x : x + w], binaryImage=True)
    area = int(mom["m00"])
    stats = np.array([[0, 0, 0, 0, 0], [x, y, w, h, area]], np.int32)
    centroids = np.array([[0.0, 0.0], [mom["m10"] / area + x, mom["m01"] / area + y]])
    return 2, labels, stats, centroids


def _find_components(
    mask: np.ndarray, settings: CaptureSettings, image: np.ndarray | None = None
) -> list[_Component]:
    """连通域 + 面积过滤 + 可选拆粘连。

    面积过滤顺序：``min_area_px`` 在拆分之前（太小的不值得拆），``max_area_px`` 在拆分 **之后**
    （几颗合格矿石粘成一团可能超过单颗上限，拆开后各碎片再按 ``[min, max]`` 过滤）；
    实心大块由 ``split_touching_mask`` 用内切圆面积与 ``max_area_px`` 比较直接判为不可拆，
    不会为整帧前景这类连通域付出拆分代价。拆分过程中的 OpenCV 异常按"不可拆"处理并告警，
    不让流水线的一个块因此失败。
    """
    single = _only_component(mask, int(settings.min_area_px))
    if single is not None:
        n, labels, stats, centroids = single
    else:
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8, ltype=cv2.CV_32S
        )
    min_area = int(settings.min_area_px)
    max_area = int(settings.max_area_px)
    out: list[_Component] = []
    next_label = int(n)
    for lbl in range(1, int(n)):
        x, y, w, h, area = (int(v) for v in stats[lbl])
        if area < min_area:
            continue
        roi_mask = labels[y : y + h, x : x + w] == lbl
        if (settings.split_touching or settings.split_concave) and not _is_convex(roi_mask):
            parts = None
            try:
                if settings.split_touching:
                    parts = split_touching_mask(roi_mask, max_area=max_area)
                if parts is None and settings.split_concave:
                    roi_img = None if image is None else image[y : y + h, x : x + w]
                    parts = split_concave_mask(roi_mask, image=roi_img, min_piece=min_area)
            except cv2.error as exc:
                log.warning(
                    "拆粘连失败，按单个连通域处理",
                    extra={"label": lbl, "bbox": [x, y, w, h], "area": area, "err": str(exc)},
                )
                parts = None
            if parts is not None:
                for p in parts:
                    comp = _component_from_mask(p, x, y, next_label, split_from=lbl)
                    next_label += 1
                    if min_area <= comp.area <= max_area:
                        out.append(comp)
                continue
        if area > max_area:
            continue
        out.append(
            _Component(
                label=lbl,
                bbox=(x, y, w, h),
                area=area,
                cx=float(centroids[lbl][0]),
                cy=float(centroids[lbl][1]),
                mask=roi_mask,
            )
        )
    return out


def _coarse_raw(
    image: np.ndarray,
    bg: Background,
    settings: CaptureSettings,
    s: int,
    cache: CoarseCache | None,
    origin_line: int | None,
) -> np.ndarray:
    """缩小图上的粗掩码（未膨胀）；给了 ``cache`` 时与上一幅图重叠的行直接取用，只算新增的行。

    能复用的条件：背景与阈值没变、图高和重叠行数都是 ``s`` 的整数倍（抽样网格才对得上）、
    本图起始行号落在上一幅图之内。不满足时整幅重算，结果与不带缓存完全一致。
    """
    h, w = image.shape[:2]
    cw = -(-w // s)
    thr = float(settings.bg_threshold)

    def compute(part: np.ndarray) -> np.ndarray:
        ph = part.shape[0]
        # 最近邻缩小（尺寸向上取整）；比 numpy 隔行隔列切片再拷贝快一个量级
        sub = cv2.resize(part, (cw, -(-ph // s)), interpolation=cv2.INTER_NEAREST)
        return bg.exceeds_at(sub, thr, 0, s)

    if cache is None or origin_line is None:
        return compute(image)
    token: tuple[Any, ...]
    if isinstance(bg, ColumnBackground):
        token = ("column", id(bg), bg.learned_at)
    else:
        token = ("color", tuple(int(c) for c in settings.bg_color))
    key = (token, w, s, thr)
    reuse = cache.end_line - int(origin_line)
    raw: np.ndarray | None = None
    if (
        cache.raw is not None
        and cache.key == key
        and h % s == 0
        and 0 < reuse < h
        and reuse % s == 0
        and cache.raw.shape[0] * s >= reuse
    ):
        top = cache.raw[cache.raw.shape[0] - reuse // s :]
        raw = np.concatenate((top, compute(image[reuse:])), axis=0)
        cache.hits += 1
    else:
        raw = compute(image)
        cache.misses += 1
        cache.fine = []  # 粗找都对不上，细算过的也不能用
    if h % s == 0:
        cache.key, cache.raw, cache.end_line = key, raw, int(origin_line) + h
    else:
        cache.reset()
    cache.latest, cache.scale = raw, s
    return raw


def _bottom_stub(
    image: np.ndarray,
    bg: Background,
    settings: CaptureSettings,
    labels: np.ndarray,
    raw_area: int,
    k: int,
    box: tuple[int, int, int, int],
    s: int,
    pad: int,
    skip_above: int | None,
) -> _Component | None:
    """触到图像底边的候选区域：如果里面**只有还没过完的矿石**，只返回大致位置，不到整块原图上细算。

    返回 None 表示这一块里有矿石刚好过完（或拿不准），照常细算。

    判据：只在"调用方这一块会处理的那些行"（第 ``skip_above`` 行到底边）上算出与整块细算逐像素一致的
    前景掩码，要求其中每个连通域都连到图像最后一行、且至少有一个。这样候选区域里任何一颗矿石，要么
    尾沿在 ``skip_above`` 之上（调用方本来就丢弃），要么连到底边（调用方留给下一块），不存在"这一块
    该处理"的矿石，所以不细算不会漏掉任何一颗（两颗挨得很近、其中一颗已经过完的情况会走细算）。

    返回的 ``bbox``：左右是候选区域（比真实外框各大几个像素、不会更小），下沿是图像底边，上沿是真实
    顶沿（在候选区域顶部 ``STUB_TOP_ROWS`` 行内找不到前景时退回候选区域顶边，只会偏早不会偏晚）。
    """
    cx, cy, cw, ch = box
    h, w = image.shape[:2]
    ax0, ay0 = cx * s, cy * s
    ax1 = min(w, (cx + cw) * s)
    x0, x1 = max(0, ax0 - pad), min(w, ax1 + pad)
    r0 = max(ay0, 0 if skip_above is None else int(skip_above))
    margin = int(settings.erode_px) + int(settings.dilate_px) + 1
    y0 = max(0, ay0 - pad, r0 - margin)
    roi = np.ascontiguousarray(image[y0:h, x0:x1])
    mask = _clean_mask(bg.exceeds_at(roi, settings.bg_threshold, x0), settings)
    own = (labels[cy : cy + ch, cx : cx + cw] == k).astype(np.uint8)
    own = cv2.resize(own, (cw * s, ch * s), interpolation=cv2.INTER_NEAREST)
    sub = mask[r0 - y0 :, ax0 - x0 : ax1 - x0]
    sub[own[r0 - ay0 : h - ay0, : ax1 - ax0] == 0] = 0
    n, lab = cv2.connectedComponents(sub, connectivity=8, ltype=cv2.CV_32S)
    if n < 2:
        return None
    bottom = np.unique(lab[-1])
    if len(bottom) - (1 if bottom[0] == 0 else 0) != n - 1:
        return None
    # 顶沿要准：拼接器靠它判断下一块里这颗矿石有没有被处理图顶边截断
    top = ay0
    if r0 == ay0:
        rows = np.flatnonzero(sub.any(axis=1))
        top = ay0 + int(rows[0])
    else:
        t1 = min(r0, ay0 + STUB_TOP_ROWS + margin)
        ty0 = max(0, ay0 - pad)
        strip = np.ascontiguousarray(image[ty0:t1, x0:x1])
        tmask = _clean_mask(bg.exceeds_at(strip, settings.bg_threshold, x0), settings)
        tsub = tmask[ay0 - ty0 : t1 - ty0 - margin, ax0 - x0 : ax1 - x0]
        tsub[own[: tsub.shape[0], : ax1 - ax0] == 0] = 0
        rows = np.flatnonzero(tsub.any(axis=1))
        if len(rows):
            top = ay0 + int(rows[0])
    return _Component(
        label=0,
        bbox=(ax0, top, ax1 - ax0, h - top),
        area=int(raw_area) * s * s,
        cx=(ax0 + ax1) / 2.0,
        cy=(top + h) / 2.0,
        mask=np.zeros((0, 0), bool),
        stub=True,
    )


def segment_bottom_region(
    image: np.ndarray,
    bg: Background | None,
    settings: CaptureSettings,
    x0: int,
    x1: int,
    y0: int,
) -> list[Particle]:
    """把 ``lazy_bottom`` 给出的"大致位置"细算成真正的矿石（带掩码和切图）。

    在列 ``[x0, x1]``、行 ``y0`` 到图像底边这一块原图上按整幅处理的流程分割，返回其中触到底边、
    且落在这段列范围内的矿石（通常一颗；两颗挨得很近时可能两颗）。用于"抢先吹"：矿石还没过完，
    需要拿已看到的部分去分类。
    """
    img_h, img_w = _check_rgb(image)
    bg = resolve_background(bg, settings)
    pad = int(settings.erode_px) + int(settings.dilate_px) + 1
    xa, xb = max(0, int(x0) - pad), min(img_w, int(x1) + 1 + pad)
    ya = max(0, int(y0) - pad)
    if xb <= xa or ya >= img_h:
        return []
    roi = np.ascontiguousarray(image[ya:img_h, xa:xb])
    mask = _clean_mask(bg.exceeds_at(roi, settings.bg_threshold, xa), settings)
    margin = int(settings.margin_px)
    out: list[Particle] = []
    for comp in _find_components(mask, settings, roi):
        bx, by, bw, bh = comp.bbox
        if by + bh != roi.shape[0] or bx + xa < int(x0) or bx + xa + bw - 1 > int(x1):
            continue
        comp.bbox = (bx + xa, by + ya, bw, bh)
        comp.cx += xa
        comp.cy += ya
        out.append(
            Particle(
                bbox=comp.bbox,
                centroid_x=comp.cx,
                centroid_y=comp.cy,
                area=comp.area,
                trailing_y=img_h - 1,
                crop_rgba=_make_crop(image, comp, bg, margin),
                touches_top=(comp.bbox[1] == 0),
                touches_bottom=True,
                extra={"label": int(comp.label)},
            )
        )
    return out


def _fine_foreground(
    image: np.ndarray,
    bg: Background,
    thr: float,
    box: tuple[int, int, int, int],
    known: Sequence[_FinePatch],
    origin_line: int,
) -> np.ndarray:
    """原图 ``box = (x0, y0, x1, y1)`` 内的逐像素前景判定；上一幅图算过的部分直接取用。

    没过完的矿石每块都会再出现，只有新露出的行、和因为变宽而多出来的几列需要算。``known`` 里挑重叠
    面积最大的一块；它要盖住 ``box`` 的顶行（矿石只往下长），否则整块重算。结果与整块计算逐像素一致。
    """
    x0, y0, x1, y1 = box
    best: _FinePatch | None = None
    most = 0
    for p in known:
        top = p.line0 - origin_line
        rows = min(y1, top + p.fg.shape[0]) - y0
        cols = min(x1, p.x0 + p.fg.shape[1]) - max(x0, p.x0)
        if top <= y0 and rows > 0 and cols > 0 and rows * cols > most:
            best, most = p, rows * cols

    def compute(xa: int, ya: int, xb: int, yb: int) -> np.ndarray:
        return bg.exceeds_at(np.ascontiguousarray(image[ya:yb, xa:xb]), thr, xa)

    if best is None:
        return compute(x0, y0, x1, y1)
    dy = y0 - (best.line0 - origin_line)
    ym = min(y1, y0 + best.fg.shape[0] - dy)
    xa, xb = max(x0, best.x0), min(x1, best.x0 + best.fg.shape[1])
    out = np.empty((y1 - y0, x1 - x0), np.uint8)
    out[: ym - y0, xa - x0 : xb - x0] = best.fg[dy : dy + ym - y0, xa - best.x0 : xb - best.x0]
    if xa > x0:
        out[: ym - y0, : xa - x0] = compute(x0, y0, xa, ym)
    if xb < x1:
        out[: ym - y0, xb - x0 :] = compute(xb, y0, x1, ym)
    if ym < y1:
        out[ym - y0 :] = compute(x0, ym, x1, y1)
    return out


def _find_components_coarse(
    image: np.ndarray,
    bg: Background,
    settings: CaptureSettings,
    scale: int,
    *,
    skip_above: int | None = None,
    cache: CoarseCache | None = None,
    origin_line: int | None = None,
    lazy_bottom: bool = False,
    done: Sequence[DoneRegion] = (),
) -> list[_Component]:
    """先粗后细的连通域：缩小图上找候选区域 → 只在候选区域的原图上算掩码与连通域。

    1. 隔 ``scale`` 抽样得到缩小图，按同一个 ``bg_threshold`` 得到粗掩码，再膨胀
       ``ceil((erode + dilate) / scale) + 1`` 格，使它盖住原分辨率掩码可能出现的范围；
    2. 粗掩码的每个连通域是一个候选区域：膨胀后面积折算回原图仍小于 ``min_area_px`` 的丢弃；
       未膨胀的前景估计面积超过 ``COARSE_OVERSIZE_FACTOR × max_area_px`` 的丢弃（未开拆粘连时）；
    3. 候选区域的外接框向外多取 ``erode + dilate + 1`` 像素（形态学需要的上下文）作为 ROI，在原图上算
       距离 → 掩码，再与"本候选区域"相与（相邻候选区域的外接框可以重叠，但各算各的像素），
       最后复用 ``_find_components``。

    与整幅处理的差别：只有粗找时一个抽样点都没踩中的细碎前景（宽度不足 ``scale`` 像素的细丝、噪点）
    会被忽略；它们本来也过不了腐蚀或 ``min_area_px``。

    ``skip_above`` / ``cache`` / ``origin_line`` / ``lazy_bottom`` / ``done`` 见 :func:`segment`。
    """
    h, w = image.shape[:2]
    s = int(scale)
    raw = _coarse_raw(image, bg, settings, s, cache, origin_line)
    ctx = int(settings.erode_px) + int(settings.dilate_px)
    r = -(-ctx // s) + 1
    grown = cv2.dilate(raw, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8, ltype=cv2.CV_32S)
    if n <= 1:
        if cache is not None:
            cache.fine = []
        return []
    raw_count = np.bincount(labels[raw > 0], minlength=int(n))
    min_area = int(settings.min_area_px)
    oversize = COARSE_OVERSIZE_FACTOR * float(settings.max_area_px)
    pad = ctx + 1
    splitting = settings.split_touching or settings.split_concave
    thr = float(settings.bg_threshold)
    # 只有粗找缓存这一幅仍然有效（背景、阈值、宽度没变，行号接得上）时，细算过的才能接着用
    keep = cache is not None and origin_line is not None and cache.raw is not None
    known: list[_FinePatch] = cache.fine if keep and cache is not None else []
    first_line = 0 if origin_line is None else int(origin_line)
    fresh: list[_FinePatch] = []
    jobs: list[tuple[int, int, int, int, int]] = []
    for k in range(1, int(n)):
        cx, cy, cw, ch, carea = (int(v) for v in stats[k])
        if carea * s * s < min_area:
            continue
        if not splitting and raw_count[k] * s * s > oversize:
            continue
        if skip_above is not None and min(h, (cy + ch) * s) <= skip_above:
            continue  # 整个候选区域都在 skip_above 行之上：调用方本来就会丢弃，不必到原图上细算
        jobs.append((k, cx, cy, cw, ch))

    def fine(job: tuple[int, int, int, int, int]) -> _Component | list[_Component]:
        """一个候选区域到原图上细算：返回"只有大致位置"的一颗，或 ROI 内的连通域（已换成整图坐标）。"""
        k, cx, cy, cw, ch = job
        # 候选区域在原图上的范围（不含上下文）与 ROI（含上下文，夹在图内）
        ax0, ay0 = cx * s, cy * s
        ax1, ay1 = min(w, (cx + cw) * s), min(h, (cy + ch) * s)
        if lazy_bottom and not splitting and ay1 >= h:
            stub = _bottom_stub(
                image, bg, settings, labels, raw_count[k], k, (cx, cy, cw, ch), s, pad, skip_above
            )
            if stub is not None:
                return stub
        x0, y0 = max(0, ax0 - pad), max(0, ay0 - pad)
        x1, y1 = min(w, ax1 + pad), min(h, ay1 + pad)
        fg = _fine_foreground(image, bg, thr, (x0, y0, x1, y1), known, first_line)
        if keep and ay1 >= h:
            fresh.append(_FinePatch(x0, first_line + y0, fg))  # 触底的下一块还会再来
        mask = _clean_mask(fg, settings)
        own = cv2.compare(labels[cy : cy + ch, cx : cx + cw], k, cv2.CMP_EQ)
        own = cv2.resize(own, (cw * s, ch * s), interpolation=cv2.INTER_NEAREST)
        allow = np.zeros(mask.shape, np.uint8)
        allow[ay0 - y0 : ay1 - y0, ax0 - x0 : ax1 - x0] = own[: ay1 - ay0, : ax1 - ax0]
        mask = cv2.bitwise_and(mask, allow)  # 另存一份：mask 可能就是要留给下一块的 fg
        if splitting:
            _erase_done(mask, x0, y0, done)
        comps = _find_components(mask, settings, image[y0:y1, x0:x1])
        for c in comps:
            bx, by, bw, bh = c.bbox
            c.bbox = (bx + x0, by + y0, bw, bh)
            c.cx += x0
            c.cy += y0
        return comps

    # 几颗矿石同时出现时各算各的：OpenCV / numpy 在大块运算时不占解释器锁，多核能同时跑
    if len(jobs) >= 2 and FINE_WORKERS > 1:
        results = list(_fine_pool().map(fine, jobs))
    else:
        results = [fine(j) for j in jobs]
    if cache is not None:
        cache.fine = fresh
    out: list[_Component] = []
    base = 0
    for res in results:  # 编号按候选区域的顺序依次排，与逐个算时完全一样
        if isinstance(res, _Component):
            base += 1
            res.label = base
            out.append(res)
            continue
        top = 0
        for c in res:
            top = max(top, c.label, c.split_from or 0)
            c.label += base
            if c.split_from is not None:
                c.split_from += base
        base += top
        out.extend(res)
    return out


def _make_crop(image: np.ndarray, comp: _Component, bg: Background, margin: int) -> np.ndarray:
    """按 bbox 外扩 ``margin`` 裁切成 RGBA；越界部分 RGB 用背景填充、alpha=0；alpha 只含本连通域。"""
    img_h, img_w = image.shape[:2]
    x, y, w, h = comp.bbox
    x0, y0, x1, y1 = x - margin, y - margin, x + w + margin, y + h + margin
    alpha = np.zeros((h + 2 * margin, w + 2 * margin), np.uint8)
    alpha[margin : margin + h, margin : margin + w] = comp.mask
    alpha *= 255
    if x0 >= 0 and y0 >= 0 and x1 <= img_w and y1 <= img_h:
        # 常见情况：整个裁切框都在图内。用 OpenCV 一次铺好 RGB 再换上 alpha，比逐通道写快几倍
        crop = cv2.cvtColor(np.ascontiguousarray(image[y0:y1, x0:x1]), cv2.COLOR_RGB2RGBA)
        cv2.mixChannels([alpha], [crop], [0, 3])
        return crop
    crop = np.empty((h + 2 * margin, w + 2 * margin, 4), np.uint8)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x1, img_w), min(y1, img_h)
    crop[:, :, :3] = bg.row_rgb(x0, x1)[None, :, :]
    if sx1 > sx0 and sy1 > sy0:
        crop[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0, :3] = image[sy0:sy1, sx0:sx1]
    crop[:, :, 3] = alpha
    return crop


def ensure_crop(p: Particle) -> None:
    """``lazy_bottom`` 时没过完的矿石先不切图；要拿它去分类之前调用一次，把切图补上（已有的不动）。"""
    make = p.extra.pop("crop_later", None)
    if make is not None:
        p.crop_rgba = make()


def segment(
    image: np.ndarray,
    bg: Background | None,
    settings: CaptureSettings,
    *,
    coarse_scale: int | None = None,
    skip_above: int | None = None,
    coarse_cache: CoarseCache | None = None,
    origin_line: int | None = None,
    lazy_bottom: bool = False,
    done: Sequence[DoneRegion] = (),
) -> list[Particle]:
    """把一幅 RGB 图分割成矿石列表（流程见模块 docstring）。

    Args:
        image: ``(h, w, 3) uint8`` RGB。
        bg: 背景模型；``settings.bg_mode == "color"`` 时可为 None（用 ``settings.bg_color``），
            ``column`` 模式必须给出已学习的 ``ColumnBackground``。
        settings: 采集设置（阈值、形态学、面积过滤、margin、分水岭）。
        coarse_scale: 先粗后细的抽样间隔；``None`` = 自动（大图用 ``COARSE_SCALE``，小图整幅处理），
            ``1`` = 强制整幅处理。
        skip_above: 给出时，整体位于第 ``skip_above`` 行之上（``y + h <= skip_above``）的矿石可以不返回。
            运行时流水线传 ``overlap_used - 1``：这些矿石上一块已经处理过，拼接器本来就会丢弃，
            不必再为它们到原图上细算、切图。**是"可以不返回"而不是"保证不返回"**（与别的矿石落在同一个
            粗找候选区域里的仍会返回），调用方仍要按自己的规则去重。
        coarse_cache: 连续多块之间复用粗找结果的缓存，须同时给 ``origin_line``；只在走先粗后细时起作用。
        origin_line: ``image`` 第 0 行的全局行号（拼接器的 ``y_offset``），缓存靠它判断与上一幅图重叠多少行。
        lazy_bottom: True 时，触到图像底边、还没过完的矿石只给出粗找得到的**大致位置**，不到原图上细算：
            返回的 ``Particle`` 带 ``extra["stub"] = True``、``touches_bottom = True``，``bbox`` 是粗找的
            候选区域的列范围（左右各大几个像素、不会更小）、真实顶沿、图像底边，``crop_rgba`` 是空数组。运行时流水线用：
            这些矿石本块反正要留给下一块，每块都细算、切图是白费（矿石多时处理会跟不上）。
            需要它的图时用 :func:`segment_bottom_region` 细算。只在走先粗后细时起作用。
            开了拆粘连时仍要细算（不然不知道连着的几颗里哪颗过完了），外框、面积都是准的，只是触底的那些
            ``crop_rgba`` 先留空，需要时用 :func:`ensure_crop` 补。

        done: 已经处理过的矿石（拼接器的 ``done_regions``）。连成一片的矿石是一颗一颗过完的，开了拆粘连时
            先把处理过的从前景里扣掉，剩下的才拆：不必每块把整片重拆一遍，拆开的位置也不会前后不一。
            只在走先粗后细、且开了拆粘连时起作用。

    Returns:
        按 ``trailing_y`` 升序（同值按 x 升序）的 ``Particle`` 列表；``extra["label"]`` 为连通域编号，
        拆粘连得到的碎片另有 ``extra["split_from"]``（原连通域编号）。

    Raises:
        ValueError: 图像格式不对、背景缺失/未学习、图像宽度与列背景不一致。
    """
    t0 = time.perf_counter()
    img_h, img_w = _check_rgb(image)
    bg = resolve_background(bg, settings)
    scale = COARSE_SCALE if coarse_scale is None else int(coarse_scale)
    if coarse_scale is None and img_h * img_w < COARSE_MIN_PIXELS:
        scale = 1
    if scale > 1:
        if isinstance(bg, ColumnBackground) and bg.width != img_w:
            raise ValueError(f"图像宽度 {img_w} 与背景列数 {bg.width} 不一致，请重新学习背景")
        comps = _find_components_coarse(
            image,
            bg,
            settings,
            scale,
            skip_above=skip_above,
            cache=coarse_cache,
            origin_line=origin_line,
            lazy_bottom=lazy_bottom,
            done=done,
        )
    else:
        comps = _find_components(mask_from_distance(bg.distance(image), settings), settings, image)
        if skip_above is not None:
            # 拆出来的留着：它上一块可能还和别的矿石连着，由拼接器判断处理过没有
            comps = [
                c for c in comps if c.split_from is not None or c.bbox[1] + c.bbox[3] > skip_above
            ]
    margin = int(settings.margin_px)
    # 没过完的矿石这一块反正要留给下一块，先不切图；抢先吹要用时再切（见 ensure_crop）
    defer_crop = lazy_bottom and scale > 1

    particles: list[Particle] = []
    for comp in comps:
        _, y, _, h = comp.bbox
        extra: dict[str, Any] = {"label": int(comp.label)}
        if comp.split_from is not None:
            extra["split_from"] = int(comp.split_from)
        if comp.stub:
            extra["stub"] = True
            particles.append(
                Particle(
                    bbox=comp.bbox,
                    centroid_x=comp.cx,
                    centroid_y=comp.cy,
                    area=comp.area,
                    trailing_y=y + h - 1,
                    crop_rgba=np.zeros((0, 0, 4), np.uint8),
                    touches_top=(y == 0),
                    touches_bottom=True,
                    extra=extra,
                )
            )
            continue
        crop: np.ndarray
        if defer_crop and y + h == img_h:
            crop = np.zeros((0, 0, 4), np.uint8)
            extra["crop_later"] = partial(_make_crop, image, comp, bg, margin)
        else:
            crop = _make_crop(image, comp, bg, margin)
        particles.append(
            Particle(
                bbox=comp.bbox,
                centroid_x=comp.cx,
                centroid_y=comp.cy,
                area=comp.area,
                trailing_y=y + h - 1,
                crop_rgba=crop,
                touches_top=(y == 0),
                touches_bottom=(y + h == img_h),
                extra=extra,
            )
        )
    particles.sort(key=lambda p: (p.trailing_y, p.bbox[0]))
    log.debug(
        "分割完成",
        extra={
            "size": [img_w, img_h],
            "particles": len(particles),
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        },
    )
    return particles


# --------------------------------------------------------------------------------------
# 辅助：叠加绘制、统计
# --------------------------------------------------------------------------------------


def draw_overlay(
    image: np.ndarray,
    particles: Sequence[Particle],
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
) -> np.ndarray:
    """在 RGB 副本上画每颗矿石的 bbox 与编号（从 1 起；``extra["cls"]`` 存在时附带类别），返回副本。

    供 ``/capture/preview`` 与 snapshot overlay 使用；不修改输入。
    """
    _check_rgb(image)
    if thickness < 1:
        raise ValueError(f"thickness 必须 ≥ 1，得到 {thickness}")
    out = np.ascontiguousarray(image.copy())
    img_h, img_w = out.shape[:2]
    col = (int(color[0]), int(color[1]), int(color[2]))
    font_scale = max(0.4, 0.3 * thickness)
    for i, p in enumerate(particles, start=1):
        x, y, w, h = p.bbox
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), col, thickness)
        text = str(i)
        cls = p.extra.get("cls") if p.extra else None
        if cls is not None:
            text = f"{i}:{cls}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty = y - 4 if y - 4 - th >= 0 else min(img_h - 2, y + th + 4)
        tx = min(max(0, x), max(0, img_w - tw - 1))
        cv2.putText(
            out, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, col, thickness, cv2.LINE_AA
        )
    return out


def particle_stats(particles: Sequence[Particle]) -> dict[str, Any]:
    """``{"count", "area_min", "area_max", "area_mean"}``；空列表时面积项为 0。"""
    if not particles:
        return {"count": 0, "area_min": 0, "area_max": 0, "area_mean": 0.0}
    areas = np.array([p.area for p in particles], np.int64)
    return {
        "count": len(particles),
        "area_min": int(areas.min()),
        "area_max": int(areas.max()),
        "area_mean": round(float(areas.mean()), 1),
    }
