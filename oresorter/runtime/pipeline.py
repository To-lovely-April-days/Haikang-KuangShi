"""运行时流水线（docs/01 §4.2、§7.3）：采集线程 → 环形队列 → 处理线程（分割）→ 分类线程 → 发送线程。

- **acquire**：``camera.get_frame`` → 环形队列 ``deque(maxlen=queue_size)``（满则丢最旧并计 ``stats.on_dropped``）；
  连续 ``frame_timeout_s`` 无帧 → 置故障 ``CAMERA_{id}_TIMEOUT``（有帧后清除）；``CameraDisconnected`` →
  置故障 ``CAMERA_{id}_DISCONNECTED``，等待相机恢复后重新 ``start_stream`` 并让拼接器复位。
- **process**：``ChunkStitcher.process(frame, segment)`` → 颗粒，交给分类线程（capture 模式直接做完后半步）；
- **classify**（sort 模式）：``sink.handle(frame, particles)``。与下一块的分割同时进行，每块可用的时间由
  "分割 + 分类"放宽到两者中较慢的一个；按先后顺序处理、不丢已分割的块；
- 两种模式共通：sort 模式每块 ``stats.on_chunk``（capture 模式 **不写** ``ctx.stats``，采样不污染"自本次 start 以来"的
  分选累计）；处理异常只计数、记日志、继续下一块，连续 ≥ :data:`ERROR_FAULT_THRESHOLD` 次置故障
  ``PIPELINE_ERROR``（恢复后清除）；分类器连续 ≥ :data:`PREDICT_ERROR_FAULT_THRESHOLD` 块推理失败置故障
  ``CLASSIFIER_ERROR``（重新部署 / 替换分类器后清除），而不是静默不吹。
- **send**（sort 模式）：从发送队列取 ``EjectItem`` 批（一块一批）→ ``mcu.send_eject``，不等 ACK。

两种 ``ParticleSink``：

- :class:`ClassifySink`（分选）：预处理 → 分类器批量推理（按 ``infer_batch_max`` 分批）→ ``decide_batch`` →
  ``eject_items``；分类器可原子替换（``replace_classifier``），暂停时 ``set_blow_enabled(False)`` 只分类不吹；
- :class:`CaptureSink`（采样）：颗粒小图写入 ``SampleRepo``，每张回调 ``on_sample(sample_dict, count)``；
  达到上限（张数 / 帧数）或磁盘不足时置位 ``done``。

行号时间轴（docs/01 §5.5）：``start()`` **不会** 自行重置相机行号；SYNC + ``reset_line_counter`` 只在
``RuntimeService.start()``（stopped → running）一处完成，采样结束恢复分选流水线等场合以
``start(reset_lines=False)``（缺省）续用原行号。喷阀指令按时间下发（行号经 ``LineClock`` 换成时刻），不依赖行号零点。

``process_frame(frame)`` 是不起线程的同步路径（push → segment → sink），供测试与 ``cli replay`` 复用。
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from oresorter.camera.base import Camera, CameraDisconnected, CameraError, Frame
from oresorter.config import BlowParams, CaptureSettings, ValveParams
from oresorter.data.samples import SampleRepo, StoreError
from oresorter.log import get_logger
from oresorter.mcu.link import EjectItem, McuError
from oresorter.runtime.decision import (
    REASON_CLASS_NOT_SELECTED,
    REASON_EARLY,
    REASON_LOW_CONFIDENCE,
    REASON_NO_CLASSIFIER,
    REASON_SIZE_OUT_OF_RANGE,
    REASON_TRUNCATED,
    Decision,
    LineClock,
    ShapeWindow,
    blow_window,
    decide_batch,
    eject_items_counted,
    shape_windows,
    windows_to_items,
)
from oresorter.runtime.density import WINDOW_LINES, ChunkSample, DensityRecorder
from oresorter.runtime.neighbor import (
    NEIGHBOR_KEEP_S,
    PIECE_GAP_S,
    PIECE_MIN_S,
    NeighborPlanner,
    Unknown,
    blow_lanes,
    good_lanes,
)
from oresorter.runtime.scores import ScoreRecorder
from oresorter.vision.background import ColumnBackground, background_path, make_background
from oresorter.vision.nozzle import NozzleMap
from oresorter.vision.preprocess import shrink, to_tensor, to_tensor_batch
from oresorter.vision.segment import (
    COARSE_MIN_PIXELS,
    COARSE_SCALE,
    CoarseCache,
    Particle,
    ensure_crop,
    foreground_mask,
    segment,
    segment_bottom_region,
)
from oresorter.vision.stitch import ChunkStitcher

if TYPE_CHECKING:
    from oresorter.ml.infer import Classifier
    from oresorter.runtime.context import AppContext

log = get_logger(__name__)

ERROR_FAULT_THRESHOLD = 20
"""处理线程连续异常多少次置 ``PIPELINE_ERROR`` 故障。"""
WARN_INTERVAL_S = 5.0
"""同类告警（延迟超限、发送失败、分类器不可用）的最小间隔。"""
BG_ADAPT_SAVE_EVERY_S = 60.0
"""背景自适应开启时，列背景多久原子保存一次。"""
SEND_QUEUE_MAX = 64
"""发送队列最多积压的批数（一块一批）；满则丢最旧。"""
EARLY_MIN_LINES = 32
"""抢先吹：至少露出这么多行才判断（再少图太小，分类没有意义）。"""
EARLY_HEAD_TOL_LINES = 16
"""抢先吹：前后两次看到同一颗矿石时，头部行号允许的出入（分割边缘抖动）。"""
EARLY_KEEP_LINES = 8192
"""抢先吹记录最多保留到矿石头部离开这么多行之后（正常情况下整颗过完时就对上号删掉了）。"""
EARLY_MAX_RECORDS = 512
EARLY_EXTEND_GAP_S = 0.001
"""补发的尾巴比前一段的关阀时刻晚这么久开阀：两段不重叠，下位机按"到点开、到点关"各自执行也不会
把后一段提前关掉；1 ms 的间隙电磁阀来不及动作，气流不会断。"""
EARLY_EXTEND_MIN_S = 0.002
"""尾巴短于它就不补发了。"""
FULL_WIDTH_FRAC = 0.9
"""一块前景横着盖住喷头区这么大比例的宽度，就不是矿石，是画面和背景对不上（灯光变了、背景要重新学，
或相机刚开始采集时头几块图不正常）：不抢先吹，整块过完也不吹。否则全部喷头会同时开一次。"""
NEIGHBOR_PROTECT = frozenset({REASON_CLASS_NOT_SELECTED, REASON_LOW_CONFIDENCE, REASON_TRUNCATED})
SCORE_EXCLUDED = frozenset({REASON_TRUNCATED, REASON_SIZE_OUT_OF_RANGE})
"""分数记录：因为这些原因不吹的矿石，门槛怎么调都不吹，不进分数分布、只计数。"""
"""看邻居定宽窄：因为这些原因不吹的矿石算好料，吹气要让着它（粒度不在范围内的不算，见 ``runtime.neighbor``）。"""
LEAD_WINDOW = 200
"""喷阀指令提前量统计的滑动窗口（最近多少条指令）。"""
EJECT_SHIFT_MIN_S = 0.002
"""开阀时刻往后挪了之后剩下的吹气时间短于它，这条就不发了（电磁阀来不及动作）。"""
ACQUIRE_POLL_S = 0.25
"""采集线程单次 ``get_frame`` 的最大等待，保证 stop() 及时。"""
STOP_JOIN_S = 2.0
PIPELINE_ERROR_FAULT = "PIPELINE_ERROR"
CLASSIFIER_ERROR_FAULT = "CLASSIFIER_ERROR"
"""分类器连续推理失败的故障码（重新部署 / 替换分类器后清除）。"""
PREDICT_ERROR_FAULT_THRESHOLD = 20
"""分类器连续多少块推理失败置 ``CLASSIFIER_ERROR`` 故障。"""
HALF_RES_SCALE = 2
"""降像素处理（``capture.half_res``）时，处理图比相机出的图横竖各缩小几倍。"""


def proc_settings(settings: CaptureSettings, scale: int) -> CaptureSettings:
    """把按相机原像素填的分割参数换成"图缩小 ``scale`` 倍之后"的：长度除以倍数（往上取整）、面积除以倍数的平方。

    现场图核对过（默认腐蚀 1 / 膨胀 2 → 缩一半后 1 / 1）：找到的矿石一样，轮廓面积差约 2%。
    """
    scale = int(scale)
    if scale == 1:
        return settings

    def length(v: int) -> int:
        return -(-int(v) // scale)

    return settings.model_copy(
        update={
            "erode_px": length(settings.erode_px),
            "dilate_px": length(settings.dilate_px),
            "margin_px": length(settings.margin_px),
            "min_area_px": int(settings.min_area_px) // (scale * scale),
            "max_area_px": max(1, int(settings.max_area_px) // (scale * scale)),
        }
    )


class PipelineError(RuntimeError):
    """流水线无法启动/处理的基类。"""


class BackgroundUnavailable(PipelineError):
    """column 模式列背景未学习（``start`` 的 409 原因 ``BACKGROUND_NOT_LEARNED``）。"""


class CameraStreamError(PipelineError):
    """相机无法开始采集（``start`` 的 409 原因 ``CAMERA_DISCONNECTED``）。"""

    def __init__(self, camera_id: int, message: str):
        super().__init__(message)
        self.camera_id = int(camera_id)


def camera_fault_code(camera_id: int, kind: str) -> str:
    """``CAMERA_{id}_DISCONNECTED`` / ``CAMERA_{id}_TIMEOUT``。"""
    return f"CAMERA_{int(camera_id)}_{kind}"


class _RateLimitedLog:
    """同一 key 的告警每 ``interval`` 秒至多一条。"""

    def __init__(self, interval: float = WARN_INTERVAL_S):
        self._interval = interval
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            last = self._last.get(key)
            if last is not None and now - last < self._interval:
                return False
            self._last[key] = now
            return True


# --------------------------------------------------------------------------------------
# Sink
# --------------------------------------------------------------------------------------


@dataclass
class SinkResult:
    """一块的 sink 处理结果（统计用）。"""

    n_particles: int = 0
    blown: int = 0
    """决定吹气的颗粒数（暂停/禁吹时为 0）。"""
    per_class: dict[str, int] = field(default_factory=dict)
    eject: list[EjectItem] = field(default_factory=list)
    skipped: int = 0
    """决定吹但映射不到喷头（落在起止像素外）而跳过的数量。"""
    decisions: list[Decision] | None = None
    samples_added: int = 0
    early: int = 0
    """本块抢先吹（矿石没过完就先下发）的条数。"""


class ParticleSink(Protocol):
    """处理线程每块调用一次。"""

    def handle(self, frame: Frame, particles: list[Particle]) -> SinkResult: ...


@dataclass
class ChunkResult:
    """``process_frame`` 的返回：块元数据 + sink 结果 + 延迟。"""

    seq: int
    line_start: int
    particles: list[Particle]
    result: SinkResult
    latency_ms: float

    @property
    def eject(self) -> list[EjectItem]:
        return self.result.eject

    @property
    def decisions(self) -> list[Decision] | None:
        return self.result.decisions


@dataclass(slots=True)
class _EarlyRec:
    """一颗已经做过"抢先判断"的矿石：等它整颗过完时对上号，避免重复下发。"""

    x0: int
    x1: int
    head: int
    """头部全局行号。"""
    blow: bool
    t_close: float
    """已下发的那一段到什么时刻关阀（主机时钟，秒）；``blow=False`` 时无意义。"""
    first: int
    last: int
    cls: str = ""
    conf: float = 0.0
    sent: dict[int, float] | None = None
    """按形状吹时：已下发的每个喷头（全局号）到什么时刻关阀。"""
    score: float = 0.0
    """抢先判断时的分数（整颗过完后不再分类，分数记录用它）。"""


PREP_WORKERS = 4
_PREP_POOL: ThreadPoolExecutor | None = None


def _prep_pool() -> ThreadPoolExecutor:
    """分类前预处理用的线程池（整个进程共用一个，第一次用到时才建）。"""
    global _PREP_POOL
    if _PREP_POOL is None:
        _PREP_POOL = ThreadPoolExecutor(max_workers=PREP_WORKERS, thread_name_prefix="clf-prep")
    return _PREP_POOL


Refine = Callable[[Particle], list[Particle]]
"""把只有大致位置的未过完矿石（``extra["stub"]``）细算成带切图的矿石，坐标系与入参相同。"""


class ClassifySink:
    """分选 sink：分类 → 决策 → 喷阀条目。全部可变状态由一把锁保护，可在运行中热更新。

    Args:
        classifier: 已部署的分类器；None 时全部颗粒 ``reason=no_classifier``、不吹。
        nozzle_map: 该相机的喷头映射。
        blow: 吹气参数。
        valve: 取当前喷阀参数的函数（延时 / 提前量等可在运行中改，每块取一次）。
        line_rate_hz: 相机标称行频，行时钟起步用。
        offset_x: 相机 ``offset_x``（图像列号 + offset_x = 传感器坐标）。
        expand: 喷头区间向两侧各扩展个数。
        max_area_px: 粒度归一化面积上限（``capture.max_area_px``）。
        infer_batch_max: 单次送入分类器的最大颗粒数（预处理张量按此分批，限制内存峰值）。
        blow_truncated: 截断颗粒是否允许吹。
    """

    def __init__(
        self,
        classifier: Classifier | None,
        nozzle_map: NozzleMap,
        *,
        blow: BlowParams,
        valve: Callable[[], ValveParams],
        line_rate_hz: float,
        offset_x: int,
        expand: int = 0,
        max_area_px: int,
        infer_batch_max: int = 128,
        blow_truncated: bool = False,
    ):
        if infer_batch_max < 1:
            raise ValueError(f"infer_batch_max 必须 ≥ 1，得到 {infer_batch_max}")
        if max_area_px < 1:
            raise ValueError(f"max_area_px 必须 ≥ 1，得到 {max_area_px}")
        self._lock = threading.RLock()
        self._classifier = classifier
        self._nozzle_map = nozzle_map
        self._blow = blow
        self._valve = valve
        self.line_clock = LineClock(line_rate_hz)
        self._offset_x = int(offset_x)
        self._expand = int(expand)
        self._max_area_px = int(max_area_px)
        self._infer_batch_max = int(infer_batch_max)
        self._blow_truncated = bool(blow_truncated)
        self._blow_enabled = True
        self._warn = _RateLimitedLog()
        self.predict_errors = 0
        """累计推理失败块数。"""
        self.consecutive_predict_errors = 0
        """连续推理失败块数（成功一块即归零；替换分类器时归零）。"""
        self._early: list[_EarlyRec] = []
        # 最近每次分类的 (预处理毫秒, 推理毫秒, 张数)：只由处理线程写，统计时读一份快照
        self.predict_ms: deque[tuple[float, float, float]] = deque(maxlen=LEAD_WINDOW)
        self.early_sent = 0
        """累计抢先吹条数。"""
        self.early_extended = 0
        """其中整颗过完后又补发了一段尾巴的条数。"""
        self.full_width_skipped = 0
        """累计按"画面和背景对不上"处理、没有吹的前景块数（见 :data:`FULL_WIDTH_FRAC`）。"""
        self._neighbor = NeighborPlanner()
        self._neighbor_stale = False
        self._line_div = 1
        """处理图比相机出的图缩小了几倍（降像素处理）；按行数写的常数要除以它。"""
        self._scores: ScoreRecorder | None = None

    # ---- 热更新 ----
    def set_classifier(self, classifier: Classifier | None) -> Classifier | None:
        """原子替换分类器，返回旧实例（由调用方决定是否 close）；连续失败计数归零。"""
        with self._lock:
            old, self._classifier = self._classifier, classifier
            self.consecutive_predict_errors = 0
            return old

    @property
    def classifier(self) -> Classifier | None:
        with self._lock:
            return self._classifier

    def set_blow(self, blow: BlowParams) -> None:
        with self._lock:
            self._blow = blow
            scores = self._scores
        if scores is not None and scores.classes != tuple(blow.classes):
            scores.reset(blow.classes)  # 换了要吹的类别，之前的分数不再可比

    def start_scores(self, camera_id: int) -> ScoreRecorder:
        """新开一次分数记录（每次开始分选调一次），返回它供界面查询。"""
        with self._lock:
            self._scores = ScoreRecorder(camera_id, self._blow.classes)
            return self._scores

    def set_nozzle_map(self, nozzle_map: NozzleMap, *, offset_x: int, expand: int | None = None):
        with self._lock:
            self._nozzle_map = nozzle_map
            self._offset_x = int(offset_x)
            if expand is not None:
                self._expand = int(expand)
            self._neighbor_stale = True

    def set_proc_scale(self, scale: int, line_rate_hz: float) -> None:
        """处理图比相机出的图缩小了几倍（降像素处理时为 2）。只在没有运行时调用。

        倍数变了，行号和行频就都不是原来的了：行时钟重新起步（``line_rate_hz`` 是相机的标称行频），
        跨块留着的抢先吹记录、看邻居的记录都清掉。喷头映射和面积上限由调用方另外换成缩小后的。
        """
        scale = int(scale)
        if scale < 1:
            raise ValueError(f"缩小倍数必须 ≥ 1，得到 {scale}")
        with self._lock:
            if scale == self._line_div:
                return
            self._line_div = scale
            self.line_clock = LineClock(float(line_rate_hz) / scale)
            self._early = []
            self._neighbor_stale = True

    @property
    def neighbor_extended(self) -> int:
        """看邻居定宽窄：累计补发了多少段。"""
        return self._neighbor.extended

    def set_max_area_px(self, max_area_px: int) -> None:
        if max_area_px < 1:
            raise ValueError(f"max_area_px 必须 ≥ 1，得到 {max_area_px}")
        with self._lock:
            self._max_area_px = int(max_area_px)

    def set_blow_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._blow_enabled = bool(enabled)

    @property
    def blow_enabled(self) -> bool:
        with self._lock:
            return self._blow_enabled

    # ---- 处理 ----
    def _predict(self, clf: Classifier, particles: list[Particle]) -> tuple[np.ndarray, list[str]]:
        size = int(clf.image_size)
        chunks: list[np.ndarray] = []
        classes: list[str] = []
        prep_s = infer_s = 0.0
        for i in range(0, len(particles), self._infer_batch_max):
            crops = [p.crop_rgba for p in particles[i : i + self._infer_batch_max]]
            t0 = time.monotonic()
            if len(crops) >= 2:
                # 几张小图的预处理分到几个线程同时做（OpenCV 运算时不占解释器锁），结果与逐张做一样
                batch = np.stack(
                    list(_prep_pool().map(lambda c: to_tensor(c, size), crops)), axis=0
                )
            else:
                batch = to_tensor_batch(crops, size)
            t1 = time.monotonic()
            probs, classes = clf.predict(batch)
            prep_s += t1 - t0
            infer_s += time.monotonic() - t1
            chunks.append(np.asarray(probs, np.float32))
        self.predict_ms.append((prep_s * 1000.0, infer_s * 1000.0, float(len(particles))))
        return (np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]), classes

    @staticmethod
    def _record_scores(
        scores: ScoreRecorder,
        particles: Sequence[Particle],
        decisions: Sequence[Decision],
        enabled: bool,
    ) -> None:
        """把这一块每颗矿石的分数记下来（调整页的分数分布和门槛附近的小图用）。"""

        def crop_of(p: Particle) -> np.ndarray | None:
            ensure_crop(p)  # 抢先吹过的矿石整颗过完时没有再切图
            return p.crop_rgba

        for p, d in zip(particles, decisions, strict=True):
            if d.reason == REASON_NO_CLASSIFIER:
                continue
            if d.reason in SCORE_EXCLUDED:
                scores.add_excluded()
                continue
            scores.add(
                d.score,
                cls=d.cls,
                conf=d.conf,
                blown=bool(d.blow and enabled),
                crop=lambda p=p: crop_of(p),
            )

    @staticmethod
    def _spans_belt(nozzle_map: NozzleMap, x0: int, x1: int) -> bool:
        """列区间 ``[x0, x1]``（已加相机偏移）是否盖住了喷头区 :data:`FULL_WIDTH_FRAC` 以上的宽度。"""
        lo = max(min(x0, x1), nozzle_map.start_px)
        hi = min(max(x0, x1), nozzle_map.end_px - 1)
        return hi >= lo and (hi - lo + 1) >= FULL_WIDTH_FRAC * nozzle_map.valid_px

    def _note_full_width(self, frame: Frame, x0: int, x1: int) -> None:
        self.full_width_skipped += 1
        if self._warn.allow("full_width"):
            log.warning(
                "一块前景横跨整条皮带，按画面和背景对不上处理，不吹（检查灯光，或重新学背景）",
                extra={"camera": frame.camera_id, "seq": frame.seq, "x0": int(x0), "x1": int(x1)},
            )

    def _find_early(self, x0: int, x1: int, head: int, bottom: int) -> int | None:
        """在抢先吹记录里找与 ``[x0, x1]`` 列区间重叠、且头部行落在 ``[head − 容差, bottom]`` 内的那条。

        挨得近的两颗外框会互相重叠，符合条件的可能不止一条：取头部行最接近的（同一颗前后两次看到的
        头部几乎不变），一样近再取列重叠最多的。不能见到第一条就用，否则旁边那颗的"吹"会安到这颗头上。
        """
        best: int | None = None
        best_key = (0, 0)
        tol = -(-EARLY_HEAD_TOL_LINES // self._line_div)
        for k, rec in enumerate(self._early):
            overlap = min(rec.x1, x1) - max(rec.x0, x0) + 1
            if overlap <= 0 or not head - tol <= rec.head <= bottom:
                continue
            key = (abs(rec.head - head), -overlap)
            if best is None or key < best_key:
                best, best_key = k, key
        return best

    def handle(
        self,
        frame: Frame,
        particles: list[Particle],
        pending: Sequence[Particle] = (),
        refine: Refine | None = None,
    ) -> SinkResult:
        """分类 + 决策 + 喷阀映射；分类器不可用（正在切换/已关闭）时按 ``no_classifier`` 处理本块。

        ``pending`` 是还没过完相机的矿石（``ChunkStitcher.pending``）。``valve.early_ms > 0`` 时，其中
        （``valve.by_shape`` 时下面说的"一条"换成逐喷头的几条，补发也是每个喷头各补各的。）
        已露出 ``early_ms`` 以上的会按已看到的部分先判断一次（"抢先吹"）：判为吹就立刻下发
        "从头部吹到目前看到的位置（不短于 ``min_blow``）"，等整颗过完再按真实尾部补发一段
        （``fixed_blow > 0`` 时每颗吹固定时长，一条指令就吹完，不补发）。
        这样指令不必等矿石整颗过完相机，相机离喷嘴很近时才赶得上。抢先判为吹的不会被整颗的判断撤回，
        整颗过完时也不再分类一次（省一次推理，类别统计记抢先判断的那个类别）；
        抢先判为不吹的，整颗过完后仍按原来的流程再判一次。

        ``pending`` 里只有大致位置的矿石（分割时 ``lazy_bottom``）要先用 ``refine`` 细算出切图才能分类；
        没给 ``refine`` 时这些矿石不参与抢先吹。
        """
        with self._lock:
            clf = self._classifier
            blow = self._blow
            nozzle_map = self._nozzle_map
            offset_x, expand = self._offset_x, self._expand
            max_area_px = self._max_area_px
            enabled = self._blow_enabled
            blow_truncated = self._blow_truncated
            scores = self._scores
        self.line_clock.update(frame)  # 每块都喂，哪怕这一块没有颗粒
        valve = self._valve()
        line_time = self.line_clock.time_of
        # 过期的抢先吹记录（矿石早已离开处理窗口，或断块后再也等不到整颗）
        if self._early:
            floor = int(frame.line_start) - EARLY_KEEP_LINES
            self._early = [r for r in self._early if r.head >= floor][-EARLY_MAX_RECORDS:]
        with self._lock:
            stale, self._neighbor_stale = self._neighbor_stale, False
        nb: NeighborPlanner | None = None
        if enabled and valve.neighbor and valve.by_shape and valve.fixed_blow <= 0:
            nb = self._neighbor
        if (nb is None or stale) and not self._neighbor.idle:
            self._neighbor.reset()
        owners: dict[int, list[Particle]] = {}  # 细算过的未过完矿石 → 细算出来的几颗
        cands: list[Particle] = []
        if enabled and clf is not None and valve.early_ms > 0:
            early_lines = max(
                max(1, EARLY_MIN_LINES // self._line_div),
                int(valve.early_ms / 1000.0 * self.line_clock.rate),
            )
            for p in pending:
                head = int(p.extra.get("head_line", -1))
                if head < 0 or p.height < early_lines:
                    continue
                x0, x1 = p.x_range
                if self._find_early(x0, x1, head, head + p.height - 1) is not None:
                    continue
                if self._spans_belt(nozzle_map, x0 + offset_x, x1 + offset_x):
                    # 记一笔"不吹"：同一块后面每来一块图都不用再看，也只告警、计数一次
                    self._early.append(_EarlyRec(x0, x1, head, False, 0.0, 0, 0))
                    self._note_full_width(frame, x0, x1)
                    continue
                if not p.extra.get("stub"):
                    ensure_crop(p)
                    cands.append(p)
                    continue
                if refine is None:
                    continue
                parts = refine(p)
                if not parts:
                    # 细看之后没有成形的矿石（碎屑）：记一笔，免得每块都再细算一次
                    self._early.append(_EarlyRec(x0, x1, head, False, 0.0, 0, 0))
                    continue
                owners[id(p)] = parts
                for q in parts:
                    q.extra["seq"] = p.extra.get("seq")
                    q.extra["y_offset"] = p.extra.get("y_offset", 0)
                    q.extra["head_line"] = int(p.extra.get("y_offset", 0)) + q.bbox[1]
                    cands.append(q)
        n = len(particles)
        if nb is not None:
            unknown: list[Unknown] = []
            for p in pending:
                for q in owners.get(id(p), [p]):
                    head = int(q.extra.get("head_line", -1))
                    x0, x1 = q.x_range
                    span = nozzle_map.span(x0 + offset_x, x1 + offset_x, 0)
                    if head >= 0 and span is not None:
                        unknown.append((int(span[0]), int(span[1]), head, id(q)))
            nb.begin(
                int(frame.line_end),
                unknown,
                t_floor=line_time(int(frame.line_end)) + valve.delay / 1000.0 - NEIGHBOR_KEEP_S,
            )
        if n == 0 and not cands:
            if nb is None:
                return SinkResult(decisions=[])
            return SinkResult(
                decisions=[],
                eject=windows_to_items(
                    [(nozzle_map.to_global(z), a, b) for z, a, b in nb.finish(line_time, valve)]
                ),
            )
        # 整颗过完的先和抢先吹记录对号：抢先吹过的不再分类，只补尾巴
        matched: dict[int, _EarlyRec] = {}
        if enabled and self._early:
            for k, p in enumerate(particles):
                if p.trailing_line < 0:
                    continue
                x0, x1 = p.x_range
                tail = int(p.trailing_line)
                rec_i = self._find_early(x0, x1, tail - p.height + 1, tail)
                if rec_i is None:
                    continue
                rec = self._early.pop(rec_i)
                if rec.blow:
                    matched[k] = rec
        rest_p = [p for k, p in enumerate(particles) if k not in matched]
        everything = [*rest_p, *cands]
        all_decisions: list[Decision]
        if clf is None:
            all_decisions = [Decision.no_classifier() for _ in everything]
        elif not everything:
            all_decisions = []
        else:
            try:
                probs, classes = self._predict(clf, everything)
                all_decisions = decide_batch(
                    everything,
                    probs,
                    classes,
                    blow,
                    max_area_px=max_area_px,
                    blow_truncated=blow_truncated,
                )
                self.consecutive_predict_errors = 0
            except Exception as exc:
                # 分类器正在切换/已关闭（ClassifierUnavailable）或后端异常：本块不吹，不让流水线失败；
                # 连续失败由 Pipeline 计入 CLASSIFIER_ERROR 故障
                self.predict_errors += 1
                self.consecutive_predict_errors += 1
                if self._warn.allow("predict"):
                    log.warning(
                        "分类器推理失败，本块按未部署处理",
                        extra={"camera": frame.camera_id, "seq": frame.seq, "err": str(exc)},
                    )
                all_decisions = [Decision.no_classifier() for _ in everything]
        rest_d, early_decisions = all_decisions[: len(rest_p)], all_decisions[len(rest_p) :]
        # 横跨整条皮带的不是矿石：整块过完也不吹（按粒度不在范围内记，不进分数分布）
        for k, (p, d) in enumerate(zip(rest_p, rest_d, strict=True)):
            x0, x1 = p.x_range
            if d.blow and self._spans_belt(nozzle_map, x0 + offset_x, x1 + offset_x):
                self._note_full_width(frame, x0, x1)
                rest_d[k] = Decision(False, d.cls, d.conf, REASON_SIZE_OUT_OF_RANGE, d.score)
        if nb is not None:
            # 这一块判了不吹的先记下位置，要吹的才知道该让着谁
            for p, d in zip(rest_p, rest_d, strict=True):
                if d.reason in NEIGHBOR_PROTECT and p.trailing_line >= 0:
                    nb.add_good(
                        good_lanes(
                            p,
                            nozzle_map,
                            offset_x=offset_x,
                            head_line=int(p.trailing_line) - p.height + 1,
                        )
                    )

        def plan(p: Particle, head_line: int, owner: int | None = None):
            """看邻居：一颗要吹的矿石 → [(本机喷头号, 首行, 末行, 开阀时刻, 关阀时刻)]。"""
            assert nb is not None
            lanes = blow_lanes(p, nozzle_map, offset_x=offset_x, head_line=head_line, expand=expand)
            wins = nb.windows(lanes, line_time, valve, owner)
            return [(z, l0, l1, a, b) for (z, l0, l1), (_, a, b) in zip(lanes, wins, strict=True)]

        def send(z: int, t_open: float, t_close: float) -> list[ShapeWindow]:
            assert nb is not None
            return [(nozzle_map.to_global(z), a, b) for a, b in nb.commit(z, t_open, t_close)]

        items: list[EjectItem] = []
        early_sent = 0
        # 1) 抢先吹过的：真实尾部比已下发那段更晚就补一段
        decisions: list[Decision] = []
        rest_iter = iter(rest_d)
        for k, p in enumerate(particles):
            rec = matched.get(k)
            if rec is None:
                decisions.append(next(rest_iter))
                continue
            decisions.append(Decision(True, rec.cls, rec.conf, REASON_EARLY, rec.score))
            if nb is not None and rec.sent is not None:
                # 看邻居：没发过的喷头整段发，发过的只补更晚的那一段；后面那一侧留到下一块再看
                more = []
                tail = int(p.trailing_line)
                for z, l0, l1, t_o, t_c in plan(p, tail - p.height + 1):
                    done_until = rec.sent.get(nozzle_map.to_global(z))
                    if done_until is None:
                        more += send(z, t_o, t_c)
                    elif t_c - (done_until + PIECE_GAP_S) >= PIECE_MIN_S:
                        more += send(z, done_until + PIECE_GAP_S, t_c)
                    nb.track(z, l0, l1, t_c if done_until is None else max(t_c, done_until))
                if more:
                    items += windows_to_items(more)
                    self.early_extended += 1
                continue
            if valve.by_shape and rec.sent is not None:
                # 按形状：整颗的每个喷头各补各的——没发过的整段发，发过的只补比已发那段更晚的尾巴
                more: list[ShapeWindow] = []
                tail = int(p.trailing_line)
                for z, t_o, t_c in shape_windows(
                    p,
                    nozzle_map,
                    offset_x=offset_x,
                    head_line=tail - p.height + 1,
                    line_time=line_time,
                    valve=valve,
                    expand=expand,
                ):
                    done_until = rec.sent.get(z)
                    if done_until is None:
                        more.append((z, t_o, t_c))
                    elif valve.fixed_blow <= 0:
                        start = done_until + EARLY_EXTEND_GAP_S
                        if t_c - start >= EARLY_EXTEND_MIN_S:
                            more.append((z, start, t_c))
                if more:
                    items += windows_to_items(more)
                    self.early_extended += 1
                continue
            if valve.fixed_blow > 0:
                continue  # 固定时长：抢先那一条已经是全部
            t_close = line_time(int(p.trailing_line)) + valve.delay / 1000.0 + valve.lag / 1000.0
            start = rec.t_close + EARLY_EXTEND_GAP_S
            if t_close - start >= EARLY_EXTEND_MIN_S:
                items.append(
                    EjectItem(
                        t_open=start,
                        duration=min(t_close - start, valve.max_blow / 1000.0),
                        nozzle_first=rec.first,
                        nozzle_last=rec.last,
                    )
                )
                self.early_extended += 1
        # 2) 还没过完、露出够长的：按已看到的部分先判一次
        for p, d in zip(cands, early_decisions, strict=True):
            head = int(p.extra["head_line"])
            x0, x1 = p.x_range
            span = nozzle_map.global_span(x0 + offset_x, x1 + offset_x, expand) if d.blow else None
            if span is None:
                self._early.append(_EarlyRec(x0, x1, head, False, 0.0, 0, 0))
                continue
            if nb is not None:
                planned = plan(p, head, id(p))
                if planned:
                    for z, _, _, t_o, t_c in planned:
                        items += windows_to_items(send(z, t_o, t_c))
                    self._early.append(
                        _EarlyRec(
                            x0,
                            x1,
                            head,
                            True,
                            max(w[4] for w in planned),
                            int(span[0]),
                            int(span[1]),
                            d.cls,
                            d.conf,
                            {nozzle_map.to_global(w[0]): w[4] for w in planned},
                            d.score,
                        )
                    )
                    early_sent += 1
                    continue
            wins = (
                shape_windows(
                    p,
                    nozzle_map,
                    offset_x=offset_x,
                    head_line=head,
                    line_time=line_time,
                    valve=valve,
                    expand=expand,
                )
                if valve.by_shape
                else []
            )
            if wins:
                items += windows_to_items(wins)
                self._early.append(
                    _EarlyRec(
                        x0,
                        x1,
                        head,
                        True,
                        max(w[2] for w in wins),
                        int(span[0]),
                        int(span[1]),
                        d.cls,
                        d.conf,
                        {w[0]: w[2] for w in wins},
                        d.score,
                    )
                )
                early_sent += 1
                continue
            t_open, duration = blow_window(line_time(head), line_time(head + p.height - 1), valve)
            items.append(EjectItem(t_open, duration, int(span[0]), int(span[1])))
            self._early.append(
                _EarlyRec(
                    x0,
                    x1,
                    head,
                    True,
                    t_open + duration,
                    int(span[0]),
                    int(span[1]),
                    d.cls,
                    d.conf,
                    score=d.score,
                )
            )
            early_sent += 1
        self.early_sent += early_sent

        per_class: Counter[str] = Counter()
        for p, d in zip(particles, decisions, strict=True):
            if d.cls:
                per_class[d.cls] += 1
            p.extra["cls"] = d.cls
            p.extra["conf"] = round(float(d.conf), 4)
            p.extra["blow"] = bool(d.blow and enabled)
            p.extra["reason"] = d.reason
            p.extra["score"] = round(float(d.score), 4)
        if scores is not None:
            try:
                self._record_scores(scores, particles, decisions, enabled)
            except Exception:
                with self._lock:
                    if self._scores is scores:
                        self._scores = None
                log.warning("分数记录出错，本次运行不再记录", exc_info=True)
        if not enabled:
            return SinkResult(n_particles=n, per_class=dict(per_class), decisions=decisions)
        if nb is not None:
            rest_items, skipped = [], 0
            for p, d in zip(rest_p, rest_d, strict=True):
                if not d.blow:
                    continue
                tail = int(p.trailing_line)
                planned = plan(p, tail - p.height + 1) if tail >= 0 else []
                if not planned:
                    skipped += 1  # 没有全局行号，或完全落在喷头映射之外
                    continue
                wins: list[ShapeWindow] = []
                for z, l0, l1, t_o, t_c in planned:
                    wins += send(z, t_o, t_c)
                    nb.track(z, l0, l1, t_c)
                rest_items += windows_to_items(wins)
            # 上一块发出的：后面现在看清了，能放宽的补一段
            rest_items += windows_to_items(
                [(nozzle_map.to_global(z), a, b) for z, a, b in nb.finish(line_time, valve)]
            )
        else:
            rest_items, skipped = eject_items_counted(
                rest_p,
                rest_d,
                nozzle_map,
                offset_x=offset_x,
                line_time=line_time,
                valve=valve,
                expand=expand,
            )
        blown = sum(1 for d in decisions if d.blow)
        return SinkResult(
            n_particles=n,
            blown=blown,
            per_class=dict(per_class),
            eject=[*items, *rest_items],
            skipped=skipped,
            decisions=decisions,
            early=early_sent,
        )


OnSample = Callable[[dict[str, Any], int], None]


class CaptureSink:
    """采样 sink：把颗粒小图写入样本库。

    Args:
        repo: 目标模型的样本库。
        cls: 类别名。
        camera_id: 相机编号（写入样本元数据）。
        max_samples: 最多写入张数，达到后 ``done`` 置位（``stop_reason="max_samples"``）。
        max_frames: 最多处理块数（None 不限）。
        batch: 采集批次号（通常是任务 id）。
        on_sample: 每写入一张回调 ``(sample_dict, count)``。
        skip_truncated: 跳过被截断的颗粒（半颗矿石不进样本库）。
    """

    def __init__(
        self,
        repo: SampleRepo,
        cls: str,
        camera_id: int,
        *,
        max_samples: int,
        max_frames: int | None = None,
        batch: str | None = None,
        on_sample: OnSample | None = None,
        skip_truncated: bool = True,
    ):
        if max_samples < 1:
            raise ValueError(f"max_samples 必须 ≥ 1，得到 {max_samples}")
        if max_frames is not None and max_frames < 1:
            raise ValueError(f"max_frames 必须 ≥ 1，得到 {max_frames}")
        self.repo = repo
        self.cls = cls
        self.camera_id = int(camera_id)
        self.max_samples = int(max_samples)
        self.max_frames = int(max_frames) if max_frames is not None else None
        self.batch = batch
        self.on_sample = on_sample
        self.skip_truncated = bool(skip_truncated)
        self.done = threading.Event()
        self.stop_reason: str | None = None
        self.error: str | None = None
        self.count = 0
        self.frames = 0
        self.errors = 0
        self._lock = threading.Lock()

    def _finish(self, reason: str, error: str | None = None) -> None:
        if not self.done.is_set():
            self.stop_reason = reason
            self.error = error
            self.done.set()

    def handle(self, frame: Frame, particles: list[Particle]) -> SinkResult:
        """写入本块颗粒（直到达到上限）。磁盘不足 / 文件系统错误 → 结束采样并记录原因。"""
        with self._lock:
            if self.done.is_set():
                return SinkResult(n_particles=len(particles))
            self.frames += 1
            added = 0
            for p in particles:
                if self.count >= self.max_samples:
                    break
                if p.truncated and self.skip_truncated:
                    continue
                meta: dict[str, Any] = {
                    "camera_id": self.camera_id,
                    "bbox": [int(v) for v in p.bbox],
                    "area_px": int(p.area),
                    "trailing_line": int(p.trailing_line),
                    "seq": int(frame.seq),
                    "line_start": int(frame.line_start),
                    "batch": self.batch,
                }
                try:
                    sample = self.repo.add(self.cls, p.crop_rgba, meta)
                except StoreError as exc:
                    if exc.code in ("CONFLICT", "INTERNAL"):
                        log.error(
                            "采样终止：样本写入失败",
                            extra={"cls": self.cls, "code": exc.code, "err": exc.message},
                        )
                        self._finish("store_error", f"{exc.code}: {exc.message}")
                        break
                    self.errors += 1
                    log.warning("样本写入被拒绝，跳过", extra={"cls": self.cls, "err": exc.message})
                    continue
                self.count += 1
                added += 1
                if self.on_sample is not None:
                    try:
                        self.on_sample(sample.to_dict(), self.count)
                    except Exception:
                        log.exception("on_sample 回调异常")
            if self.count >= self.max_samples:
                self._finish("max_samples")
            elif self.max_frames is not None and self.frames >= self.max_frames:
                self._finish("max_frames")
            return SinkResult(n_particles=len(particles), samples_added=added)


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------


CLASSIFY_QUEUE_MAX = 2
"""分割完、等分类的块最多攒几块。攒多了没有用：分类跟不上时石头照样来不及吹。"""

MERGE_MAX_CHUNKS = 3
"""分选时处理线程一次最多把几块排着队的图接成一块处理。

矿石密集时一块图的处理时间会超过出图间隔，后面的块开始排队，排队的时间直接变成"吹气指令发晚了"。
逐块处理时每块都有一份固定开销，还没过完的矿石每块都要重新看一遍；接成一块，这些只做一次，
两三块的处理时间和一块差不多，积压很快消掉。不排队时取到的就是一块，行为和以前完全一样。"""


@dataclass(slots=True)
class _Segmented:
    """前半步（分割）交给后半步（分类）的一块。"""

    frame: Frame
    particles: list[Particle]
    pending: list[Particle]
    image: np.ndarray
    """处理图（拼接器缓冲区的视图；拿着它缓冲区就不会被改写）。"""
    settings: CaptureSettings
    bg: Any
    t_arrive: float
    """收到这一块的时刻（几块接成的取最早那块的）。"""
    t_start: float
    t_done: float
    coverage: float
    recovered: int


class Pipeline:
    """单台相机的流水线（线程分工见模块说明）。

    Args:
        ctx: 应用上下文（配置、故障表、统计、下位机、背景、分类器）。
        camera: 该流水线独占的相机。
        mode: ``"sort"``（分类 + 喷阀）或 ``"capture"``（采样，必须给 ``sink``）。
        sink: 自定义 sink；sort 模式缺省为 :class:`ClassifySink`。
        camera_index: 相机在配置列表中的序号（全局喷头编号用）；None 时自动查找。

    column 模式而列背景未学习时，构造不抛，``start()`` / ``process_frame()`` 抛 :class:`PipelineError`。
    """

    def __init__(
        self,
        ctx: AppContext,
        camera: Camera,
        *,
        mode: str = "sort",
        sink: ParticleSink | None = None,
        camera_index: int | None = None,
    ):
        if mode not in ("sort", "capture"):
            raise ValueError(f"mode 必须是 sort / capture，得到 {mode!r}")
        self.ctx = ctx
        self.camera = camera
        self.mode = mode
        cfg = ctx.cfg
        self.cam_cfg = cfg.camera(camera.id)
        ids = [c.id for c in cfg.cameras]
        self.camera_index = int(camera_index) if camera_index is not None else ids.index(camera.id)
        pcfg = cfg.pipeline
        self.frame_timeout_s = float(pcfg.frame_timeout_s)
        self.latency_warn_ms = float(pcfg.latency_warn_ms)
        self.queue_size = int(pcfg.queue_size)
        self.chunk_lines = int(self.cam_cfg.runtime_chunk_lines)
        # rolling：处理图放在滚动缓冲区里，不必每块整幅重拼；分类线程还拿着的不会被改写
        self.stitcher = ChunkStitcher(pcfg.overlap_lines, rolling=True)
        # 降像素处理：处理图比相机出的图横竖各缩小几倍。每次 start() 时按 capture.half_res 定下来，
        # 运行中不变；只有分选用，采样始终按原像素存。拼接、分割、分类、喷阀映射看到的都是缩小后的
        # 图和行号，换算集中在 _to_proc / _require_background / _sync_sink 三处。
        self._scale = 1
        self._offset_x = int(self.cam_cfg.offset_x)
        self._proc: tuple[CaptureSettings, Any] | None = None

        self._seg_lock = threading.RLock()
        self._settings: CaptureSettings = cfg.capture
        self._bg: ColumnBackground | Any = None
        self._bg_error: str | None = None
        self._resolve_background(cfg.capture)
        self._last_bg_save = time.monotonic()

        self.nozzle_map = NozzleMap.from_camera(self.cam_cfg, self.camera_index)
        if sink is None:
            if mode == "capture":
                raise ValueError("capture 模式必须提供 CaptureSink")
            sink = ClassifySink(
                ctx.classifier,
                self.nozzle_map,
                blow=cfg.blow,
                valve=lambda: ctx.cfg.valve,
                line_rate_hz=self.cam_cfg.line_rate_hz,
                offset_x=self.cam_cfg.offset_x,
                expand=pcfg.nozzle_expand,
                max_area_px=cfg.capture.max_area_px,
                infer_batch_max=pcfg.infer_batch_max,
            )
        self.sink: ParticleSink = sink

        # 线程与队列
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._running = False
        self._q_cond = threading.Condition()
        self._queue: deque[Frame] = deque(maxlen=self.queue_size)
        self._send_cond = threading.Condition()
        self._send_queue: deque[list[EjectItem]] = deque(maxlen=SEND_QUEUE_MAX)
        # 已分割、等分类的块（sort 模式）；先进先出、不丢
        self._cls_cond = threading.Condition()
        self._cls_queue: deque[_Segmented] = deque()
        self._err_lock = threading.Lock()
        self._latest_cond = threading.Condition()
        self._latest: Frame | None = None
        self._reset_pending = False
        self._warn = _RateLimitedLog()

        # 计数（原生 int 的读写在 GIL 下足够；只用于统计展示）
        self._queue_dropped = 0
        self._send_dropped = 0
        self._chunks = 0
        self._merged = 0
        self._errors = 0
        self._consecutive_errors = 0
        self._eject_sent = 0
        self._eject_failed = 0
        self._eject_skipped = 0
        self._blown_total = 0
        self._last_latency_ms = 0.0
        # 喷阀指令提前量（开阀时刻 − 交给串口的时刻，毫秒）：负数 = 发出时已经过了开阀时刻
        self._lead_ms: deque[float] = deque(maxlen=LEAD_WINDOW)
        self._lead_lock = threading.Lock()
        # 有矿石的块各环节耗时（毫秒）：(收到图到开始处理, 拼接+分割, 分类+决策)
        self._busy_ms: deque[tuple[float, float, float]] = deque(maxlen=LEAD_WINDOW)
        self._eject_late = 0
        self._eject_past_close = 0
        self._eject_shifted = 0
        self._eject_too_late = 0
        # 石头密度记录（只有 sort 模式；start 时建、stop 时收尾）
        self._density: DensityRecorder | None = None
        # 粗找结果在相邻块之间复用（只由处理线程读写）
        self._coarse_cache = CoarseCache()
        self._last_received_t: float | None = None
        self._last_processed_t: float | None = None
        self._timeout_fault = False
        self._error_fault = False
        self._classifier_fault = False
        self._apply_scale(self._wanted_scale())

    # ---- 降像素处理 ----
    @property
    def proc_scale(self) -> int:
        """处理图比相机出的图横竖各缩小了几倍（1 = 没缩）。"""
        return self._scale

    def _wanted_scale(self) -> int:
        """这次运行处理图该缩小几倍：分选且打开了降像素处理时是 2；做不了时告警并按原像素处理。"""
        if self.mode != "sort" or not self._settings.half_res:
            return 1
        scale = HALF_RES_SCALE
        reason: str | None = None
        if self.chunk_lines % scale:
            reason = f"每块行数 {self.chunk_lines} 不是 {scale} 的整数倍"
        else:
            try:
                self.nozzle_map.scaled(scale, self._offset_x)
            except ValueError as exc:
                reason = str(exc)
        if reason is not None:
            log.warning(
                "降像素处理已打开但用不了，按原像素处理",
                extra={"camera": self.camera.id, "reason": reason},
            )
            return 1
        return scale

    def _apply_scale(self, scale: int) -> None:
        """换处理图的缩小倍数（只在没有运行时调用）：拼接器、粗找缓存、缩小后的参数和背景、sink 的坐标都跟着换。"""
        scale = int(scale)
        if scale == self._scale:
            return
        self._scale = scale
        self.stitcher = ChunkStitcher(
            int(self.ctx.cfg.pipeline.overlap_lines) // scale, rolling=True
        )
        self._coarse_cache.reset()
        with self._seg_lock:
            self._proc = None
        self._sync_sink()

    def _sync_sink(self, expand: int | None = None) -> None:
        """把喷头映射、面积上限、行频按当前的缩小倍数交给分选 sink。"""
        if not isinstance(self.sink, ClassifySink):
            return
        s = self._scale
        if s == 1:
            self.sink.set_nozzle_map(self.nozzle_map, offset_x=self._offset_x, expand=expand)
        else:
            # 缩小后的映射表直接按处理图的列号查，offset_x 已经算在里面
            self.sink.set_nozzle_map(
                self.nozzle_map.scaled(s, self._offset_x), offset_x=0, expand=expand
            )
        self.sink.set_max_area_px(max(1, int(self._settings.max_area_px) // (s * s)))
        self.sink.set_proc_scale(s, self.cam_cfg.line_rate_hz)

    def _to_proc(self, frame: Frame) -> Frame:
        """相机出的一块 → 处理用的一块：降像素处理时图横竖各缩小、行号跟着除，其余不变。"""
        s = self._scale
        if s == 1:
            return frame
        return Frame(
            seq=frame.seq,
            line_start=int(frame.line_start) // s,
            image=shrink(frame.image, s),
            ts=frame.ts,
            camera_id=frame.camera_id,
            chunks=frame.chunks,
        )

    # ---- 背景 ----
    def _resolve_background(self, settings: CaptureSettings) -> None:
        self._proc = None
        try:
            self._bg = make_background(settings, self.ctx.backgrounds.get(self.camera.id))
            self._bg_error = None
        except ValueError as exc:
            self._bg = None
            self._bg_error = f"{exc}（请先学习相机 {self.camera.id} 的背景，或改用固定颜色背景）"

    def _require_background(self) -> tuple[CaptureSettings, Any]:
        """分割用的参数和背景。降像素处理时是换算成缩小后的那一份（算一次，参数或背景变了再重算）。"""
        with self._seg_lock:
            if self._bg is None:
                raise BackgroundUnavailable(self._bg_error or "背景不可用")
            if self._scale == 1:
                return self._settings, self._bg
            if self._proc is None:
                bg = self._bg
                if isinstance(bg, ColumnBackground):
                    bg = bg.shrunk(self._scale)
                self._proc = (proc_settings(self._settings, self._scale), bg)
            return self._proc

    def update_capture_settings(self, settings: CaptureSettings) -> None:
        """热更新分割参数（PUT /params/capture）。column 模式背景缺失时抛 :class:`BackgroundUnavailable`，旧参数保留。"""
        with self._seg_lock:
            try:
                bg = make_background(settings, self.ctx.backgrounds.get(self.camera.id))
            except ValueError as exc:
                raise BackgroundUnavailable(str(exc)) from exc
            self._settings = settings
            self._bg = bg
            self._bg_error = None
            self._proc = None
        if isinstance(self.sink, ClassifySink):
            # half_res 改了要到下次 start() 才换倍数；面积上限按当前倍数换算
            self.sink.set_max_area_px(
                max(1, int(settings.max_area_px) // (self._scale * self._scale))
            )

    # ---- 热更新（sort）----
    def replace_classifier(
        self, classifier: Classifier | None, *, close_old: bool = False
    ) -> Classifier | None:
        """原子切换分类器；返回旧实例。``close_old=True`` 时顺手关闭旧实例（等在飞的推理结束）。"""
        if not isinstance(self.sink, ClassifySink):
            return None
        old = self.sink.set_classifier(classifier)
        if close_old and old is not None and old is not classifier:
            try:
                old.close()
            except Exception:
                log.exception("关闭旧分类器失败")
        return old

    def set_blow_enabled(self, enabled: bool) -> None:
        """暂停时关吹（继续分类与统计），恢复时开吹。capture 模式无操作。"""
        if isinstance(self.sink, ClassifySink):
            self.sink.set_blow_enabled(enabled)

    @property
    def blow_enabled(self) -> bool:
        return self.sink.blow_enabled if isinstance(self.sink, ClassifySink) else False

    def update_blow(self, blow: BlowParams) -> None:
        if isinstance(self.sink, ClassifySink):
            self.sink.set_blow(blow)

    def update_nozzle_map(
        self, nozzle_map: NozzleMap, *, offset_x: int, expand: int | None = None
    ) -> None:
        """起始/结束像素或 offset_x 变化后热更新喷头映射。"""
        if self._scale > 1:
            try:
                nozzle_map.scaled(self._scale, int(offset_x))
            except ValueError as exc:
                # 缩小后分不开喷头：这次运行仍用旧的映射，下次 start() 会改回按原像素处理
                log.error(
                    "新的喷头映射在降像素处理下用不了，本次运行不更新",
                    extra={"camera": self.camera.id, "err": str(exc)},
                )
                return
        self.nozzle_map = nozzle_map
        self._offset_x = int(offset_x)
        self._sync_sink(expand)

    # ---- 生命周期 ----
    @property
    def running(self) -> bool:
        return self._running

    def start(self, *, reset_lines: bool = False) -> None:
        """``start_stream`` → 启动线程。重复调用无操作。

        Args:
            reset_lines: True 时先 ``camera.reset_line_counter()``。**缺省不重置**：行号零点必须与下位机
                SYNC 同时建立（docs/01 §5.5），由 ``RuntimeService.start()`` 负责；采样结束恢复分选流水线
                等场合续用原行号。

        Raises:
            BackgroundUnavailable: column 模式列背景未学习。
            CameraStreamError: 相机无法开始采集（同时置故障 ``CAMERA_{id}_DISCONNECTED``）。
        """
        if self._running:
            return
        self._apply_scale(self._wanted_scale())
        self._require_background()
        clf = self.sink.classifier if isinstance(self.sink, ClassifySink) else None
        if clf is not None and int(getattr(clf, "proc_scale", 1)) != self._scale:
            log.warning(
                "模型训练时用的像素和现在处理用的不一样，识别可能变差，建议重新训练",
                extra={
                    "camera": self.camera.id,
                    "model_proc_scale": int(getattr(clf, "proc_scale", 1)),
                    "proc_scale": self._scale,
                },
            )
        try:
            if reset_lines:
                self.camera.reset_line_counter()
            self.camera.start_stream(self.chunk_lines)
        except CameraError as exc:
            self.ctx.faults.set(camera_fault_code(self.camera.id, "DISCONNECTED"), str(exc))
            raise CameraStreamError(
                self.camera.id, f"相机 {self.camera.id} 无法开始采集: {exc}"
            ) from exc
        self._stop.clear()
        self._reset_pending = False
        self.stitcher.reset()
        self._coarse_cache.reset()
        with self._lead_lock:
            self._lead_ms.clear()
            self._busy_ms.clear()
            self._eject_late = 0
            self._eject_past_close = 0
            self._eject_shifted = 0
            self._eject_too_late = 0
        with self._q_cond:
            self._queue.clear()
        with self._send_cond:
            self._send_queue.clear()
        with self._cls_cond:
            self._cls_queue.clear()
        self._last_received_t = None
        self._last_processed_t = None
        self._consecutive_errors = 0
        if self.mode == "sort":
            self._start_density()
            if isinstance(self.sink, ClassifySink):
                self.ctx.scores[self.camera.id] = self.sink.start_scores(self.camera.id)
        prefix = f"pipe{self.camera.id}"
        self._threads = [
            threading.Thread(target=self._acquire_loop, name=f"{prefix}-acquire", daemon=True),
            threading.Thread(target=self._process_loop, name=f"{prefix}-process", daemon=True),
        ]
        if self.mode == "sort":
            self._threads.append(
                threading.Thread(target=self._classify_loop, name=f"{prefix}-classify", daemon=True)
            )
            self._threads.append(
                threading.Thread(target=self._send_loop, name=f"{prefix}-send", daemon=True)
            )
        self._running = True
        for t in self._threads:
            t.start()
        log.info(
            "流水线启动",
            extra={
                "camera": self.camera.id,
                "mode": self.mode,
                "chunk_lines": self.chunk_lines,
                "proc_scale": self._scale,
            },
        )

    def stop(self, timeout: float = STOP_JOIN_S) -> bool:
        """停止线程、停止相机流、清空队列；返回是否全部线程在 ``timeout`` 内退出。可重复调用。"""
        was_running = self._running
        self._running = False
        self._stop.set()
        with self._q_cond:
            self._q_cond.notify_all()
        with self._send_cond:
            self._send_cond.notify_all()
        with self._cls_cond:
            self._cls_cond.notify_all()
        with self._latest_cond:
            self._latest_cond.notify_all()
        try:
            self.camera.stop_stream()
        except Exception:
            log.exception("停止相机流异常", extra={"camera": self.camera.id})
        me = threading.current_thread()
        deadline = time.monotonic() + max(0.0, timeout)
        threads, self._threads = self._threads, []
        for t in threads:
            if t is me:
                continue
            t.join(max(0.0, deadline - time.monotonic()))
        alive = [t.name for t in threads if t.is_alive() and t is not me]
        density, self._density = self._density, None
        if density is not None:
            density.close()
        with self._q_cond:
            self._queue.clear()
        with self._send_cond:
            self._send_queue.clear()
        with self._cls_cond:
            self._cls_queue.clear()
        if alive:
            log.error("流水线线程未能在时限内退出", extra={"threads": alive})
        if was_running:
            log.info("流水线停止", extra={"camera": self.camera.id, "mode": self.mode})
        return not alive

    # ---- 石头密度 ----
    def _start_density(self) -> None:
        """新开一次密度记录；失败只告警，不影响分选。"""
        try:
            self._density = DensityRecorder(
                self.ctx.data_dir / "density",
                self.camera.id,
                chunk_lines=self.chunk_lines // self._scale,
                line_rate_hz=self.cam_cfg.line_rate_hz / self._scale,
                window_lines=WINDOW_LINES // self._scale,
                min_free_mb=self.ctx.cfg.system.min_free_disk_mb,
            )
            self.ctx.density[self.camera.id] = self._density
        except Exception as exc:
            self._density = None
            log.warning("密度记录无法启动", extra={"camera": self.camera.id, "err": str(exc)})

    def _coverage(self, frame: Frame, particles: list[Particle]) -> float:
        """这一块里石头占皮带的比例（起止像素之间）。"""
        h, w = frame.image.shape[:2]
        s = self._scale
        x0 = max(0, (self.cam_cfg.start_px - self.cam_cfg.offset_x) // s)
        x1 = min(w, -(-(self.cam_cfg.end_px - self.cam_cfg.offset_x) // s))
        cov = self._coarse_cache.coverage(h, x0, x1)
        if cov is None:  # 小图不走粗找：用这一块处理完的矿石面积估计
            cov = min(1.0, sum(p.area for p in particles) / max(1, h * (x1 - x0)))
        return cov

    # ---- 预览 ----
    @property
    def latest_frame(self) -> Frame | None:
        """最近收到的一块（采集线程写入），供预览/快照。"""
        with self._latest_cond:
            return self._latest

    def wait_frame(self, after: Frame | None, timeout: float) -> Frame | None:
        """等待一块与 ``after`` 不同的新帧；超时或流水线停止返回 None。"""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._latest_cond:
            while True:
                cur = self._latest
                if cur is not None and cur is not after:
                    return cur
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._stop.is_set():
                    return None
                self._latest_cond.wait(remaining)

    def _set_latest(self, frame: Frame) -> None:
        with self._latest_cond:
            self._latest = frame
            self._latest_cond.notify_all()

    def collect_lines(self, lines: int, timeout: float) -> list[Frame]:
        """从运行中的流水线收集 **行号连续** 的块，直到累计 ≥ ``lines`` 行或超时（运行中快照用）。

        从最近一块开始累计，之后等待新块；遇到断块（``line_start`` 不接 / 宽度变化）丢弃已累计的重新开始。
        返回已收集到的块（超时 / 流水线未运行时可能不足 ``lines`` 行，甚至为空），调用方自行拼接与裁剪。
        """
        lines = max(1, int(lines))
        deadline = time.monotonic() + max(0.0, float(timeout))
        frames: list[Frame] = []
        total = 0
        last: Frame | None = None
        while total < lines and self._running:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            cur = self.latest_frame if last is None else None
            f = cur if cur is not None else self.wait_frame(last, remaining)
            if f is None:
                break
            last = f
            if frames and (f.line_start != frames[-1].line_end or f.width != frames[-1].width):
                frames, total = [], 0
            frames.append(f)
            total += f.lines
        return frames

    # ---- 同步处理 ----
    def process_frame(self, frame: Frame) -> ChunkResult:
        """同步处理一块：拼接 → 分割 → sink → 统计；sort 模式的喷阀条目在发送线程不在跑时直接下发。

        只有 sort 模式写 ``ctx.stats``（docs/03 §3 的"自本次 start 以来"累计）；capture 模式的计数见 ``stats()``。

        Raises:
            BackgroundUnavailable: 背景不可用。
            其它异常原样抛出（线程路径会捕获并计数）。
        """
        return self._finish_chunk(self._segment_chunk(frame))

    def _take_frames(self) -> list[Frame]:
        """从采集队列取下一块；分选时把后面已经排着队、接得上的几块一起取走（调用方持有 ``_q_cond``）。"""
        group = [self._queue.popleft()]
        if self.mode != "sort":
            return group
        while self._queue and len(group) < MERGE_MAX_CHUNKS:
            last, nxt = group[-1], self._queue[0]
            if (
                nxt.chunks != 1
                or last.chunks != 1
                or nxt.seq != last.seq + 1
                or nxt.line_start != last.line_end
                or nxt.image.shape[1:] != last.image.shape[1:]
                or nxt.camera_id != last.camera_id
            ):
                break
            group.append(self._queue.popleft())
        return group

    @staticmethod
    def _join_frames(group: list[Frame]) -> Frame:
        """把接得上的几块接成一块（见 ``MERGE_MAX_CHUNKS``）；只有一块时原样返回。"""
        if len(group) == 1:
            return group[0]
        last = group[-1]
        return Frame(
            seq=last.seq,
            line_start=group[0].line_start,
            image=np.concatenate([f.image for f in group], axis=0),
            ts=last.ts,
            camera_id=last.camera_id,
            chunks=len(group),
        )

    def _segment_chunk(self, frame: Frame, arrived: float | None = None) -> _Segmented:
        """前半步：拼接 + 分割 + 去重。后半步要用、而下一块会改掉的东西都在这里取好。

        ``arrived``：收到这一块的时刻，几块接成一块时是最早那块的（排队时间从它算起）；不给时用 ``frame.ts``。
        降像素处理时先把这一块缩小，往后（包括返回值里的 ``frame``）都是缩小后的图和行号。
        """
        frame = self._to_proc(frame)
        scale = self._scale
        settings, bg = self._require_background()
        adapt = isinstance(bg, ColumnBackground) and settings.bg_adapt_rate > 0

        proc: list[np.ndarray] = []

        def seg(image: np.ndarray) -> list[Particle]:
            # 重叠区里上一块已经处理过的矿石不再细算；空皮带时只算新来的那一块（见 CoarseCache）。
            # 背景自适应会原地改背景，粗找缓存就不能用了。
            used = self.stitcher.overlap_used
            proc.append(image)
            if adapt:
                self._coarse_cache.reset()
            # 走不走"先粗后细"按相机原图的大小定：缩小后的图像素少了，但矿石照样只占一小部分
            big = image.shape[0] * image.shape[1] * scale * scale >= COARSE_MIN_PIXELS
            parts = segment(
                image,
                bg,
                settings,
                coarse_scale=COARSE_SCALE if scale > 1 and big else None,
                skip_above=used - 1 if used > 0 else None,
                coarse_cache=self._coarse_cache,
                origin_line=self.stitcher.y_offset,
                lazy_bottom=True,  # 还没过完的矿石只定位、不细算：它们这一块反正要留给下一块
                done=self.stitcher.done_regions,
            )
            if adapt:
                self._adapt_background(image, bg, settings)
            return parts

        t_start = time.monotonic()
        particles = self.stitcher.process(frame, seg)
        t_done = time.monotonic()
        return _Segmented(
            frame=frame,
            particles=particles,
            pending=self.stitcher.pending,
            image=proc[0],
            settings=settings,
            bg=bg,
            t_arrive=float(frame.ts) if arrived is None else float(arrived),
            t_start=t_start,
            t_done=t_done,
            coverage=self._coverage(frame, particles) if self._density is not None else 0.0,
            recovered=self.stitcher.recovered,
        )

    def _finish_chunk(self, sg: _Segmented) -> ChunkResult:
        """后半步：分类 + 决策 + 下发 + 统计。必须按块的先后顺序调用（抢先吹靠它对号）。"""
        frame, particles = sg.frame, sg.particles
        t_begin = time.monotonic()
        if isinstance(self.sink, ClassifySink):

            def refine(p: Particle) -> list[Particle]:
                x, y, w, _ = p.bbox
                return segment_bottom_region(sg.image, sg.bg, sg.settings, x, x + w - 1, y)

            res = self.sink.handle(frame, particles, sg.pending, refine)
        else:
            res = self.sink.handle(frame, particles)
        now = time.monotonic()
        # 排队 = 收到图到开始分割 + 分割完到开始分类
        ms = (
            (sg.t_start - sg.t_arrive + t_begin - sg.t_done) * 1000.0,
            (sg.t_done - sg.t_start) * 1000.0,
            (now - t_begin) * 1000.0,
        )
        if particles or res.eject:
            # 只记有矿石的块：空块占绝大多数，混在一起看不出有矿石时到底花了多久
            with self._lead_lock:
                self._busy_ms.append(ms)
        latency_ms = max(0.0, (now - sg.t_arrive) * 1000.0)
        if self.mode == "sort":
            self.ctx.stats.on_chunk(
                latency_ms, res.n_particles, res.blown, res.per_class or None, chunks=frame.chunks
            )
        if isinstance(self.sink, ClassifySink):
            self._update_classifier_fault(self.sink.consecutive_predict_errors)
        self._eject_skipped += res.skipped
        self._blown_total += res.blown
        if res.eject:
            self._dispatch_eject(res.eject)
        self._chunks += max(1, frame.chunks)
        if frame.chunks > 1:
            self._merged += 1
        self._last_latency_ms = latency_ms
        self._last_processed_t = now
        if latency_ms > self.latency_warn_ms and self._warn.allow("latency"):
            log.warning(
                "块处理延迟超限",
                extra={
                    "camera": self.camera.id,
                    "seq": frame.seq,
                    "latency_ms": round(latency_ms, 1),
                    "warn_ms": self.latency_warn_ms,
                    "queue_len": len(self._queue),
                },
            )
        density = self._density
        if density is not None:  # 放在喷阀指令发出之后
            try:
                density.add(
                    frame,
                    ChunkSample(
                        time.monotonic(),
                        sg.coverage,
                        len(particles),
                        res.blown,
                        *ms,
                        self._queue_dropped,
                        self._eject_late,
                        sg.recovered,
                        max(1, frame.chunks),
                    ),
                )
            except Exception:
                self._density = None
                density.close(0.0)
                log.warning("密度记录出错，本次运行不再记录", exc_info=True)
        return ChunkResult(
            seq=int(frame.seq),
            line_start=int(frame.line_start),
            particles=particles,
            result=res,
            latency_ms=latency_ms,
        )

    def _update_classifier_fault(self, consecutive_errors: int) -> None:
        """分类器连续 ≥ 阈值块推理失败 → 置 ``CLASSIFIER_ERROR``（进入 fault 停机）；恢复成功一块即清除。"""
        if consecutive_errors >= PREDICT_ERROR_FAULT_THRESHOLD:
            if not self._classifier_fault:
                self._classifier_fault = True
                self.ctx.faults.set(
                    CLASSIFIER_ERROR_FAULT,
                    f"相机 {self.camera.id} 分类器连续 {consecutive_errors} 块推理失败，已停止分选",
                )
        elif consecutive_errors == 0 and self._classifier_fault:
            self._classifier_fault = False
            self.ctx.faults.clear(CLASSIFIER_ERROR_FAULT)

    def _adapt_background(
        self, image: np.ndarray, bg: ColumnBackground, settings: CaptureSettings
    ) -> None:
        try:
            mask = foreground_mask(image, bg, settings)
            bg.adapt(image, mask, float(settings.bg_adapt_rate))
        except ValueError as exc:
            if self._warn.allow("adapt"):
                log.warning("背景自适应失败", extra={"camera": self.camera.id, "err": str(exc)})
            return
        if self._scale > 1:
            return  # 降像素处理时改的是缩小后的那一份背景，只在本次运行里用，不存盘
        now = time.monotonic()
        if now - self._last_bg_save >= BG_ADAPT_SAVE_EVERY_S:
            self._last_bg_save = now
            try:
                bg.save(background_path(self.ctx.data_dir, self.camera.id))
                self.ctx.state_store.update(bg_version=self.ctx.state_store.state.bg_version + 1)
            except Exception:
                log.exception("保存自适应背景失败", extra={"camera": self.camera.id})

    # ---- 发送 ----
    def _dispatch_eject(self, items: list[EjectItem]) -> None:
        if self._running and self.mode == "sort":
            with self._send_cond:
                if len(self._send_queue) >= SEND_QUEUE_MAX:
                    self._send_queue.popleft()
                    self._send_dropped += 1
                self._send_queue.append(list(items))
                self._send_cond.notify()
        else:
            self._send_batch(items)

    def _send_batch(self, items: list[EjectItem]) -> None:
        """把一批喷阀指令交给下位机链路。

        来不及的（开阀时刻离写出那一刻不到 ``valve.send_margin``）不原样发：现场的阀板固件收到
        开阀时刻已过的指令会整条丢弃，所以把开阀时刻挪到"此刻 + ``send_margin``"、关阀时刻不变再发：
        少吹前面一小段，好过整条不吹；挪完剩不到 ``EJECT_SHIFT_MIN_S`` 的不发。

        "此刻"取的是串口真正轮到这一批的时候（``send_eject`` 的 ``prepare`` 回调）：从这里到写出之间
        可能要等上一帧的应答（心跳约 3 ms），在这里算就把那段等待漏掉了。提前量统计仍按交给链路时、
        原来的开阀时刻算。
        """
        margin = self.ctx.cfg.valve.send_margin / 1000.0
        now = time.monotonic()
        alive: list[EjectItem] = []
        with self._lead_lock:
            for it in items:
                lead = (it.t_open - now) * 1000.0
                self._lead_ms.append(lead)
                if lead < 0:
                    self._eject_late += 1
                    if it.t_open + it.duration <= now:
                        self._eject_past_close += 1
                # 现在就已经剩不下的，等到写出时只会更少：不用去碰下位机
                if it.t_open + it.duration - (now + margin) < EJECT_SHIFT_MIN_S:
                    self._eject_too_late += 1
                else:
                    alive.append(it)
        if not alive:
            return
        sent: list[EjectItem] = []

        def fit(batch: list[EjectItem]) -> list[EjectItem]:
            sent[:] = self._fit_to_now(batch, margin)
            return sent

        try:
            self.ctx.mcu.send_eject(alive, prepare=fit)
            self._eject_sent += len(sent)
        except (McuError, OSError) as exc:
            n = len(sent) or len(alive)
            self._eject_failed += n
            if self._warn.allow("send"):
                log.warning("喷阀批发送失败", extra={"n": n, "err": str(exc)})
        except Exception:
            self._eject_failed += len(sent) or len(alive)
            log.exception("喷阀批发送异常")

    def _fit_to_now(self, items: list[EjectItem], margin: float) -> list[EjectItem]:
        """按此刻修正一批指令：开阀时刻离现在不到 ``margin`` 秒的往后挪，剩不下的去掉（并计数）。"""
        floor = time.monotonic() + margin
        out: list[EjectItem] = []
        shifted = too_late = 0
        for it in items:
            if it.t_open >= floor:
                out.append(it)
                continue
            left = it.t_open + it.duration - floor
            if left < EJECT_SHIFT_MIN_S:
                too_late += 1
                continue
            shifted += 1
            out.append(EjectItem(floor, left, it.nozzle_first, it.nozzle_last))
        if shifted or too_late:
            with self._lead_lock:
                self._eject_shifted += shifted
                self._eject_too_late += too_late
        return out

    # ---- 线程 ----
    def _acquire_loop(self) -> None:
        cam = self.camera
        poll = min(ACQUIRE_POLL_S, self.frame_timeout_s)
        last_t = time.monotonic()
        while not self._stop.is_set():
            try:
                frame = cam.get_frame(poll)
            except CameraDisconnected as exc:
                self._handle_disconnect(str(exc))
                last_t = time.monotonic()
                continue
            except Exception as exc:
                self._errors += 1
                if self._warn.allow("acquire"):
                    log.exception("采集异常", extra={"camera": cam.id, "err": str(exc)})
                self._stop.wait(0.1)
                continue
            now = time.monotonic()
            if frame is None:
                if (
                    not self._timeout_fault
                    and now - last_t > self.frame_timeout_s
                    and cam.connected
                ):
                    self._timeout_fault = True
                    self.ctx.faults.set(
                        camera_fault_code(cam.id, "TIMEOUT"),
                        f"相机 {cam.id} 超过 {self.frame_timeout_s:.1f}s 无帧",
                    )
                continue
            last_t = now
            self._last_received_t = now
            if self._timeout_fault:
                self._timeout_fault = False
                self.ctx.faults.clear(camera_fault_code(cam.id, "TIMEOUT"))
            self._set_latest(frame)
            with self._q_cond:
                if len(self._queue) >= self.queue_size:
                    self._queue.popleft()
                    self._queue_dropped += 1
                    if self.mode == "sort":
                        self.ctx.stats.on_dropped(1)
                self._queue.append(frame)
                self._q_cond.notify()

    def _handle_disconnect(self, reason: str) -> None:
        """相机掉线：置故障，等待恢复后重新开流并让拼接器复位。"""
        cam = self.camera
        code = camera_fault_code(cam.id, "DISCONNECTED")
        self.ctx.faults.set(code, reason)
        self._reset_pending = True
        with self._q_cond:
            self._queue.clear()
        while not self._stop.is_set():
            if cam.connected:
                try:
                    cam.start_stream(self.chunk_lines)
                except CameraError as exc:
                    log.warning(
                        "相机恢复后开流失败，重试", extra={"camera": cam.id, "err": str(exc)}
                    )
                    self._stop.wait(0.5)
                    continue
                self.ctx.faults.clear(code)
                log.info("相机恢复，重新开始采集", extra={"camera": cam.id})
                return
            self._stop.wait(0.1)

    def _process_loop(self) -> None:
        """处理线程。sort 模式只做前半步（拼接 + 分割），结果交给分类线程；capture 模式两步都做。"""
        split = self.mode == "sort"
        while not self._stop.is_set():
            with self._q_cond:
                while not self._queue and not self._stop.is_set():
                    self._q_cond.wait(0.2)
                if self._stop.is_set():
                    return
                group = self._take_frames()
            frame = self._join_frames(group)
            if self._reset_pending:
                self._reset_pending = False
                self.stitcher.reset()
            try:
                if not split:
                    self.process_frame(frame)
                else:
                    seg = self._segment_chunk(frame, group[0].ts)
            except Exception as exc:
                self._chunk_failed(frame, exc)
                continue
            if not split:
                self._chunk_ok()
                continue
            with self._cls_cond:
                # 分类跟不上时在这里等：积压留在采集队列里，由它按"丢最旧"处理，已分割的块不丢
                while len(self._cls_queue) >= CLASSIFY_QUEUE_MAX and not self._stop.is_set():
                    self._cls_cond.wait(0.2)
                if self._stop.is_set():
                    return
                self._cls_queue.append(seg)
                self._cls_cond.notify_all()
            del seg  # 不拿着处理图不放，拼接器才能重用缓冲区

    def _classify_loop(self) -> None:
        """分类线程（sort 模式）：按先后顺序做后半步，与下一块的分割同时进行。"""
        while not self._stop.is_set():
            with self._cls_cond:
                while not self._cls_queue and not self._stop.is_set():
                    self._cls_cond.wait(0.2)
                if self._stop.is_set():
                    return
                seg = self._cls_queue.popleft()
                self._cls_cond.notify_all()
            try:
                self._finish_chunk(seg)
            except Exception as exc:
                self._chunk_failed(seg.frame, exc)
            else:
                self._chunk_ok()
            del seg

    def _chunk_failed(self, frame: Frame, exc: Exception) -> None:
        """一块处理失败：计数、限频记日志，连续太多次置故障。处理线程与分类线程都会调。"""
        with self._err_lock:
            self._errors += 1
            self._consecutive_errors += 1
            n = self._consecutive_errors
            raise_fault = n >= ERROR_FAULT_THRESHOLD and not self._error_fault
            if raise_fault:
                self._error_fault = True
        if self._warn.allow("process"):
            log.error(
                "块处理异常，跳过该块",
                extra={"camera": self.camera.id, "seq": frame.seq, "err": str(exc)},
                exc_info=exc,
            )
        if raise_fault:
            self.ctx.faults.set(
                PIPELINE_ERROR_FAULT,
                f"相机 {self.camera.id} 流水线连续 {n} 块处理失败: {exc}",
            )

    def _chunk_ok(self) -> None:
        """一块完整处理成功：清连续失败计数与故障。"""
        with self._err_lock:
            self._consecutive_errors = 0
            clear, self._error_fault = self._error_fault, False
        if clear:
            self.ctx.faults.clear(PIPELINE_ERROR_FAULT)

    def _send_loop(self) -> None:
        while not self._stop.is_set():
            with self._send_cond:
                while not self._send_queue and not self._stop.is_set():
                    self._send_cond.wait(0.2)
                if self._stop.is_set():
                    return
                items = self._send_queue.popleft()
            self._send_batch(items)

    def _lead_stats(self) -> dict[str, Any]:
        """最近 ``LEAD_WINDOW`` 条喷阀指令的提前量（毫秒）与累计迟到条数。

        提前量 = 开阀时刻 − 指令交给串口的时刻；还要再减去串口传输（约 3 ms）才是阀板收到时的余量。
        ``eject_late``：发出时已过开阀时刻；``eject_past_close``：连关阀时刻都过了（阀板只能丢弃）。
        ``eject_shifted``：来不及、把开阀时刻往后挪了再发的条数（只吹到后半段）；
        ``eject_too_late``：挪了也剩不下多少、没有发的条数。
        """
        with self._lead_lock:
            leads = sorted(self._lead_ms)
            late, past = self._eject_late, self._eject_past_close
            shifted, too_late = self._eject_shifted, self._eject_too_late
            busy = list(self._busy_ms)
        out: dict[str, Any] = {
            "eject_late": late,
            "eject_past_close": past,
            "eject_shifted": shifted,
            "eject_too_late": too_late,
            "lead_ms_min": None,
            "lead_ms_p50": None,
            "lead_ms_max": None,
        }
        if leads:
            out["lead_ms_min"] = round(leads[0], 1)
            out["lead_ms_p50"] = round(leads[len(leads) // 2], 1)
            out["lead_ms_max"] = round(leads[-1], 1)
        # 有矿石的块各环节耗时：[中位数, 最大值]，毫秒
        for k, name in enumerate(("busy_wait_ms", "busy_segment_ms", "busy_classify_ms")):
            vals = sorted(b[k] for b in busy)
            out[name] = [round(vals[len(vals) // 2], 1), round(vals[-1], 1)] if vals else None
        return out

    # ---- 健康与统计 ----
    def healthy(self) -> bool:
        """喂狗用的健康判定：未运行视为健康；运行中要求线程都活着，且处理线程没有"收到块却长时间不处理"。

        相机断线 / 无帧（设备问题，由重连与故障表反映）不算流水线不健康；判定窗口
        ``max(2 × frame_timeout_s, 5)`` 秒。
        """
        if not self._running:
            return True
        if any(not t.is_alive() for t in self._threads):
            return False
        recv, done = self._last_received_t, self._last_processed_t
        if recv is None:
            return True
        window = max(2.0 * self.frame_timeout_s, 5.0)
        if done is None:
            return (time.monotonic() - recv) < window
        # 收到块的时刻远晚于最近一次处理完成 → 处理线程卡住
        return (recv - done) < window

    def stats(self) -> dict[str, Any]:
        """拼接器统计 + 队列长度 + 处理/发送计数（全部原生类型）。"""
        d: dict[str, Any] = dict(self.stitcher.stats())
        with self._q_cond:
            qlen = len(self._queue)
        with self._send_cond:
            slen = len(self._send_queue)
        d.update(
            {
                "camera_id": self.camera.id,
                "mode": self.mode,
                "running": self._running,
                "queue_len": qlen,
                "queue_dropped": self._queue_dropped,
                "send_queue_len": slen,
                "send_dropped": self._send_dropped,
                "chunks": self._chunks,
                "chunks_merged": self._merged,
                "errors": self._errors,
                "consecutive_errors": self._consecutive_errors,
                "blown": self._blown_total,
                "eject_sent": self._eject_sent,
                "eject_failed": self._eject_failed,
                "eject_skipped": self._eject_skipped,
                "last_latency_ms": round(self._last_latency_ms, 2),
                "blow_enabled": self.blow_enabled,
                "chunk_lines": self.chunk_lines,
                "proc_scale": self._scale,
                "coarse_cache_hits": self._coarse_cache.hits,
                "coarse_cache_misses": self._coarse_cache.misses,
            }
        )
        d.update(self._lead_stats())
        if isinstance(self.sink, ClassifySink):
            d["predict_errors"] = self.sink.predict_errors
            d["early_sent"] = self.sink.early_sent
            d["early_extended"] = self.sink.early_extended
            d["full_width_skipped"] = self.sink.full_width_skipped
            d["neighbor_extended"] = self.sink.neighbor_extended
            pm = list(self.sink.predict_ms)
            for k, name in enumerate(("classify_prep_ms", "classify_infer_ms", "classify_batch")):
                vals = sorted(v[k] for v in pm)
                d[name] = [round(vals[len(vals) // 2], 1), round(vals[-1], 1)] if vals else None
            clf = self.sink.classifier
            d["classifier_backend"] = str(getattr(clf, "backend", "")) if clf is not None else None
            d["model_proc_scale"] = int(getattr(clf, "proc_scale", 1)) if clf is not None else None
            d["line_rate_est"] = round(self.sink.line_clock.rate * self._scale, 1)
            d["consecutive_predict_errors"] = self.sink.consecutive_predict_errors
        if isinstance(self.sink, CaptureSink):
            d["samples"] = self.sink.count
        return d

    def __repr__(self) -> str:  # pragma: no cover
        return f"Pipeline(camera={self.camera.id}, mode={self.mode}, running={self._running})"
