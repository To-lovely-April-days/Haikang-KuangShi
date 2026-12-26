"""石头密度自动记录：分选时顺带记下皮带占用率、各环节耗时和最密的几幅画面（docs/01 §7.5）。

用途：现场判断"漏石头"是不是因为石头太密、处理跟不上，并攒下密集画面供以后改进拆分。

不影响分选速度的做法：

- 处理线程每块只调一次 :meth:`DensityRecorder.add`：占用率取自分割时本来就算好的粗掩码，画面只存引用
  （每块画面本来就是独立的数组），不拷贝、不写盘；
- 汇总、压缩图片、写文件都在单独的后台线程里做，Linux 上把这个线程的优先级调低；
- 记录过程中的任何异常只记日志、停止记录，不影响分选。

文件在 ``{data_dir}/density/``：``run000012_cam1.csv``（每秒一行）、``run000012_cam1.json``（汇总）、
``run000012_cam1_occ037_0003.jpg``（最密的画面，``occ`` 后面是占用率百分数）。按运行序号而不是时间命名：
算力盒断网时钟表不准，不能靠时间排先后。
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np

from oresorter.camera.base import Frame
from oresorter.fsutil import (
    atomic_write_bytes,
    atomic_write_json,
    disk_free_mb,
    ensure_dir,
    read_json,
)
from oresorter.log import get_logger

log = get_logger(__name__)

WINDOW_LINES = 1024
"""占用率按最近这么多行平均（与一幅处理图的高度相当），存下来的画面也是这么高。"""

BUCKETS = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40)
"""按占用率分段统计的各段下限（最后一段到 100%）。"""

LEVEL_MID = 0.10
LEVEL_HIGH = 0.25
"""界面上"适中 / 密"的分界。先按经验定的，待现场数据校准。"""

IMAGE_EVERY_S = 20.0
"""每隔多久存一幅画面（取这段时间里最密的那幅）。"""

IMAGE_MIN_OCCUPANCY = 0.05
"""占用率低于它的画面不存（空皮带没有用）。"""

IMAGES_PER_RUN = 30
"""每次运行最多留几幅；满了以后新的更密才换掉最稀的那幅。"""

KEEP_RUNS = 30
"""每台相机保留最近几次运行的记录。"""

KEEP_IMAGE_RUNS = 4
"""每台相机保留最近几次运行的画面（画面占地方）。"""

JPEG_QUALITY = 92

CSV_HEADER = (
    "time,elapsed_s,chunks,occupancy_pct,occupancy_max_pct,stones,blown,"
    "wait_ms,wait_ms_max,segment_ms,segment_ms_max,classify_ms,classify_ms_max,"
    "dropped,eject_late,recovered\n"
)

_NAME = re.compile(r"^run(\d{6})_cam(\d+)(?:_occ(\d{3})_\d{4})?\.(csv|json|jpg)$")


class ChunkSample(NamedTuple):
    """处理线程每块交过来的数字。``dropped / late / recovered`` 是累计值。

    ``chunks``：这一块由几块相机原始块接成（处理跟不上时流水线会合并处理）。块数、时长按它算；
    ``segment_ms`` / ``classify_ms`` 是这几块一起处理用的时间，``wait_ms`` 是其中最早一块等的时间。
    """

    t: float
    coverage: float
    stones: int
    blown: int
    wait_ms: float
    segment_ms: float
    classify_ms: float
    dropped: int
    late: int
    recovered: int
    chunks: int = 1


def level_of(occupancy: float) -> str:
    """占用率 → ``empty / low / mid / high``。"""
    if occupancy < 0.005:
        return "empty"
    if occupancy < LEVEL_MID:
        return "low"
    return "mid" if occupancy < LEVEL_HIGH else "high"


def _run_files(root: Path, camera_id: int) -> dict[int, list[Path]]:
    """该相机的全部记录文件，按运行序号分组。"""
    out: dict[int, list[Path]] = {}
    if not root.is_dir():
        return out
    for p in root.iterdir():
        m = _NAME.match(p.name)
        if m and int(m.group(2)) == camera_id:
            out.setdefault(int(m.group(1)), []).append(p)
    return out


def latest_files(root: Path, camera_id: int) -> list[Path]:
    """最近一次运行的全部文件（按文件名排序）；没有记录时为空。"""
    runs = _run_files(root, camera_id)
    return sorted(runs[max(runs)]) if runs else []


def latest_summary(root: Path, camera_id: int) -> dict[str, Any] | None:
    """磁盘上最近一次运行的汇总（服务重启后用）；没有或读不出时返回 None。"""
    for p in latest_files(root, camera_id):
        if p.suffix == ".json":
            data = read_json(p, None)
            if isinstance(data, dict):
                return {**data, "running": False}
    return None


def empty_summary(camera_id: int) -> dict[str, Any]:
    """从没运行过时的汇总：字段与 :meth:`DensityRecorder.summary` 相同，全为 0。"""
    return {
        "camera_id": camera_id,
        "run_no": 0,
        "running": False,
        "started_at": None,
        "elapsed_s": 0.0,
        "occupancy_pct": 0.0,
        "level": "empty",
        "occupancy_1min_pct": 0.0,
        "occupancy_max_pct": 0.0,
        "budget_ms": 0.0,
        "dropped": 0,
        "eject_late": 0,
        "recovered": 0,
        "images": 0,
        "failed": False,
        "buckets": [],
    }


class _Bucket:
    """一个占用率分段的累计。"""

    __slots__ = ("chunks", "dropped", "late", "maxs", "over", "seconds", "stones", "sums")

    def __init__(self) -> None:
        self.chunks = self.over = self.stones = self.dropped = self.late = 0
        self.seconds = 0.0
        self.sums = [0.0, 0.0, 0.0]
        self.maxs = [0.0, 0.0, 0.0]

    def add(self, s: ChunkSample, period_s: float, dropped: int, late: int) -> None:
        n = max(1, s.chunks)
        self.chunks += n
        self.seconds += period_s * n
        self.stones += s.stones
        self.dropped += dropped
        self.late += late
        # 两步同时进行，看慢的那步；几块一起处理的，可用时间也是几块的
        if max(s.segment_ms, s.classify_ms) > period_s * 1000.0 * n:
            self.over += n
        # 平均值按原始块数算：一起处理的几块都等了这么久，处理时间则是几块合计
        for k, v in enumerate((s.wait_ms * n, s.segment_ms, s.classify_ms)):
            self.sums[k] += v
        for k, v in enumerate((s.wait_ms, s.segment_ms, s.classify_ms)):
            self.maxs[k] = max(self.maxs[k], v)

    def to_dict(self, lo: float, hi: float) -> dict[str, Any]:
        n = max(1, self.chunks)
        wait, seg, cls = (
            [round(a / n, 1), round(b, 1)] for a, b in zip(self.sums, self.maxs, strict=True)
        )
        return {
            "from_pct": round(lo * 100),
            "to_pct": round(hi * 100),
            "seconds": round(self.seconds, 1),
            "chunks": self.chunks,
            "stones": self.stones,
            "wait_ms": wait,
            "segment_ms": seg,
            "classify_ms": cls,
            "over_budget_pct": round(100.0 * self.over / n, 1),
            "dropped": self.dropped,
            "eject_late": self.late,
        }


class DensityRecorder:
    """一次分选运行的密度记录。``add`` 由处理线程调用，其余工作在自己的后台线程里。

    Args:
        root: 存放目录（不存在则创建）。
        camera_id: 相机编号。
        chunk_lines / line_rate_hz: 每块行数与行频，用来算"每块画面有多少时间可用"。
        window_lines: 占用率按最近多少行平均、存下来的画面多高（降像素处理时行数减半，传一半）。
        min_free_mb: 磁盘剩余低于它时不再写文件（汇总仍在内存里更新）。
    """

    def __init__(
        self,
        root: Path,
        camera_id: int,
        *,
        chunk_lines: int,
        line_rate_hz: float,
        window_lines: int = WINDOW_LINES,
        min_free_mb: float = 0.0,
        tick_s: float = 1.0,
        image_every_s: float = IMAGE_EVERY_S,
    ) -> None:
        self.root = ensure_dir(root)
        self.camera_id = int(camera_id)
        self.period_s = chunk_lines / max(1.0, float(line_rate_hz))
        self.window_lines = max(1, int(window_lines))
        self.min_free_mb = float(min_free_mb)
        self.tick_s = float(tick_s)
        self.image_every_s = float(image_every_s)
        runs = _run_files(self.root, self.camera_id)
        self.run_no = max(runs, default=0) + 1
        self._prefix = f"run{self.run_no:06d}_cam{self.camera_id}"
        self.started_at = datetime.now().astimezone().isoformat(timespec="seconds")
        self._t0 = time.monotonic()

        # 处理线程写、后台线程取
        self._samples: deque[ChunkSample] = deque(maxlen=8192)
        self._recent: deque[tuple[Frame, float]] = deque(
            maxlen=max(1, self.window_lines // max(1, int(chunk_lines)))
        )
        self._best_lock = threading.Lock()
        self._best: tuple[float, tuple[Frame, ...]] | None = None
        self.failed = False

        # 只由后台线程写（summary 读时加锁）
        self._lock = threading.Lock()
        self._buckets = [_Bucket() for _ in BUCKETS]
        self._window: deque[float] = deque(maxlen=self._recent.maxlen)
        self._minute: deque[tuple[float, float]] = deque(maxlen=60)
        self._now = 0.0
        self._max = 0.0
        self._last: ChunkSample | None = None
        self._totals = [0, 0, 0]
        self._images: list[tuple[float, Path]] = []
        self._image_seq = 0
        self._last_image_t = time.monotonic()
        self._closed = False

        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name=f"density{self.camera_id}", daemon=True
        )
        self._thread.start()

    # ---- 处理线程 ----
    def add(self, frame: Frame, sample: ChunkSample) -> None:
        """交一块的数字和画面引用；只做几次加法，不拷贝、不等锁（后台取图时才有极短的锁）。"""
        if self.failed:
            return
        self._samples.append(sample)
        rec = self._recent
        if rec and rec[-1][0].seq + max(1, frame.chunks) != frame.seq:
            rec.clear()  # 断块：前后接不上，不能拼成一幅
        rec.append((frame, sample.coverage))
        if len(rec) == rec.maxlen:
            occ = sum(c for _, c in rec) / len(rec)
            best = self._best
            if occ >= IMAGE_MIN_OCCUPANCY and (best is None or occ > best[0]):
                with self._best_lock:
                    self._best = (occ, tuple(f for f, _ in rec))

    # ---- 后台线程 ----
    def _loop(self) -> None:
        if sys.platform.startswith("linux"):
            try:  # Linux 的 nice 值按线程生效：让分选优先
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
            except OSError:
                log.debug("调低密度记录线程优先级失败", exc_info=True)
        try:
            self._prune()
            last_json = time.monotonic()
            while True:
                stopping = self._stop.wait(self.tick_s)
                row = self._aggregate()
                can_write = disk_free_mb(self.root) > self.min_free_mb
                if row and can_write:
                    self._write_row(row)
                now = time.monotonic()
                if can_write and (stopping or now - self._last_image_t >= self.image_every_s):
                    self._last_image_t = now
                    self._save_best()
                if can_write and (stopping or now - last_json >= 30.0):
                    last_json = now
                    if self._last is not None:
                        atomic_write_json(self.root / f"{self._prefix}.json", self.summary())
                if stopping:
                    return
        except Exception as exc:
            self.failed = True
            log.warning(
                "密度记录出错，本次运行不再记录（不影响分选）",
                extra={"camera": self.camera_id, "err": str(exc)},
            )
        finally:
            self._best = None
            self._recent.clear()

    def _aggregate(self) -> list[Any] | None:
        """取走积下的各块数字，更新汇总；返回这一秒的 CSV 行（没有新块时 None）。"""
        batch: list[ChunkSample] = []
        while self._samples:
            batch.append(self._samples.popleft())
        if not batch:
            return None
        occs: list[float] = []
        delta = [0, 0, 0]
        with self._lock:
            for s in batch:
                for _ in range(max(1, s.chunks)):
                    self._window.append(s.coverage)
                occ = sum(self._window) / len(self._window)
                occs.append(occ)
                prev = self._last
                d = [
                    max(0, a - b)
                    for a, b in zip(
                        (s.dropped, s.late, s.recovered),
                        (prev.dropped, prev.late, prev.recovered) if prev else (0, 0, 0),
                        strict=True,
                    )
                ]
                delta = [a + b for a, b in zip(delta, d, strict=True)]
                k = max(i for i, lo in enumerate(BUCKETS) if occ >= lo)
                self._buckets[k].add(s, self.period_s, d[0], d[1])
                self._last = s
            mean = sum(occs) / len(occs)
            self._now = mean
            self._max = max(self._max, *occs)
            self._minute.append((time.monotonic(), mean))
            self._totals = [a + b for a, b in zip(self._totals, delta, strict=True)]
        n = len(batch)

        def pair(vals: list[float]) -> list[float]:
            return [round(sum(vals) / n, 1), round(max(vals), 1)]

        return [
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            round(batch[-1].t - self._t0, 1),
            sum(max(1, s.chunks) for s in batch),
            round(mean * 100, 1),
            round(max(occs) * 100, 1),
            sum(s.stones for s in batch),
            sum(s.blown for s in batch),
            *pair([s.wait_ms for s in batch]),
            *pair([s.segment_ms for s in batch]),
            *pair([s.classify_ms for s in batch]),
            *delta,
        ]

    def _write_row(self, row: list[Any]) -> None:
        path = self.root / f"{self._prefix}.csv"
        new = not path.exists()
        with open(path, "a", encoding="utf-8") as f:
            if new:
                f.write(CSV_HEADER)
            f.write(",".join(str(v) for v in row) + "\n")

    def _save_best(self) -> None:
        with self._best_lock:
            best, self._best = self._best, None
        if best is None:
            return
        occ, frames = best
        full = len(self._images) >= IMAGES_PER_RUN
        if full and occ <= min(self._images)[0]:
            return
        # 合并处理过的块比平时高：只留最后 window_lines 行，图的大小和平时一样
        image = np.concatenate([f.image for f in frames], axis=0)[-self.window_lines :]
        ok, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        )
        if not ok:
            return
        self._image_seq += 1
        path = self.root / f"{self._prefix}_occ{round(occ * 100):03d}_{self._image_seq:04d}.jpg"
        atomic_write_bytes(path, buf.tobytes(), fsync=False)
        with self._lock:
            if full:
                drop = min(self._images)
                self._images.remove(drop)
                drop[1].unlink(missing_ok=True)
            self._images.append((occ, path))

    def _prune(self) -> None:
        """删掉太早的记录；只认本模块命名规则的文件。"""
        runs = _run_files(self.root, self.camera_id)
        for no, files in runs.items():
            age = self.run_no - no
            for p in files:
                if age >= KEEP_RUNS or (p.suffix == ".jpg" and age >= KEEP_IMAGE_RUNS):
                    p.unlink(missing_ok=True)

    # ---- 查询与结束 ----
    def summary(self) -> dict[str, Any]:
        """当前汇总（``GET /run/density`` 的内容）。"""
        with self._lock:
            now = time.monotonic()
            minute = [o for t, o in self._minute if now - t <= 60.0]
            running = not self._closed
            edges = [*BUCKETS, 1.0]
            return {
                "camera_id": self.camera_id,
                "run_no": self.run_no,
                "running": running,
                "started_at": self.started_at,
                "elapsed_s": round((self._last.t if self._last else self._t0) - self._t0, 1),
                "occupancy_pct": round(self._now * 100, 1) if running else 0.0,
                "level": level_of(self._now) if running else "empty",
                "occupancy_1min_pct": (
                    round(100 * sum(minute) / len(minute), 1) if minute else 0.0
                ),
                "occupancy_max_pct": round(self._max * 100, 1),
                "budget_ms": round(self.period_s * 1000.0, 1),
                "dropped": self._totals[0],
                "eject_late": self._totals[1],
                "recovered": self._totals[2],
                "images": len(self._images),
                "failed": self.failed,
                "buckets": [
                    b.to_dict(edges[i], edges[i + 1])
                    for i, b in enumerate(self._buckets)
                    if b.chunks
                ],
            }

    def close(self, timeout: float = 3.0) -> None:
        """写完最后一批并结束后台线程；可重复调用。"""
        with self._lock:
            self._closed = True
        self._stop.set()
        self._thread.join(timeout)
