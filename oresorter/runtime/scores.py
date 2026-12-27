"""分数记录：一次分选里每颗矿石的分数（像要吹的类别的程度）分布，外加各分数段留下的几张小图。

用途：调整页上画出"分数分布 + 门槛线"，并把分数挨着门槛的矿石排出来，让人看着图定门槛，
而不是猜一个数（docs/03 §4 ``GET /run/scores``）。

只记"吹不吹只看分数"的矿石：被截断的、粒度不在范围内的不管门槛怎么调都不吹，单独计数、不进分布，
这样"按这个门槛会吹几颗"和实际吹的颗数对得上。

不影响分选速度的做法：

- 处理线程每颗只调一次 :meth:`ScoreRecorder.add`：分布是一个 256 格的计数；
- 小图按分数段各留 ``KEEP`` 张，用蓄水池抽样决定留不留；留下的也只是隔行隔列抽一份小拷贝
  （最长边不超过 ``RAW_PX``，几十微秒），不做缩放运算；
- 正经的缩小和压成 JPEG 等到界面来取那一张时才做（在接口线程里），做完就把抽出来的那份丢掉；
- 全在内存里，不写盘：停止后保留到下一次开始，服务重启就没有了。
"""

from __future__ import annotations

import random
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from oresorter.data.samples import make_thumbnail
from oresorter.runtime.decision import SIZE_SCALE, score_bin

BINS = SIZE_SCALE + 1
"""分布的格数：分数按 0~255 的刻度分格，和门槛（``blow.min_confidence``）同一把尺子。"""

BAND = 8
"""小图按每 8 个刻度一段分别留。"""

KEEP = 12
"""每段最多留几张小图。"""

THUMB_PX = 96
"""小图长边像素。"""

RAW_PX = 144
"""处理线程留下的原始拷贝最长边不超过它（超过就隔行隔列抽）；界面来取时再缩到 ``THUMB_PX``。"""

JPEG_QUALITY = 85


@dataclass(slots=True)
class _Thumb:
    id: int
    score: float
    bin: int
    cls: str
    conf: float
    blown: bool
    raw: np.ndarray | None
    """隔行隔列抽出来的 RGBA 拷贝；压成 JPEG 之后置空。"""
    jpeg: bytes | None = None


class ScoreRecorder:
    """一台相机一次分选的分数记录。:meth:`add` 只由处理线程调用，其余方法可在任意线程调用。

    Args:
        camera_id: 相机编号。
        classes: 要吹的类别（分数就是模型给这些类别的概率之和）。
        seed: 抽样用的随机种子（测试用）。
    """

    def __init__(self, camera_id: int, classes: Sequence[str], *, seed: int | None = None):
        self.camera_id = int(camera_id)
        self._lock = threading.Lock()
        self._rng = random.Random(seed)
        self._next_id = 1
        self._gen = 0
        self._classes = tuple(classes)
        self._clear()

    def _clear(self) -> None:
        self._hist = [0] * BINS
        self._total = 0
        self._excluded = 0
        self._blown = 0
        self._seen = [0] * -(-BINS // BAND)
        self._bands: list[list[_Thumb]] = [[] for _ in self._seen]
        self._by_id: dict[int, _Thumb] = {}

    @property
    def classes(self) -> tuple[str, ...]:
        with self._lock:
            return self._classes

    def reset(self, classes: Sequence[str]) -> None:
        """换了要吹的类别：分数的含义变了，之前记的不再可比，清掉重来。"""
        with self._lock:
            self._classes = tuple(classes)
            self._gen += 1
            self._clear()

    def add_excluded(self, n: int = 1) -> None:
        """不管门槛怎么调都不吹的矿石（被截断 / 粒度不在范围内）：只计数。"""
        with self._lock:
            self._excluded += int(n)

    def add(
        self,
        score: float,
        *,
        cls: str,
        conf: float,
        blown: bool,
        crop: Callable[[], np.ndarray | None] | None = None,
    ) -> None:
        """记一颗矿石。``crop`` 只在决定留它的小图时才调用，返回 RGBA 切图（没有就返回 ``None``）。"""
        b = score_bin(score)
        band = b // BAND
        with self._lock:
            self._hist[b] += 1
            self._total += 1
            if blown:
                self._blown += 1
            self._seen[band] += 1
            slot = len(self._bands[band])
            if slot >= KEEP:
                slot = self._rng.randrange(self._seen[band])
                if slot >= KEEP:
                    return
            gen = self._gen
        if crop is None:
            return
        rgba = crop()
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4 or 0 in rgba.shape[:2]:
            return
        step = -(-max(rgba.shape[:2]) // RAW_PX)
        raw = rgba[::step, ::step].copy()  # 必须拷贝：不能攥着整幅画面不放
        with self._lock:
            if gen != self._gen:
                return
            t = _Thumb(self._next_id, float(score), b, str(cls), float(conf), bool(blown), raw)
            self._next_id += 1
            slots = self._bands[band]
            if slot < len(slots):
                self._by_id.pop(slots[slot].id, None)
                slots[slot] = t
            else:
                slots.append(t)
            self._by_id[t.id] = t

    def summary(self, threshold: int | None = None) -> dict[str, Any]:
        """分布、计数和留下的小图清单（按分数从低到高）。

        ``threshold``（0~255）给了就另算 ``would_blow``：按这个门槛、这一遍里会吹几颗。
        """
        with self._lock:
            hist = list(self._hist)
            thumbs = [
                {
                    "id": t.id,
                    "score": t.bin,
                    "score_pct": round(t.score * 100.0, 1),
                    "cls": t.cls,
                    "conf": round(t.conf, 4),
                    "blown": t.blown,
                }
                for slots in self._bands
                for t in slots
            ]
            out: dict[str, Any] = {
                "camera_id": self.camera_id,
                "available": True,
                "classes": list(self._classes),
                "total": self._total,
                "blown": self._blown,
                "excluded": self._excluded,
                "hist": hist,
            }
        thumbs.sort(key=lambda t: (t["score"], t["score_pct"], t["id"]))
        out["thumbs"] = thumbs
        if threshold is not None:
            t = max(0, min(SIZE_SCALE, int(threshold)))
            out["threshold"] = t
            out["would_blow"] = sum(hist[t:]) if out["classes"] else 0
        return out

    def thumb_jpeg(self, thumb_id: int) -> bytes | None:
        """一张小图的 JPEG；编号不存在（已被后来的矿石换掉，或已清空）时返回 ``None``。"""
        with self._lock:
            t = self._by_id.get(int(thumb_id))
            if t is None:
                return None
            if t.jpeg is not None:
                return t.jpeg
            raw = t.raw
        if raw is None:
            return None
        image = make_thumbnail(raw, THUMB_PX)
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            return None
        data = buf.tobytes()
        with self._lock:
            if t.jpeg is None:
                t.jpeg, t.raw = data, None
            return t.jpeg


def empty_summary(camera_id: int, threshold: int | None = None) -> dict[str, Any]:
    """还没有分选过（或服务重启后）时的返回。"""
    out: dict[str, Any] = {
        "camera_id": int(camera_id),
        "available": False,
        "classes": [],
        "total": 0,
        "blown": 0,
        "excluded": 0,
        "hist": [0] * BINS,
        "thumbs": [],
    }
    if threshold is not None:
        out["threshold"] = max(0, min(SIZE_SCALE, int(threshold)))
        out["would_blow"] = 0
    return out
