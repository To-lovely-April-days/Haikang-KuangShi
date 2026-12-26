#!/usr/bin/env python
"""量一量"找石头"这一步单独跑有多快，以及旁边有别的线在干活时会被拖慢多少。只测速，不改分选程序。

用法（在算力盒上、**停机状态**下，约一分半钟）::

    cd ~/Haikang-KuangShi-main && .venv/bin/python scripts/bench_segment.py

脚本做的事：

- 读盒子上保存的现场设置（``{data_dir}/config.json``）和学好的背景，只读不写；
- 取密度记录里存下的最密的几张画面（``{data_dir}/density/*.jpg``），首尾相接当成一段皮带，
  按相机的节奏（每块多少行、行频）一块一块喂给和分选时**同一套**拼接 + 找石头代码，逐块计时；
- 分三种情况各跑一遍：

  1. 只有找石头；
  2. 同时做分类前的准备（和分选时一样，另一条线上把找到的石头小图缩到模型尺寸）；
  3. 再加上模拟的界面轮询（另一条线每 0.25 秒整理并序列化一份状态数据）。

- 最后统计找石头的时间里有多少花在 Python 自己身上（其余是 OpenCV / NumPy 这些已经是 C/C++ 的库）。

怎么看结果：第 1 种和"分选时实测"（吹气调试接口 ``pipeline.busy_segment_ms``）差得多、或者第 2、3 种
比第 1 种慢得多，说明几条线互相拖累严重，把找石头改写成 C++（或把界面拆成另一个程序）收益大；
差不多，则改写只能省下"Python 自己"那一部分。

量降像素处理（采集设置里的开关）能快多少：分别加 ``--half off`` 和 ``--half on`` 各跑一遍，比"有石头的块"那几行。
画面要用原像素时存下的（宽度等于相机宽度）；开着降像素分选时存下的画面是缩小过的，脚本不会选它。

没有现场设置 / 背景 / 画面的机器上也能跑（``--images`` 指定图片目录，背景按图片的底色估），
那时的数字只说明脚本能跑通。
"""

from __future__ import annotations

import argparse
import cProfile
import json
import os
import platform
import pstats
import queue
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# scripts/ 不是包：把仓库根目录加进 sys.path 以便直接运行
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from oresorter.camera.base import Frame
from oresorter.config import AppConfig, CaptureSettings, ConfigService, load
from oresorter.fsutil import read_json
from oresorter.runtime.pipeline import HALF_RES_SCALE, _prep_pool, proc_settings
from oresorter.vision import segment as sg
from oresorter.vision.background import (
    ColumnBackground,
    background_path,
    make_background,
)
from oresorter.vision.preprocess import shrink, to_tensor, to_tensor_batch
from oresorter.vision.stitch import ChunkStitcher

OCC = re.compile(r"_occ(\d{3})_\d{4}\.jpg$")


# ---------------------------------------------------------------- 现场设置、背景、画面
def find_config(arg: str | None) -> Path:
    cands = [arg, os.environ.get("ORESORTER_CONFIG"), "/opt/oresorter/config/jetson.yaml"]
    cands += [str(ROOT / "config" / "jetson.yaml"), str(ROOT / "config" / "default.yaml")]
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    raise SystemExit("找不到配置文件，用 --config 指定")


def load_site(path: Path) -> tuple[AppConfig, bool]:
    """yaml + ``{data_dir}/config.json`` 里界面改过的参数；只读，不写回。返回 (配置, 是否读到了现场保存的参数)。"""
    cfg = load(path)
    saved = read_json(cfg.system.data_dir / "config.json", default=None)
    if isinstance(saved, dict):
        return ConfigService._overlay_persisted(cfg, saved), True
    return cfg, False


def pick_images(folder: Path, width: int, limit: int) -> list[tuple[str, np.ndarray]]:
    """最新一次运行里最密的几张；文件名不带占用率的（手工放的图）按名字取。"""
    files = sorted(folder.glob("*.jpg"))
    if not files:
        return []
    runs = sorted({f.name[:9] for f in files if OCC.search(f.name)}, reverse=True)
    picked: list[Path] = []
    for run in runs:  # 从最近的运行往前凑
        dense = [f for f in files if f.name.startswith(run) and OCC.search(f.name)]
        dense.sort(key=lambda f: int(OCC.search(f.name).group(1)), reverse=True)  # type: ignore[union-attr]
        picked += dense
        if len(picked) >= limit:
            break
    if not picked:
        picked = files
    out = []
    for f in picked:
        im = cv2.imread(str(f))
        if im is None or im.shape[1] != width:
            continue
        out.append((f.name, cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
        if len(out) >= limit:
            break
    return out


def site_background(
    cfg: AppConfig, cam_id: int, images: list[np.ndarray]
) -> tuple[CaptureSettings, Any, str]:
    settings = cfg.capture
    if settings.bg_mode == "column":
        p = background_path(cfg.system.data_dir, cam_id)
        if p.is_file():
            try:
                return (
                    settings,
                    make_background(settings, ColumnBackground.load(p)),
                    f"逐列背景（{p}）",
                )
            except ValueError as exc:
                note = f"逐列背景读不了（{exc}），"
        else:
            note = "没有学好的逐列背景，"
    else:
        return settings, make_background(settings, None), "固定底色（现场设置）"
    # 退路：按图片的底色估一个固定底色。每一列取中位数，再对各列取中位数
    color = [int(v) for v in np.median(np.median(images[0], axis=0), axis=0)]
    settings = settings.model_copy(
        update={"bg_mode": "color", "bg_color": color, "bg_adapt_rate": 0.0}
    )
    return settings, make_background(settings, None), note + f"改用从图片估出的固定底色 {color}"


def build_belt(images: list[np.ndarray], chunk: int) -> np.ndarray:
    """空皮带 + 各张图首尾相接 + 空皮带。空皮带取第一张图每一列的中位数（石头盖不到一半的列就是底色）。"""
    blank_row = np.median(images[0], axis=0).astype(np.uint8)
    blank = np.broadcast_to(blank_row, (1024, *blank_row.shape)).copy()
    belt = np.concatenate([blank, *images, blank, blank], axis=0)
    return np.ascontiguousarray(belt[: len(belt) // chunk * chunk])


# ---------------------------------------------------------------- 重放
class Replay:
    def __init__(
        self,
        belt: np.ndarray,
        settings: CaptureSettings,
        bg: Any,
        *,
        chunk: int,
        overlap: int,
        rate: float,
        scale: int = 1,
    ) -> None:
        # scale > 1：降像素处理，和 Pipeline 一样每块先缩小，参数、背景、重叠行数换成缩小后的
        self.scale = int(scale)
        if self.scale > 1:
            settings = proc_settings(settings, self.scale)
            if isinstance(bg, ColumnBackground):
                bg = bg.shrunk(self.scale)
            overlap //= self.scale
        self.belt, self.settings, self.bg = belt, settings, bg
        self.chunk, self.overlap, self.rate = chunk, overlap, rate
        self.adapt = isinstance(bg, ColumnBackground) and settings.bg_adapt_rate > 0

    def one_pass(
        self, *, paced: bool, sink: queue.Queue[list[sg.Particle]] | None = None
    ) -> list[tuple[float, float, bool, int]]:
        """走一遍皮带。每块返回 (找石头毫秒, 排队毫秒, 有没有石头过完, 过完的石头颗数)。

        "有石头过完"与分选程序统计 ``busy_segment_ms`` 的口径一致（``Pipeline`` 里 ``if particles``）。
        """
        st = ChunkStitcher(self.overlap, rolling=True)
        cache = sg.CoarseCache()
        out: list[tuple[float, float, bool, int]] = []
        period = self.chunk / self.rate
        t0 = time.perf_counter()
        for k in range(len(self.belt) // self.chunk):
            arrive = t0 + (k + 1) * period
            if paced:
                left = arrive - time.perf_counter()
                if left > 0:
                    time.sleep(left)
            raw = self.belt[k * self.chunk : (k + 1) * self.chunk]
            scale = self.scale

            def seg(
                image: np.ndarray, st: ChunkStitcher = st, scale: int = scale
            ) -> list[sg.Particle]:
                # 与 Pipeline._segment_frame 里的调用一致
                used = st.overlap_used
                if self.adapt:
                    cache.reset()
                big = image.shape[0] * image.shape[1] * scale * scale >= sg.COARSE_MIN_PIXELS
                parts = sg.segment(
                    image,
                    self.bg,
                    self.settings,
                    coarse_scale=sg.COARSE_SCALE if scale > 1 and big else None,
                    skip_above=used - 1 if used > 0 else None,
                    coarse_cache=cache,
                    origin_line=st.y_offset,
                    lazy_bottom=True,
                    done=st.done_regions,
                )
                if self.adapt:
                    mask = sg.foreground_mask(image, self.bg, self.settings)
                    self.bg.adapt(image, mask, float(self.settings.bg_adapt_rate))
                return parts

            start = time.perf_counter()
            # 缩小这一步也算在找石头的时间里（分选程序里它就在这一步的开头）
            frame = Frame(
                seq=k,
                line_start=k * self.chunk // scale,
                image=shrink(raw, scale),
                ts=0.0,
                camera_id=1,
            )
            parts = st.process(frame, seg)
            ms = (time.perf_counter() - start) * 1e3
            wait = max(start - arrive, 0.0) * 1e3 if paced else 0.0
            out.append((ms, wait, bool(parts), len(parts)))
            if sink is not None and parts:
                sink.put(parts)
        return out


def classify_prep_loop(q: queue.Queue[list[sg.Particle] | None], size: int) -> None:
    """分选时分类线做的准备工作（ClassifySink._predict 里模型之前的那一段）：补小图、缩到模型尺寸。"""
    while True:
        parts = q.get()
        if parts is None:
            return
        for p in parts:
            sg.ensure_crop(p)
        crops = [p.crop_rgba for p in parts]
        if len(crops) >= 2:
            np.stack(list(_prep_pool().map(lambda c: to_tensor(c, size), crops)), axis=0)
        else:
            to_tensor_batch(crops, size)


def poll_loop(stop: threading.Event) -> None:
    """模拟界面轮询：每 0.25 秒整理并序列化一份状态数据（大小和吹气调试页拿到的差不多）。"""
    while not stop.wait(0.25):
        frames = [
            {"t": time.time(), "dir": "tx", "cmd": "EJECT", "seq": i, "hex": "02 6B 1A 06 " * 12}
            for i in range(80)
        ]
        stats = {f"k{i}": [round(i * 1.1, 2), round(i * 2.3, 2)] for i in range(60)}
        json.dumps({"status": stats, "link": {"frames": frames}, "pipeline": stats})


def run_condition(
    rp: Replay, seconds: float, *, classify: bool, poll: bool, size: int
) -> dict[str, Any]:
    q: queue.Queue[list[sg.Particle] | None] | None = queue.Queue() if classify else None
    stop = threading.Event()
    threads: list[threading.Thread] = []
    if q is not None:
        threads.append(threading.Thread(target=classify_prep_loop, args=(q, size), daemon=True))
    if poll:
        threads.append(threading.Thread(target=poll_loop, args=(stop,), daemon=True))
    for t in threads:
        t.start()
    warm = time.perf_counter() + min(
        3.0, seconds / 4
    )  # 热身：按节奏先走几遍，处理器频率、缓存稳定下来再记
    while time.perf_counter() < warm:
        rp.one_pass(paced=True, sink=q)  # type: ignore[arg-type]
    rows: list[tuple[float, float, bool, int]] = []
    per_chunk: list[list[float]] = []
    end = time.perf_counter() + seconds
    passes = 0
    while time.perf_counter() < end or passes < 3:
        one = rp.one_pass(paced=True, sink=q)  # type: ignore[arg-type]
        rows += one
        per_chunk.append([r[0] for r in one])
        passes += 1
    stop.set()
    if q is not None:
        q.put(None)
    for t in threads:
        t.join(timeout=5)
    busy = np.array([r[0] for r in rows if r[2]])
    idle = np.array([r[0] for r in rows if not r[2]])
    wait = np.array([r[1] for r in rows if r[2]])
    return {
        "passes": passes,
        "stones": sum(r[3] for r in rows) // passes,
        "busy_n": int(busy.size) // passes,
        "busy": busy,
        "idle": idle,
        "wait": wait,
        "chunk_max": np.array(per_chunk).max(axis=0),
        "chunk_stones": [r[3] for r in rows[: len(per_chunk[0])]],
    }


def fmt(a: np.ndarray) -> str:
    if a.size == 0:
        return "—"
    return (
        f"一般 {np.median(a):5.2f} · 平均 {a.mean():5.2f} · 较慢时 {np.percentile(a, 95):5.2f} · "
        f"最慢的 1% {np.percentile(a, 99):5.2f} · 最长 {a.max():5.2f}"
    )


def python_share(rp: Replay) -> tuple[float, float, float, float]:
    """(不带统计的总毫秒, 库里的毫秒, 等细算线程的毫秒, Python 自己的毫秒)。统计只看主线程。"""
    plain = min(_timed(rp) for _ in range(3))
    pr = cProfile.Profile()
    pr.enable()
    rp.one_pass(paced=False)
    pr.disable()
    lib = lock = py = 0.0
    for (fn, _line, name), (_cc, _nc, tt, _ct, _callers) in pstats.Stats(pr).stats.items():  # type: ignore[attr-defined]
        if fn != "~":
            py += tt
        elif "lock" in name:
            lock += tt
        else:
            lib += tt
    return plain, lib * 1e3, lock * 1e3, py * 1e3


def _timed(rp: Replay) -> float:
    t = time.perf_counter()
    rp.one_pass(paced=False)
    return (time.perf_counter() - t) * 1e3


# ---------------------------------------------------------------- 入口
def main() -> int:
    ap = argparse.ArgumentParser(description="找石头单独测速（只测速，不改分选程序）")
    ap.add_argument("--config", help="配置文件，默认用分选程序的那一份")
    ap.add_argument("--images", help="图片目录，默认 {data_dir}/density")
    ap.add_argument("--camera", type=int, default=1, help="相机编号，默认 1")
    ap.add_argument("--limit", type=int, default=8, help="最多用几张图，默认 8")
    ap.add_argument("--seconds", type=float, default=20.0, help="每种情况跑多久，默认 20 秒")
    ap.add_argument("--chunk", type=int, help="每块多少行，默认用现场设置")
    ap.add_argument("--size", type=int, help="模型输入边长，默认用现场设置")
    ap.add_argument(
        "--half",
        choices=("on", "off"),
        help="降像素处理：on / off；不给则按现场设置（采集设置里的开关）",
    )
    args = ap.parse_args()

    cfg_path = find_config(args.config)
    cfg, has_saved = load_site(cfg_path)
    cam = cfg.camera(args.camera)
    chunk = int(args.chunk or cam.runtime_chunk_lines)
    overlap = int(cfg.pipeline.overlap_lines)
    rate = float(cam.line_rate_hz)
    size = int(args.size or cfg.ml.image_size)
    folder = Path(args.images) if args.images else cfg.system.data_dir / "density"
    named = pick_images(folder, int(cam.width), args.limit)
    if not named:
        print(
            f"{folder} 里没有宽度 {cam.width} 的 jpg。先分选一次让密度记录存下画面，或用 --images 指定目录。"
        )
        return 1
    images = [im for _, im in named]
    settings, bg, bg_note = site_background(cfg, args.camera, images)
    belt = build_belt(images, chunk)
    half = settings.half_res if args.half is None else args.half == "on"
    scale = HALF_RES_SCALE if half and chunk % HALF_RES_SCALE == 0 else 1
    rp = Replay(belt, settings, bg, chunk=chunk, overlap=overlap, rate=rate, scale=scale)

    print(
        f"机器：{platform.machine()}，{os.cpu_count()} 核；OpenCV {cv2.__version__}，线程数 {cv2.getNumThreads()}"
    )
    print(
        f"配置：{cfg_path}"
        + (
            "（已叠加界面保存的参数）"
            if has_saved
            else "（没有界面保存的参数，用的是文件里的默认值）"
        )
    )
    print(
        f"设置：每块 {chunk} 行（{chunk / rate * 1e3:.1f} ms 一块），重叠 {overlap} 行，行频 {rate:.0f}；"
        f"阈值 {settings.bg_threshold:g}，最小面积 {settings.min_area_px}，"
        f"拆分粘连 {'开' if settings.split_touching else '关'}，按凹口切 {'开' if settings.split_concave else '关'}，"
        f"背景自适应 {'开' if rp.adapt else '关'}，降像素处理 {'开' if scale > 1 else '关'}"
    )
    print(f"背景：{bg_note}")
    print(f"画面：{len(named)} 张，来自 {folder}")
    for name, im in named:
        print(f"      {name}  {im.shape[1]}×{im.shape[0]}")
    print(f"皮带：共 {len(belt)} 行 = {len(belt) // chunk} 块，走一遍 {len(belt) / rate:.2f} 秒\n")

    cases = [
        ("1. 只有找石头", False, False),
        ("2. 同时做分类前的准备", True, False),
        ("3. 再加模拟的界面轮询", True, True),
    ]
    res = []
    for label, classify, poll in cases:
        r = run_condition(rp, args.seconds, classify=classify, poll=poll, size=size)
        res.append(r)
        print(
            f"{label}（走了 {r['passes']} 遍；每遍过完 {r['stones']} 颗石头，{r['busy_n']} 块里有石头过完）"
        )
        print(f"   有石头的块，找石头 ms：{fmt(r['busy'])}")
        print(f"   有石头的块，排队   ms：{fmt(r['wait'])}")
        print(f"   其余的块，  找石头 ms：{fmt(r['idle'])}")

    # 每张图里最慢的一块（第 1 种情况）：异常的画面（比如一大片东西盖住皮带）会特别慢，单独列出来好排除
    print("\n每张图里最慢的一块（只有找石头时）：")
    cm, cs = res[0]["chunk_max"], res[0]["chunk_stones"]
    line = 1024
    for name, im in named:
        ks = [k for k in range(len(cm)) if line <= (k + 1) * chunk - 1 < line + im.shape[0] + chunk]
        line += im.shape[0]
        if ks:
            print(
                f"   {name}  最慢 {max(cm[k] for k in ks):6.2f} ms，过完 {sum(cs[k] for k in ks)} 颗"
            )

    plain, lib, lock, py_raw = python_share(rp)
    # 统计本身会把 Python 那部分放大：库里和等线程的时间照实算，剩下的才算 Python 自己
    py = max(plain - lib - lock, 0.0) if lib + lock < plain else py_raw
    total = lib + lock + py
    print(f"\n找石头的时间构成（主线程，不按节奏连着走一遍 {plain:.1f} ms）：")
    print(
        f"   OpenCV / NumPy 等库 {lib / total * 100:4.1f}% · 等细算线程 {lock / total * 100:4.1f}% · "
        f"Python 自己 {py / total * 100:4.1f}%"
    )

    a, c = res[0]["busy"], res[2]["busy"]
    if a.size and c.size:
        print("\n小结：")
        print(
            f"   单独跑：一般 {np.median(a):.1f} ms，最长 {a.max():.1f} ms；"
            f"三条线一起跑：一般 {np.median(c):.1f} ms，最长 {c.max():.1f} ms"
        )
        print(
            f"   被旁边的线拖慢：一般 {np.median(c) - np.median(a):+.1f} ms，较慢时 "
            f"{np.percentile(c, 95) - np.percentile(a, 95):+.1f} ms，最长 {c.max() - a.max():+.1f} ms"
        )
        print(
            f"   Python 自己占 {py / total * 100:.0f}%，按一般的块算约 {np.median(a) * py / total:.1f} ms"
        )
        print(
            "   请把以上输出整段发回；再和分选时实测的找石头时间（一般 / 最长）对比，就知道改写成 C++ 最多能省多少。"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
