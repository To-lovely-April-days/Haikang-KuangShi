#!/usr/bin/env python
"""量一量"分类前把小图缩到模型尺寸"这一步放到显卡上做能快多少。只测速，不改分选程序。

用法（在算力盒上、停机状态下）::

    .venv/bin/python scripts/bench_gpu_prep.py

比较四种做法，每种都算到"模型输入已经在显卡上"为止：

- 现在的做法：处理器上逐张 ``to_tensor``（两张以上分给 4 个线程），再整批传到显卡；
- 显卡逐张：把带透明度的小图一张张传到显卡，在显卡上去背景、缩小、归一化；
- 显卡整批：一批小图拼成一块一次传上去、一次算完（显卡每启动一次计算都有固定开销，整批能省掉大半）；
- 处理器上的新算法：和显卡逐张同一套算法，只是在处理器上算（看新算法本身有没有优势）。

显卡做法里的"缩小"是把面积平均写成两次矩阵乘法（行权重 × 图 × 列权重），和 OpenCV 的
INTER_AREA 是同一个数学定义，所以结果应当一致；脚本会顺带核对两种做法的结果差多少。
比模型尺寸还小的图（要放大）仍在处理器上用原来的方法做，结果不变。

没有 CUDA 的机器也能跑（退到 mps / cpu），但那时的数字没有参考意义，只说明脚本能跑通。
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
# scripts/ 不是包：把仓库根目录加进 sys.path 以便直接运行
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from oresorter.runtime.pipeline import PREP_WORKERS
from oresorter.vision.preprocess import (
    BG_FILL,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MASK_THRESHOLD,
    apply_mask,
    pad_square,
    resize_square,
    to_tensor,
    to_tensor_batch,
)

WEIGHT_CACHE_MAX = 128  # 缓存多少种边长的权重（每种约 0.1～0.6 MB）
PAUSE_S = 0.005  # 两批之间歇一下，模拟现场"每十来毫秒来一批"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    """等显卡把排队的计算做完，计时才准。"""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def area_weights(src: int, dst: int, device: torch.device) -> torch.Tensor:
    """``(dst, src)`` 的面积平均权重：第 d 行是输出第 d 个像素盖住的那几个输入像素各占多少。"""
    build = torch.device("cpu") if device.type == "mps" else device  # mps 不支持 float64
    scale = src / dst
    d = torch.arange(dst, dtype=torch.float64, device=build).unsqueeze(1)
    s = torch.arange(src, dtype=torch.float64, device=build).unsqueeze(0)
    lo = d * scale
    hi = torch.clamp((d + 1) * scale, max=float(src))
    w = torch.clamp(torch.minimum(hi, s + 1) - torch.maximum(lo, s), min=0)
    w = w / w.sum(dim=1, keepdim=True)
    return w.to(torch.float32).to(device)


class GpuPrep:
    """在 ``device`` 上把一批 RGBA 小图做成 ``(N, 3, S, S)`` 的模型输入。"""

    def __init__(self, size: int, device: torch.device, dtype: torch.dtype, cache: bool) -> None:
        if BG_FILL != 0:
            raise RuntimeError("这里的写法假设背景填 0")
        self.size = size
        self.device = device
        self.dtype = dtype
        self.cache_on = cache
        self._cache: OrderedDict[int, torch.Tensor] = OrderedDict()
        self._mean = torch.from_numpy(IMAGENET_MEAN).to(device).view(1, 3, 1, 1)
        self._std = torch.from_numpy(IMAGENET_STD).to(device).view(1, 3, 1, 1)
        self._u8 = torch.empty((256, 3, size, size), dtype=torch.float32, device=device)

    def _weights(self, side: int) -> torch.Tensor:
        if not self.cache_on:
            return area_weights(side, self.size, self.device)
        w = self._cache.get(side)
        if w is None:
            w = self._cache[side] = area_weights(side, self.size, self.device)
            if len(self._cache) > WEIGHT_CACHE_MAX:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(side)
        return w

    def levels(self, crops: list[np.ndarray]) -> torch.Tensor:
        """``(N, 3, S, S)`` 的 0～255 整数值（float32 存放），对应处理器做法里缩小后的 uint8 图。"""
        size = self.size
        out = self._u8[: len(crops)]
        for i, crop in enumerate(crops):
            h, w = crop.shape[:2]
            side = max(h, w)
            if side <= size:
                # 要放大（或正好）的小图：仍用原来的处理器做法，结果不变；图很小，传上去不费时间
                small = resize_square(pad_square(apply_mask(crop)), size)
                out[i] = torch.from_numpy(small).to(self.device).permute(2, 0, 1)
                continue
            t = torch.from_numpy(crop).to(self.device)
            rgb = t[:, :, :3].permute(2, 0, 1).to(torch.float32)
            if crop.shape[2] == 4:
                rgb = rgb * (t[:, :, 3] >= MASK_THRESHOLD)
            # 补成正方形等于四周加 0，对乘法没有贡献：只取权重里对着原图的那一段
            wt = self._weights(side)
            y0, x0 = (side - h) // 2, (side - w) // 2
            y = wt[:, y0 : y0 + h] @ rgb @ wt[:, x0 : x0 + w].T
            out[i] = torch.round(y).clamp_(0, 255)
        return out

    def _batch_weights(
        self, side: torch.Tensor, off: torch.Tensor, length: torch.Tensor, span: int
    ) -> torch.Tensor:
        """一批小图某个方向的权重 ``(N, S, span)``，现算、不用缓存。

        第 i 张：补成 ``side[i]`` 的正方形后，原图占其中 ``off[i]`` 起的 ``length[i]`` 个像素；拼图时每张都
        靠左上角放，所以第 j 列对应正方形里的第 ``off[i] + j`` 个像素，超出 ``length[i]`` 的列权重为 0。
        """
        f64 = torch.float64
        d = torch.arange(self.size, dtype=f64, device=side.device).view(1, -1, 1)
        j = torch.arange(span, dtype=f64, device=side.device).view(1, 1, -1)
        sd = side.view(-1, 1, 1)
        scale = sd / self.size
        lo = d * scale
        hi = torch.minimum((d + 1) * scale, sd)
        s = j + off.view(-1, 1, 1)
        w = torch.clamp(torch.minimum(hi, s + 1) - torch.maximum(lo, s), min=0) / (hi - lo)
        w = w * (j < length.view(-1, 1, 1))
        return w.to(torch.float32).to(self.device)

    def levels_batched(self, crops: list[np.ndarray]) -> torch.Tensor:
        """和 :meth:`levels` 结果一样，但要缩小的小图拼成一块、一次传上去一次算完。"""
        size = self.size
        out = self._u8[: len(crops)]
        big = [i for i, c in enumerate(crops) if max(c.shape[:2]) > size]
        for i in set(range(len(crops))) - set(big):
            small = resize_square(pad_square(apply_mask(crops[i])), size)
            out[i] = torch.from_numpy(small).to(self.device).permute(2, 0, 1)
        if not big:
            return out
        hs = [crops[i].shape[0] for i in big]
        ws = [crops[i].shape[1] for i in big]
        hm, wm = max(hs), max(ws)
        packed = np.zeros((len(big), hm, wm, 4), np.uint8)
        for k, i in enumerate(big):
            c = crops[i]
            packed[k, : c.shape[0], : c.shape[1], : c.shape[2]] = c
            if c.shape[2] == 3:
                packed[k, : c.shape[0], : c.shape[1], 3] = 255
        sides = [max(h, w) for h, w in zip(hs, ws, strict=True)]
        meta = np.array(
            [
                sides,
                [(sd - h) // 2 for sd, h in zip(sides, hs, strict=True)],
                hs,
                [(sd - w) // 2 for sd, w in zip(sides, ws, strict=True)],
                ws,
            ],
            np.float64,
        )
        build = (
            torch.device("cpu") if self.device.type == "mps" else self.device
        )  # mps 不支持 float64
        m = torch.from_numpy(meta).to(build)
        wy = self._batch_weights(m[0], m[1], m[2], hm).unsqueeze(1)
        wx = self._batch_weights(m[0], m[3], m[4], wm).unsqueeze(1)
        t = torch.from_numpy(packed).to(self.device)
        rgb = t[..., :3].permute(0, 3, 1, 2).to(torch.float32)
        rgb = rgb * (t[..., 3] >= MASK_THRESHOLD).unsqueeze(1)
        y = torch.round(wy @ rgb @ wx.transpose(2, 3)).clamp_(0, 255)
        if len(big) == len(crops):
            out.copy_(y)
        else:
            out[torch.as_tensor(big, device=self.device)] = y
        return out

    def finish(self, levels: torch.Tensor) -> torch.Tensor:
        return ((levels / 255.0 - self._mean) / self._std).to(self.dtype)

    def __call__(self, crops: list[np.ndarray]) -> torch.Tensor:
        return self.finish(self.levels(crops))

    def batched(self, crops: list[np.ndarray]) -> torch.Tensor:
        return self.finish(self.levels_batched(crops))


def make_crops(n: int, lo: int, hi: int, seed: int) -> list[np.ndarray]:
    """造 n 张像石头的 RGBA 小图：长边在 lo～hi 之间，椭圆形前景，带纹理。速度和内容无关，纹理只为核对结果。"""
    rng = np.random.default_rng(seed)
    crops = []
    for _ in range(n):
        long_side = int(rng.integers(lo, hi + 1))
        short = int(long_side * rng.uniform(0.55, 1.0))
        h, w = (long_side, short) if rng.random() < 0.5 else (short, long_side)
        tex = rng.integers(0, 256, (h // 4 + 1, w // 4 + 1, 3), dtype=np.uint8)
        rgb = cv2.resize(tex, (w, h), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.add(rgb, rng.integers(0, 30, (h, w, 3), dtype=np.uint8))
        alpha = np.zeros((h, w), np.uint8)
        cv2.ellipse(alpha, (w // 2, h // 2), (w // 2 - 2, h // 2 - 2), 0, 0, 360, 255, -1)
        crops.append(np.ascontiguousarray(np.dstack([rgb, alpha])))
    return crops


def cpu_now(
    pool: ThreadPoolExecutor, crops: list[np.ndarray], size: int, buf: torch.Tensor
) -> None:
    """现在的做法，和 ``ClassifySink._predict`` + ``TrtClassifier._forward`` 传图那一段一样。"""
    if len(crops) >= 2:
        batch = np.stack(list(pool.map(lambda c: to_tensor(c, size), crops)), axis=0)
    else:
        batch = to_tensor_batch(crops, size)
    buf[: len(crops)].copy_(torch.from_numpy(batch).to(buf.dtype), non_blocking=True)


def measure(fn, batches: list[list[np.ndarray]], device: torch.device, warmup: int) -> np.ndarray:
    """每批的耗时（毫秒）。前 ``warmup`` 批不计。"""
    out = []
    for i, crops in enumerate(batches):
        time.sleep(PAUSE_S)
        sync(device)
        t0 = time.perf_counter()
        fn(crops)
        sync(device)
        if i >= warmup:
            out.append((time.perf_counter() - t0) * 1e3)
    return np.asarray(out)


def check_same(crops: list[np.ndarray], size: int, device: torch.device, batched: bool) -> str:
    """显卡做法和现在的做法，缩小后的图差多少。"""
    prep = GpuPrep(size, device, torch.float32, cache=True)
    worst = 0
    differ = total = 0
    for i in range(0, len(crops), 8):
        part = crops[i : i + 8]
        levels = prep.levels_batched(part) if batched else prep.levels(part)
        got = levels.cpu().numpy().astype(np.int16)
        want = np.stack(
            [resize_square(pad_square(apply_mask(c)), size).transpose(2, 0, 1) for c in part]
        ).astype(np.int16)
        diff = np.abs(got - want)
        worst = max(worst, int(diff.max()))
        differ += int((diff > 0).sum())
        total += diff.size
    return f"最大相差 {worst} 级灰度（共 256 级），不同的像素占 {100 * differ / total:.4f}%"


def cpu_mhz() -> str:
    try:
        khz = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").read_text().strip()
        return f"{int(khz) // 1000} MHz"
    except (OSError, ValueError):
        return "读不到"


def main() -> int:
    ap = argparse.ArgumentParser(description="量一量把分类前的缩图放到显卡上能快多少")
    ap.add_argument("--size", type=int, default=160, help="模型输入边长（现场是 160）")
    ap.add_argument("--min-side", type=int, default=120, help="小图长边最小值")
    ap.add_argument("--max-side", type=int, default=600, help="小图长边最大值")
    ap.add_argument("--rounds", type=int, default=120, help="每种批大小量多少批")
    ap.add_argument("--half", action="store_true", help="模型输入用半精度（引擎是 fp16 输入时）")
    ap.add_argument("--device", default="", help="强制用某个设备（cuda / mps / cpu），默认自动选")
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else pick_device()
    dtype = torch.float16 if args.half else torch.float32
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else device.type
    print(
        f"机器 {platform.machine()}，torch {torch.__version__}，计算设备 {name}，处理器当前频率 {cpu_mhz()}"
    )
    if device.type != "cuda":
        print("注意：这台机器没有 CUDA，下面的数字没有参考意义，只说明脚本能跑通。")

    pool = ThreadPoolExecutor(max_workers=PREP_WORKERS, thread_name_prefix="clf-prep")
    crops = make_crops(96, args.min_side, args.max_side, seed=1)
    print(f"和现在的做法比，{len(crops)} 张小图缩小后的结果：")
    print("  显卡逐张 —— " + check_same(crops, args.size, device, batched=False))
    print("  显卡整批 —— " + check_same(crops, args.size, device, batched=True))

    buf = torch.empty((64, 3, args.size, args.size), dtype=dtype, device=device)
    cpu_dev = torch.device("cpu")
    gpu = GpuPrep(args.size, device, dtype, cache=True)
    cpu_new = GpuPrep(args.size, cpu_dev, torch.float32, cache=True)

    def run_cpu_new(batch: list[np.ndarray]) -> None:
        buf[: len(batch)].copy_(cpu_new(batch).to(dtype), non_blocking=True)

    ways = (
        ("现在的做法（处理器）", lambda b: cpu_now(pool, b, args.size, buf)),
        ("显卡逐张", gpu),
        ("显卡整批", gpu.batched),
        ("处理器上的新算法", run_cpu_new),
    )
    warmup = 20
    rng = np.random.default_rng(2)
    print(
        f"\n每批耗时，毫秒，写的是“一般 / 较慢时”（中位数 / 95% 的批不超过），每种量 {args.rounds} 批："
    )
    print(f"{'一批几颗':<8}" + "".join(f"{w[0]:>18}" for w in ways))
    summary = []
    for k in (1, 2, 4, 8):
        batches = [
            [crops[j] for j in rng.choice(len(crops), k, replace=False)]
            for _ in range(args.rounds + warmup)
        ]
        cells = []
        meds = []
        for _, fn in ways:
            ms = measure(fn, batches, device, warmup)
            meds.append(float(np.median(ms)))
            cells.append(f"{np.median(ms):.2f} / {np.percentile(ms, 95):.2f}")
        summary.append((k, meds))
        print(f"{k:<12}" + "".join(f"{c:>22}" for c in cells))

    print("\n结论（按“一般”的数）：")
    for k, meds in summary:
        now, hit = meds[0], min(meds[1], meds[2])
        which = "逐张" if meds[1] <= meds[2] else "整批"
        verdict = (
            f"省 {now - hit:.2f} 毫秒（快 {now / hit:.1f} 倍）"
            if hit < now
            else f"反而慢 {hit - now:.2f} 毫秒"
        )
        print(f"  一批 {k} 颗：现在 {now:.2f} → 显卡{which} {hit:.2f}，{verdict}")
    print("\n请把上面全部输出发回。")
    pool.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
