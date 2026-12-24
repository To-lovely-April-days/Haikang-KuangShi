"""流水线：capture / sort 两种模式（Mock 相机 + Mock 下位机）、同步 process_frame、丢块、掉线/超时故障、
停止时限与线程回收、处理异常计数与 PIPELINE_ERROR。"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from oresorter.config import AppConfig, ConfigService
from oresorter.runtime import decision as D
from oresorter.runtime.context import AppContext
from oresorter.runtime.pipeline import (
    BackgroundUnavailable,
    CaptureSink,
    ClassifySink,
    Pipeline,
    PipelineError,
    camera_fault_code,
)
from oresorter.runtime.state import RunState
from oresorter.vision.nozzle import NozzleMap
from tests.conftest import make_cfg

CLASSES = ["A", "B", "C"]
CAM_WIDTH = 1024
CHUNK = 256


@pytest.fixture(autouse=True)
def _isolate_root_logger():
    """其它测试文件可能把根 logger 调到 INFO 并泄漏到后续测试；本文件固定按 WARNING 运行，结束后恢复。"""
    root = logging.getLogger()
    saved = root.level
    root.setLevel(logging.WARNING)
    try:
        yield
    finally:
        root.setLevel(saved)


def pipe_cfg(tmp_path: Path, **over) -> AppConfig:
    """Mock 相机 1024 宽、256 行块、按真实行频节奏（≈35 块/s）、color 背景、吹 C 类。"""
    base = {
        "capture.bg_mode": "color",
        "capture.bg_color": [0, 0, 255],
        "capture.min_area_px": 100,
        "blow.classes": ["C"],
        "system.auto_run_on_boot": False,
    }
    base.update(over)
    cfg = make_cfg(tmp_path, **base)
    data = cfg.model_dump(mode="json")
    cam = data["cameras"][0]
    cam.update(width=CAM_WIDTH, offset_x=0, start_px=0, end_px=CAM_WIDTH, runtime_chunk_lines=CHUNK)
    cam["mock"].update(speed=1.0, particles_per_chunk=4, particle_px=[24, 80], seed=7)
    data["pipeline"].update(overlap_lines=128, queue_size=8)
    return AppConfig.model_validate(data)


def make_ctx(cfg: AppConfig) -> AppContext:
    svc = ConfigService(cfg, cfg.system.data_dir / "config.json")
    svc.save_atomic()
    return AppContext(svc)


@pytest.fixture
def ctx(tmp_path: Path):
    c = make_ctx(pipe_cfg(tmp_path))
    c.start()
    try:
        yield c
    finally:
        c.stop()


def wait_until(pred: Callable[[], bool], timeout: float = 10.0, step: float = 0.02) -> None:
    deadline = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > deadline:
            raise AssertionError("条件在超时内未满足")
        time.sleep(step)


class FakeClassifier:
    """固定输出某一类的分类器替身。"""

    backend = "fake"

    def __init__(self, cls: str = "C", image_size: int = 32):
        self._cls = cls
        self._image_size = image_size
        self.calls = 0
        self.closed = False

    @property
    def classes(self) -> list[str]:
        return list(CLASSES)

    @property
    def image_size(self) -> int:
        return self._image_size

    def predict(self, batch: np.ndarray):
        assert batch.ndim == 4 and batch.shape[1:] == (3, self._image_size, self._image_size)
        self.calls += 1
        probs = np.full((batch.shape[0], len(CLASSES)), 0.05, np.float32)
        probs[:, CLASSES.index(self._cls)] = 0.9
        return probs, list(CLASSES)

    def warmup(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


# --------------------------------------------------------------------------------------
# capture 模式
# --------------------------------------------------------------------------------------


def test_capture_mode_writes_samples_and_reports(ctx: AppContext):
    ctx.store.create(1, "m1")
    repo = ctx.store.samples(1)
    seen: list[tuple[dict, int]] = []
    sink = CaptureSink(
        repo,
        "A",
        1,
        max_samples=24,
        max_frames=500,
        batch="job-x",
        on_sample=lambda s, n: seen.append((s, n)),
    )
    pipe = Pipeline(ctx, ctx.cameras[1], mode="capture", sink=sink)
    assert pipe.mode == "capture" and not pipe.running
    pipe.start()
    assert pipe.running
    assert sink.done.wait(20), "应在上限前完成采样"
    assert pipe.stop() is True
    stats = pipe.stats()
    assert stats["frames"] >= 3, "至少处理 3 块"
    assert stats["chunks"] >= 3 and stats["samples"] == 24
    assert sink.count == 24 and sink.stop_reason == "max_samples"
    assert repo.count("A") == 24
    assert [n for _, n in seen] == list(range(1, 25)), "count 单调递增"
    s0 = seen[0][0]
    assert s0["sample_id"].startswith("1/A/cam1_") and s0["camera_id"] == 1
    assert s0["thumb_url"].startswith("/static/models/1/thumbs/A/") and s0["deleted"] is False
    assert s0["area_px"] > 0 and len(s0["bbox"]) == 4
    first = repo.get(s0["sample_id"])
    assert first.batch == "job-x"
    snap = ctx.stats.snapshot()
    assert snap["chunks_total"] == 0 and snap["particles_total"] == 0, "采样不污染分选累计统计"
    assert pipe.latest_frame is not None and pipe.latest_frame.camera_id == 1


def test_capture_sink_max_frames_and_store_error(ctx: AppContext):
    ctx.store.create(1)
    repo = ctx.store.samples(1)
    sink = CaptureSink(repo, "B", 1, max_samples=10_000, max_frames=2)
    pipe = Pipeline(ctx, ctx.cameras[1], mode="capture", sink=sink)
    pipe.start()
    assert sink.done.wait(10)
    pipe.stop()
    assert sink.stop_reason == "max_frames" and sink.frames == 2
    assert sink.count == repo.count("B") > 0

    # 磁盘不足（min_free_mb 极大）→ CONFLICT → 采样结束并记录原因
    repo.min_free_mb = 10**9
    sink2 = CaptureSink(repo, "B", 1, max_samples=5)
    pipe2 = Pipeline(ctx, ctx.cameras[1], mode="capture", sink=sink2)
    pipe2.start()
    assert sink2.done.wait(10)
    pipe2.stop()
    assert sink2.stop_reason == "store_error" and sink2.error and "CONFLICT" in sink2.error
    assert sink2.count == 0
    repo.min_free_mb = 0
    with pytest.raises(ValueError):
        CaptureSink(repo, "B", 1, max_samples=0)
    with pytest.raises(ValueError):
        Pipeline(ctx, ctx.cameras[1], mode="capture")  # capture 必须给 sink
    with pytest.raises(ValueError):
        Pipeline(ctx, ctx.cameras[1], mode="weird")


# --------------------------------------------------------------------------------------
# sort 模式
# --------------------------------------------------------------------------------------


def test_sort_mode_sends_eject_to_mcu(ctx: AppContext):
    fake = FakeClassifier("C")
    ctx.classifier = fake  # type: ignore[assignment]
    pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
    assert isinstance(pipe.sink, ClassifySink) and pipe.sink.classifier is fake
    pipe.start()
    try:
        wait_until(lambda: ctx.mcu.model.eject_rx > 0, timeout=15)  # type: ignore[attr-defined]
        wait_until(lambda: pipe.stats()["chunks"] >= 3, timeout=10)
    finally:
        assert pipe.stop() is True
    st = pipe.stats()
    assert st["eject_sent"] > 0 and st["eject_failed"] == 0 and st["blown"] >= st["eject_sent"]
    assert fake.calls > 0
    assert st["classifier_backend"] == "fake"
    for key in ("classify_prep_ms", "classify_infer_ms", "classify_batch"):
        assert len(st[key]) == 2 and st[key][0] <= st[key][1]
    snap = ctx.stats.snapshot()
    assert snap["blown_total"] > 0 and snap["per_class_total"]["C"] > 0
    assert snap["per_class_total"]["A"] == 0


def test_lead_stats_count_late_and_past_close(ctx: AppContext):
    """提前量统计：按"开阀时刻 − 交给串口的时刻"算，分出迟到与连关阀时刻都过了的条数。"""
    from oresorter.mcu.link import EjectItem

    ctx.classifier = FakeClassifier("C")  # type: ignore[assignment]
    pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
    st = pipe.stats()
    assert st["lead_ms_min"] is None and st["eject_late"] == 0 and st["eject_past_close"] == 0
    assert st["chunk_lines"] == pipe.chunk_lines
    now = time.monotonic()
    pipe._send_batch(
        [
            EjectItem(now + 0.050, 0.010, 1, 2),  # 提前 50 ms
            EjectItem(now - 0.005, 0.030, 3, 3),  # 迟 5 ms，还在吹气窗口内
            EjectItem(now - 0.100, 0.010, 4, 4),  # 关阀时刻也过了
        ]
    )
    st = pipe.stats()
    assert st["eject_late"] == 2 and st["eject_past_close"] == 1
    assert 40 < st["lead_ms_max"] <= 50 and -110 < st["lead_ms_min"] <= -100
    assert -15 < st["lead_ms_p50"] <= -5


def _capture_eject(ctx: AppContext, monkeypatch, *, wait_s: float = 0.0) -> list:
    """把 ``ctx.mcu.send_eject`` 换成记录用的假实现；``wait_s`` 模拟写出前等总线的时间。"""
    got: list = []

    def fake(items, *, prepare=None):
        if wait_s:
            time.sleep(wait_s)
        got.extend(prepare(items) if prepare else items)

    monkeypatch.setattr(ctx.mcu, "send_eject", fake)
    return got


def test_late_commands_are_shifted_to_start_now_instead_of_sent_with_a_past_time(
    ctx: AppContext, monkeypatch
):
    """来不及的指令：开阀时刻挪到"现在 + 余量"、关阀时刻不变再发；剩不下多少的不发。

    现场的阀板固件收到开阀时刻已过的指令会整条丢弃，原样发等于这颗没吹。
    """
    from oresorter.mcu.link import EjectItem
    from oresorter.runtime.pipeline import EJECT_SHIFT_MIN_S

    margin = ctx.cfg.valve.send_margin / 1000.0
    assert margin == pytest.approx(0.004)
    ctx.classifier = FakeClassifier("C")  # type: ignore[assignment]
    pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
    got = _capture_eject(ctx, monkeypatch)
    now = time.monotonic()
    ok = EjectItem(now + 0.050, 0.010, 1, 2)  # 来得及：原样
    late = EjectItem(now - 0.005, 0.030, 3, 3)  # 迟 5 ms，还剩 25 ms 可吹
    tight = EjectItem(now + 0.001, 0.020, 5, 6)  # 没迟，但到阀板那里就过了
    gone = EjectItem(now - 0.100, 0.010, 4, 4)  # 关阀时刻也过了
    stub = EjectItem(now - 0.005, 0.005 + margin + EJECT_SHIFT_MIN_S / 2, 7, 7)
    pipe._send_batch([ok, late, tight, gone, stub])
    after = time.monotonic()

    assert [(i.nozzle_first, i.nozzle_last) for i in got] == [(1, 2), (3, 3), (5, 6)]
    assert got[0] == ok
    for sent, want in zip(got[1:], (late, tight), strict=True):
        assert now + margin <= sent.t_open <= after + margin
        assert sent.t_open + sent.duration == pytest.approx(want.t_open + want.duration, abs=1e-9)
    st = pipe.stats()
    assert st["eject_shifted"] == 2 and st["eject_too_late"] == 2 and st["eject_sent"] == 3
    assert st["eject_late"] == 3 and st["eject_past_close"] == 1  # 这两个数的含义不变

    calls: list = []
    monkeypatch.setattr(ctx.mcu, "send_eject", lambda items, **kw: calls.append(items))
    pipe._send_batch([gone])  # 一条都发不了：不去碰下位机
    assert calls == [] and pipe.stats()["eject_sent"] == 3


def test_open_time_is_fixed_up_when_the_bus_is_actually_free_not_when_queued(
    ctx: AppContext, monkeypatch
):
    """余量按"真正写出那一刻"算：排队等总线（心跳的应答约 3 ms）吃掉的时间也要补上。

    交给链路时还有 6 ms、看着够，等了 5 ms 才轮到，只剩 1 ms：这时原样发，到阀板就过点了。
    """
    from oresorter.mcu.link import EjectItem

    margin = ctx.cfg.valve.send_margin / 1000.0
    ctx.classifier = FakeClassifier("C")  # type: ignore[assignment]
    pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
    got = _capture_eject(ctx, monkeypatch, wait_s=0.005)
    now = time.monotonic()
    roomy = EjectItem(now + 0.060, 0.010, 1, 1)
    eaten = EjectItem(now + 0.006, 0.020, 2, 2)
    short = EjectItem(now + 0.001, 0.009, 3, 3)  # 交出时还剩 6 ms 可吹，等完只剩 1 ms：不发
    pipe._send_batch([roomy, eaten, short])
    after = time.monotonic()

    assert [i.nozzle_first for i in got] == [1, 2]
    assert got[0] == roomy
    assert now + 0.005 + margin <= got[1].t_open <= after + margin
    assert got[1].t_open + got[1].duration == pytest.approx(eaten.t_open + eaten.duration, abs=1e-9)
    st = pipe.stats()
    assert st["eject_shifted"] == 1 and st["eject_too_late"] == 1 and st["eject_sent"] == 2
    assert st["eject_late"] == 0  # 交给链路时都还没过点


def test_send_margin_is_read_from_valve_params_each_batch(ctx: AppContext, monkeypatch):
    """最小余量是喷阀参数，改完下一批就生效（现场边跑边试）。"""
    from oresorter.mcu.link import EjectItem

    ctx.classifier = FakeClassifier("C")  # type: ignore[assignment]
    pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
    got = _capture_eject(ctx, monkeypatch)
    now = time.monotonic()
    pipe._send_batch([EjectItem(now + 0.006, 0.020, 1, 1)])
    assert got[-1].t_open == pytest.approx(now + 0.006) and pipe.stats()["eject_shifted"] == 0

    ctx.config.update("valve", {"send_margin": 10.0})
    now = time.monotonic()
    pipe._send_batch([EjectItem(now + 0.006, 0.020, 1, 1)])
    after = time.monotonic()
    assert now + 0.010 <= got[-1].t_open <= after + 0.010
    assert got[-1].t_open + got[-1].duration == pytest.approx(now + 0.026, abs=1e-9)
    assert pipe.stats()["eject_shifted"] == 1


def test_sort_pipeline_reuses_coarse_results_between_chunks(ctx: AppContext):
    ctx.classifier = FakeClassifier("C")  # type: ignore[assignment]
    pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
    pipe.start()
    try:
        wait_until(lambda: pipe.stats()["chunks"] >= 6, timeout=15)
    finally:
        assert pipe.stop() is True
    st = pipe.stats()
    if st["coarse_cache_hits"] + st["coarse_cache_misses"]:  # 小图不走先粗后细时两个都是 0
        assert st["coarse_cache_hits"] >= st["chunks"] - 2
    assert st["mode"] == "sort" and st["running"] is False and st["errors"] == 0


def test_process_frame_sync_path_nozzle_mapping_and_dropped(ctx: AppContext):
    cam = ctx.cameras[1]
    fake = FakeClassifier("C")
    ctx.classifier = fake  # type: ignore[assignment]
    pipe = Pipeline(ctx, cam, mode="sort")
    nm = NozzleMap.from_camera(ctx.cfg.camera(1), 0)
    assert pipe.nozzle_map == nm
    cam.start_stream(CHUNK)
    try:
        rx_before = ctx.mcu.model.eject_rx  # type: ignore[attr-defined]
        total_eject = 0
        total_particles = 0
        last_seq = -1
        for _ in range(6):
            frame = cam.get_frame(2.0)
            assert frame is not None
            res = pipe.process_frame(frame)
            assert res.seq == frame.seq and res.line_start == frame.line_start
            assert res.decisions is not None and len(res.decisions) == len(res.particles)
            total_particles += len(res.particles)
            blown = [(p, d) for p, d in zip(res.particles, res.decisions, strict=True) if d.blow]
            assert len(res.eject) == len(blown), "有效区覆盖全幅，不应有跳过"
            for item, (p, d) in zip(res.eject, blown, strict=True):
                assert d.cls == "C" and d.reason == D.REASON_BLOW
                x0, x1 = p.x_range
                assert nm.global_span(x0, x1, 0) == (item.nozzle_first, item.nozzle_last)
                assert p.trailing_line >= 0
                # 开阀时刻 = 头部行的时刻 + 延时 − 提前量；时长覆盖到尾部行并加滞后量
                clock, valve = pipe.sink.line_clock, ctx.cfg.valve
                head = p.trailing_line - p.bbox[3] + 1
                assert item.t_open == pytest.approx(
                    clock.time_of(head) + valve.delay / 1000 - valve.lead / 1000
                )
                assert valve.min_blow / 1000 <= item.duration <= valve.max_blow / 1000
                assert (
                    item.nozzle_first <= nm.pixel_to_nozzle(int(p.centroid_x)) <= item.nozzle_last
                )
                assert p.extra["cls"] == "C" and p.extra["blow"] is True
            total_eject += len(res.eject)
            last_seq = frame.seq
        assert total_particles > 0 and total_eject > 0
        assert ctx.mcu.model.eject_rx - rx_before == total_eject, "同步路径直接下发"  # type: ignore[attr-defined]
        assert pipe.stats()["dropped"] == 0

        # 丢块注入 → 拼接器 seq 断号计数
        cam.inject_drop(2)
        found = False
        for _ in range(200):
            frame = cam.get_frame(2.0)
            assert frame is not None
            pipe.process_frame(frame)
            if frame.seq > last_seq + 1:
                found = True
                break
            last_seq = frame.seq
        assert found, "应观察到 seq 跳号"
        assert pipe.stats()["dropped"] >= 2 and pipe.stats()["resets"] >= 1
        assert cam.stats.dropped_chunks >= 2
    finally:
        cam.stop_stream()


def test_blow_disabled_and_no_classifier(ctx: AppContext):
    cam = ctx.cameras[1]
    cam.start_stream(CHUNK)
    try:
        frames = [cam.get_frame(2.0) for _ in range(3)]
        assert all(f is not None for f in frames)
        # 无分类器：全部 no_classifier、不吹
        ctx.classifier = None
        pipe = Pipeline(ctx, cam, mode="sort")
        rx0 = ctx.mcu.model.eject_rx  # type: ignore[attr-defined]
        n = 0
        for f in frames:
            res = pipe.process_frame(f)  # type: ignore[arg-type]
            n += len(res.particles)
            assert res.eject == [] and res.result.blown == 0
            assert all(d.reason == D.REASON_NO_CLASSIFIER for d in res.decisions or [])
        assert n > 0 and ctx.mcu.model.eject_rx == rx0  # type: ignore[attr-defined]
        # 禁吹（paused）：分类统计照常，但不产生喷阀条目
        fake = FakeClassifier("C")
        pipe2 = Pipeline(ctx, cam, mode="sort")
        pipe2.replace_classifier(fake)  # type: ignore[arg-type]
        pipe2.set_blow_enabled(False)
        assert pipe2.blow_enabled is False
        per_class = 0
        for f in frames:
            res = pipe2.process_frame(f)  # type: ignore[arg-type]
            assert res.eject == [] and res.result.blown == 0
            per_class += res.result.per_class.get("C", 0)
            assert all(p.extra["blow"] is False for p in res.particles)
        assert per_class > 0 and fake.calls > 0
        pipe2.set_blow_enabled(True)
        pipe2.stitcher.reset()
        got = sum(len(pipe2.process_frame(f).eject) for f in frames)  # type: ignore[arg-type]
        assert got > 0
        # 替换分类器并关闭旧的
        other = FakeClassifier("A")
        old = pipe2.replace_classifier(other, close_old=True)  # type: ignore[arg-type]
        assert old is fake and fake.closed is True
        pipe2.stitcher.reset()
        res = pipe2.process_frame(frames[0])  # type: ignore[arg-type]
        assert res.eject == [] and all(
            d.reason == D.REASON_CLASS_NOT_SELECTED for d in res.decisions or []
        )
    finally:
        cam.stop_stream()


# --------------------------------------------------------------------------------------
# 故障：掉线 / 超时 / 处理异常
# --------------------------------------------------------------------------------------


def test_camera_offline_sets_fault_and_recovers(ctx: AppContext):
    cam = ctx.cameras[1]
    pipe = Pipeline(ctx, cam, mode="sort")
    code = camera_fault_code(1, "DISCONNECTED")
    pipe.start()
    try:
        wait_until(lambda: pipe.stats()["chunks"] >= 2)
        cam.set_offline(True)
        wait_until(lambda: ctx.faults.has(code), timeout=3)
        # 故障表先改字典再通知监听者：状态机迁移紧随其后，需等待而不是立即断言
        wait_until(lambda: ctx.state_machine.state is RunState.fault, timeout=3)
        assert pipe.running and pipe.healthy(), "掉线不算流水线不健康"
        time.sleep(0.2)  # 掉线前已入队的块处理完
        before = pipe.stats()["chunks"]
        time.sleep(0.3)
        assert pipe.stats()["chunks"] == before, "掉线期间不出块"
        cam.set_offline(False)
        wait_until(lambda: not ctx.faults.has(code), timeout=5)
        wait_until(lambda: pipe.stats()["chunks"] > before, timeout=5)
        wait_until(lambda: ctx.state_machine.state is RunState.stopped, timeout=3)
        assert pipe.stats()["frames"] >= 1
        assert ctx.faults.active() == []
    finally:
        assert pipe.stop() is True


def test_camera_timeout_fault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    c = make_ctx(pipe_cfg(tmp_path, **{"pipeline.frame_timeout_s": 0.5}))
    c.start()
    try:
        cam = c.cameras[1]
        pipe = Pipeline(c, cam, mode="sort")
        code = camera_fault_code(1, "TIMEOUT")
        pipe.start()
        try:
            wait_until(lambda: pipe.stats()["chunks"] >= 1)

            def silent(timeout: float):
                time.sleep(min(timeout, 0.05))
                return None

            monkeypatch.setattr(cam, "get_frame", silent)
            wait_until(lambda: c.faults.has(code), timeout=4)
            assert pipe.running
            monkeypatch.undo()
            wait_until(lambda: not c.faults.has(code), timeout=4)
            before = pipe.stats()["chunks"]
            wait_until(lambda: pipe.stats()["chunks"] > before, timeout=5)
        finally:
            assert pipe.stop() is True
    finally:
        c.stop()


def test_process_errors_counted_and_fault_after_threshold(ctx: AppContext):
    cam = ctx.cameras[1]
    pipe = Pipeline(ctx, cam, mode="sort")

    def boom(frame, particles):
        raise RuntimeError("sink exploded")

    pipe.sink.handle = boom  # type: ignore[method-assign]
    pipe.start()
    try:
        wait_until(lambda: ctx.faults.has("PIPELINE_ERROR"), timeout=15)
        st = pipe.stats()
        assert st["errors"] >= 20 and st["consecutive_errors"] >= 20 and st["chunks"] == 0
        assert pipe.running, "异常不退出线程"
        assert all(t.is_alive() for t in pipe._threads)
        del pipe.sink.handle  # type: ignore[attr-defined]  恢复类方法
        wait_until(lambda: not ctx.faults.has("PIPELINE_ERROR"), timeout=10)
        wait_until(lambda: pipe.stats()["chunks"] >= 1, timeout=10)
        assert pipe.stats()["consecutive_errors"] == 0
    finally:
        assert pipe.stop() is True


# --------------------------------------------------------------------------------------
# 停止 / 健康 / 热更新
# --------------------------------------------------------------------------------------


def test_stop_within_two_seconds_and_threads_back_to_baseline(ctx: AppContext):
    baseline = threading.active_count()
    pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
    assert pipe.healthy() is True, "未运行视为健康"
    pipe.start()
    assert (
        threading.active_count() == baseline + 6
    ), "acquire + process + classify + send + 密度记录 + Mock 相机"
    wait_until(lambda: pipe.stats()["chunks"] >= 2)
    assert pipe.healthy() is True
    assert ctx.cameras[1].streaming is True
    t0 = time.monotonic()
    assert pipe.stop() is True
    assert time.monotonic() - t0 < 2.0
    assert threading.active_count() == baseline
    assert ctx.cameras[1].streaming is False
    assert pipe.stats()["queue_len"] == 0 and pipe.stats()["send_queue_len"] == 0
    assert pipe.healthy() is True
    # 幂等
    assert pipe.stop() is True
    # 可再次启动
    pipe.start()
    wait_until(lambda: pipe.stats()["chunks"] >= 1)
    assert pipe.stop() is True
    assert threading.active_count() == baseline


def test_update_capture_settings_hot_and_column_without_background(tmp_path: Path):
    c = make_ctx(pipe_cfg(tmp_path))
    c.start()
    try:
        cam = c.cameras[1]
        cam.start_stream(CHUNK)
        try:
            frame = cam.get_frame(2.0)
            assert frame is not None
            pipe = Pipeline(c, cam, mode="sort")
            n_before = len(pipe.process_frame(frame).particles)
            assert n_before > 0
            huge = c.cfg.capture.model_copy(update={"min_area_px": 1_000_000})
            pipe.update_capture_settings(huge)
            pipe.stitcher.reset()
            assert len(pipe.process_frame(frame).particles) == 0
            # column 模式但没有背景 → 拒绝，旧参数保留
            column = c.cfg.capture.model_copy(update={"bg_mode": "column"})
            with pytest.raises(PipelineError):
                pipe.update_capture_settings(column)
            pipe.stitcher.reset()
            assert len(pipe.process_frame(frame).particles) == 0, "仍是 min_area 1e6 的参数"
            # 喷头映射热更新
            pipe.update_nozzle_map(NozzleMap(0, 512, 64), offset_x=0)
            assert pipe.nozzle_map.end_px == 512
        finally:
            cam.stop_stream()
    finally:
        c.stop()

    # column 模式、无背景文件：构造成功，start() 抛 PipelineError 并给出中文原因
    c2 = make_ctx(pipe_cfg(tmp_path / "col", **{"capture.bg_mode": "column"}))
    assert c2.backgrounds == {}
    pipe2 = Pipeline(c2, c2.cameras[1], mode="sort")
    with pytest.raises(PipelineError, match="背景"):
        pipe2.start()
    assert not pipe2.running
    c2.cameras[1].open()
    with pytest.raises(PipelineError):
        pipe2.process_frame(type("F", (), {})())  # 不会走到这里用它
    with pytest.raises(BackgroundUnavailable):
        pipe2.start()
    c2.cameras[1].close()


# --------------------------------------------------------------------------------------
# 行号时间轴 / 分类器故障 / 运行中拼块
# --------------------------------------------------------------------------------------


def test_start_keeps_line_counter_unless_reset_requested(
    ctx: AppContext, monkeypatch: pytest.MonkeyPatch
):
    """docs/01 §5.5：行号零点只能与 SYNC 一起建立。Pipeline.start() 缺省不重置行号，reset_lines=True 才重置。"""
    cam = ctx.cameras[1]
    resets: list[int] = []
    orig_reset = cam.reset_line_counter
    monkeypatch.setattr(cam, "reset_line_counter", lambda: (resets.append(1), orig_reset()))
    pipe = Pipeline(ctx, cam, mode="sort")
    pipe.start()
    try:
        wait_until(lambda: pipe.stats()["chunks"] >= 3)
    finally:
        assert pipe.stop() is True
    assert resets == [], "缺省 start() 不得调用 reset_line_counter"
    line_before = pipe.latest_frame.line_start
    assert line_before >= 2 * CHUNK

    # 不重置地重新启动（采样后恢复分选流水线的路径）：行号续用
    pipe.start()
    try:
        first = pipe.wait_frame(None, 3.0)
        assert first is not None and first.line_start > line_before
        assert pipe.stats()["resets"] == 0, "新流首块 seq=0，但拼接器已 reset()，不算断块"
    finally:
        assert pipe.stop() is True
    assert resets == []

    # 显式要求重置：行号从 0 重新计
    pipe.start(reset_lines=True)
    try:
        first = pipe.wait_frame(None, 3.0)
        assert first is not None and first.line_start < line_before
    finally:
        assert pipe.stop() is True
    assert resets == [1]


class BrokenClassifier(FakeClassifier):
    """predict 永远抛异常（后端崩了 / 已关闭）。"""

    def predict(self, batch: np.ndarray):
        self.calls += 1
        raise RuntimeError("inference backend exploded")


def test_consecutive_predict_failures_raise_classifier_fault(ctx: AppContext):
    from oresorter.runtime.pipeline import CLASSIFIER_ERROR_FAULT, PREDICT_ERROR_FAULT_THRESHOLD

    cam = ctx.cameras[1]
    broken = BrokenClassifier()
    pipe = Pipeline(ctx, cam, mode="sort")
    pipe.replace_classifier(broken)  # type: ignore[arg-type]
    cam.start_stream(CHUNK)
    try:
        failed_blocks = 0
        for _ in range(4 * PREDICT_ERROR_FAULT_THRESHOLD):
            frame = cam.get_frame(2.0)
            assert frame is not None
            res = pipe.process_frame(frame)
            if res.particles:
                failed_blocks += 1
                assert res.eject == [] and all(
                    d.reason == D.REASON_NO_CLASSIFIER for d in res.decisions or []
                ), "推理失败的块按 no_classifier 不吹"
            if ctx.faults.has(CLASSIFIER_ERROR_FAULT):
                break
        assert ctx.faults.has(CLASSIFIER_ERROR_FAULT), "连续失败应置故障而不是静默不吹"
        assert failed_blocks >= PREDICT_ERROR_FAULT_THRESHOLD
        st = pipe.stats()
        assert st["consecutive_predict_errors"] >= PREDICT_ERROR_FAULT_THRESHOLD
        assert st["predict_errors"] == st["consecutive_predict_errors"]
        assert st["errors"] == 0, "推理失败不算流水线处理异常"
        wait_until(lambda: ctx.state_machine.state is RunState.fault, timeout=3)
        fault = next(f for f in ctx.faults.active() if f.code == CLASSIFIER_ERROR_FAULT)
        assert "分类器" in fault.detail and "相机 1" in fault.detail

        # 换上好的分类器：连续计数归零，下一块成功后故障清除、状态回到 stopped
        pipe.replace_classifier(FakeClassifier("C"))  # type: ignore[arg-type]
        assert pipe.stats()["consecutive_predict_errors"] == 0
        for _ in range(10):
            frame = cam.get_frame(2.0)
            assert frame is not None
            if pipe.process_frame(frame).particles:
                break
        assert not ctx.faults.has(CLASSIFIER_ERROR_FAULT)
        wait_until(lambda: ctx.state_machine.state is RunState.stopped, timeout=3)
    finally:
        cam.stop_stream()


def test_set_classifier_clears_classifier_fault(ctx: AppContext):
    """部署新模型（AppContext.set_classifier）是 CLASSIFIER_ERROR 的恢复路径。"""
    from oresorter.runtime.pipeline import CLASSIFIER_ERROR_FAULT

    ctx.faults.set(CLASSIFIER_ERROR_FAULT, "x")
    assert ctx.run_state == "fault"
    ctx.set_classifier(1, FakeClassifier("A"))  # type: ignore[arg-type]
    assert not ctx.faults.has(CLASSIFIER_ERROR_FAULT) and ctx.run_state == "stopped"
    assert ctx.deployed_model_id == 1
    ctx.state_store.update(deployed_model_id=None)
    ctx.classifier = None


def test_collect_lines_stacks_contiguous_blocks(ctx: AppContext):
    pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
    assert pipe.collect_lines(1000, 0.2) == [], "未运行：立即返回空"
    pipe.start()
    try:
        t0 = time.monotonic()
        frames = pipe.collect_lines(1000, 5.0)
        assert time.monotonic() - t0 < 3.0
        total = sum(f.lines for f in frames)
        assert total >= 1000 and len(frames) == 4, "256 行块 × 4 ≥ 1000 行"
        for a, b in itertools.pairwise(frames):
            assert b.line_start == a.line_end and b.seq == a.seq + 1, "块必须连续"
        img = np.concatenate([f.image for f in frames], axis=0)[:1000]
        assert img.shape == (1000, CAM_WIDTH, 3)
        # 不足一块：返回一块（调用方裁剪）
        one = pipe.collect_lines(10, 3.0)
        assert len(one) == 1 and one[0].lines == CHUNK
    finally:
        assert pipe.stop() is True
    assert pipe.collect_lines(1000, 0.2) == []


def test_pipeline_error_subclasses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from oresorter.camera.base import CameraError
    from oresorter.runtime.pipeline import CameraStreamError

    c = make_ctx(pipe_cfg(tmp_path))
    c.start()
    try:
        cam = c.cameras[1]
        pipe = Pipeline(c, cam, mode="sort")
        monkeypatch.setattr(
            cam, "start_stream", lambda n: (_ for _ in ()).throw(CameraError("SDK MV_E_RESOURCE"))
        )
        with pytest.raises(CameraStreamError) as ei:
            pipe.start()
        assert isinstance(ei.value, PipelineError) and ei.value.camera_id == 1
        assert "MV_E_RESOURCE" in str(ei.value) and not pipe.running
        assert c.faults.has(camera_fault_code(1, "DISCONNECTED"))
        monkeypatch.undo()
        wait_until(lambda: not c.faults.has(camera_fault_code(1, "DISCONNECTED")), timeout=4)
    finally:
        c.stop()


# --------------------------------------------------------------------------------------
# 分割与分类同时进行
# --------------------------------------------------------------------------------------


class SlowClassifier(FakeClassifier):
    """每次推理耗时忽长忽短；按平均颜色给类别，结果只取决于小图。"""

    def __init__(self, delay_s: float):
        super().__init__()
        self.delay_s = delay_s

    def predict(self, batch: np.ndarray):
        self.calls += 1
        time.sleep(self.delay_s * (self.calls % 3))
        probs = np.full((batch.shape[0], len(CLASSES)), 0.05, np.float32)
        top = (batch.mean(axis=(1, 2, 3)) * 1000).astype(int) % 2
        probs[np.arange(len(top)), np.where(top == 0, 2, 0)] = 0.9
        return probs, list(CLASSES)


@pytest.mark.parametrize("split", [False, True])
def test_threaded_path_gives_same_result_as_sync(tmp_path: Path, monkeypatch, split: bool):
    """两步同时进行与逐块同步处理：喷阀指令逐条相同、顺序相同（含抢先吹要用到的旧处理图）。"""
    from oresorter.camera.base import Frame
    from oresorter.camera.mock import draw_particle

    cfg = pipe_cfg(
        tmp_path,
        **{
            "blow.classes": ["A", "C"],
            "valve.early_ms": 8.0,
            "capture.split_touching": split,
            "capture.split_concave": split,
        },
    )
    cfg.pipeline.overlap_lines = 512  # 处理图够大，走先粗后细（才有"只定位不细算"的矿石）
    ctx = make_ctx(cfg)
    # 这里要逐条比较，不让处理线程把排着队的块接起来处理（那样指令的分段会不同，另有测试）
    monkeypatch.setattr("oresorter.runtime.pipeline.MERGE_MAX_CHUNKS", 1)
    rng = np.random.default_rng(5)
    n = 60
    belt = np.empty((CHUNK * n, CAM_WIDTH, 3), np.uint8)
    belt[:] = (0, 0, 255)
    for _ in range(110):
        x, y = int(rng.integers(80, CAM_WIDTH - 80)), int(rng.integers(100, CHUNK * n - 300))
        color = [(220, 40, 30), (40, 200, 60)][int(rng.integers(2))]
        draw_particle(belt, rng, x, y, int(rng.integers(60, 260)), color)
    rate = float(ctx.cfg.camera(1).line_rate_hz)
    frames = [
        Frame(k, k * CHUNK, belt[k * CHUNK : (k + 1) * CHUNK], 100.0 + (k + 1) * CHUNK / rate, 1)
        for k in range(n)
    ]

    def run(threaded: bool):
        ctx.classifier = SlowClassifier(0.004 if threaded else 0.0)  # type: ignore[assignment]
        pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
        sent: list[tuple] = []
        monkeypatch.setattr(
            pipe,
            "_dispatch_eject",
            lambda items: sent.extend(
                (round(i.t_open, 6), round(i.duration, 6), i.nozzle_first, i.nozzle_last)
                for i in items
            ),
        )
        if not threaded:
            for f in frames:
                pipe.process_frame(f)
        else:
            pipe._queue = type(pipe._queue)(frames)  # 不限长，一块都不丢
            threads = [
                threading.Thread(target=t, daemon=True)
                for t in (pipe._process_loop, pipe._classify_loop)
            ]
            for t in threads:
                t.start()
            wait_until(lambda: pipe._chunks + pipe._errors >= n, timeout=30)
            pipe._stop.set()
            for t in threads:
                t.join(5)
                assert not t.is_alive()
        assert pipe._errors == 0 and pipe._chunks == n
        return sent, pipe.stats()

    want, st1 = run(False)
    got, st2 = run(True)
    assert len(want) > 40 and st1["early_sent"] > 10
    assert got == want
    for key in ("selected", "deferred", "recovered", "blown", "early_sent", "early_extended"):
        assert st1[key] == st2[key]


class ColourClassifier(FakeClassifier):
    """红的判 A（吹），其它判 B（不吹）：只露出一部分和整颗看，结论一样。"""

    def predict(self, batch: np.ndarray):
        self.calls += 1
        probs = np.full((batch.shape[0], len(CLASSES)), 0.05, np.float32)
        red = batch[:, 0].mean(axis=(1, 2)) > batch[:, 1].mean(axis=(1, 2))
        probs[np.arange(len(red)), np.where(red, 0, 1)] = 0.9
        return probs, list(CLASSES)


def _covered(sent: list[tuple], nozzles: int = 64) -> list[list[tuple[float, float]]]:
    """每个喷头被吹到的时间段（合并相接、重叠的）。"""
    spans: list[list[tuple[float, float]]] = [[] for _ in range(nozzles + 1)]
    for t_open, duration, first, last in sent:
        for z in range(first, last + 1):
            spans[z].append((t_open, t_open + duration))
    out = []
    for one in spans:
        merged: list[tuple[float, float]] = []
        for a, b in sorted(one):
            if merged and a <= merged[-1][1] + 1e-9:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        out.append(merged)
    return out


@pytest.mark.parametrize(
    ("split", "bg_mode"), [(False, "color"), (True, "color"), (True, "column")]
)
def test_backlog_is_processed_several_chunks_at_a_time(
    tmp_path: Path, monkeypatch, split: bool, bg_mode: str
):
    """处理跟不上、图块排队时几块接成一块处理：石头一颗不多一颗不少，该吹的照样吹到。

    接起来之后一颗石头常常一眼就看全了，指令不再分成"抢先一段 + 补一段"，所以不逐条比较，
    比的是每个喷头被吹到的时间段：逐块处理时吹到的，合并处理时都吹到，多出来的只是两段之间的缝。
    """
    from oresorter.camera.base import Frame
    from oresorter.camera.mock import draw_particle
    from oresorter.runtime.pipeline import MERGE_MAX_CHUNKS

    cfg = pipe_cfg(
        tmp_path,
        **{
            "blow.classes": ["A", "C"],
            "valve.early_ms": 8.0,
            "capture.split_touching": split,
            "capture.split_concave": split,
        },
    )
    cfg.pipeline.overlap_lines = 512
    ctx = make_ctx(cfg)
    if bg_mode == "column":  # 现场用的是逐列背景：学一份空皮带，再切过去
        from oresorter.vision.background import ColumnBackground

        empty = np.empty((CHUNK, CAM_WIDTH, 3), np.uint8)
        empty[:] = (0, 0, 255)
        learned = ColumnBackground()
        learned.learn([empty] * 4)
        ctx.backgrounds[1] = learned
        ctx.cfg.capture = ctx.cfg.capture.model_copy(update={"bg_mode": "column"})
    rng = np.random.default_rng(11)
    n = 60
    belt = np.empty((CHUNK * n, CAM_WIDTH, 3), np.uint8)
    belt[:] = (0, 0, 255)
    stones = 0
    for row in range(22):  # 一排三颗，互不挨着；红的该吹，绿的不该吹
        for col in range(3):
            x = 170 + col * 340 + int(rng.integers(-40, 40))
            y = 500 + row * 640 + int(rng.integers(-150, 150))
            colour = [(220, 40, 30), (40, 200, 60)][int(rng.integers(2))]
            draw_particle(belt, rng, x, y, int(rng.integers(120, 260)), colour)
            stones += 1
    rate = float(ctx.cfg.camera(1).line_rate_hz)
    frames = [
        Frame(k, k * CHUNK, belt[k * CHUNK : (k + 1) * CHUNK], 100.0 + (k + 1) * CHUNK / rate, 1)
        for k in range(n)
    ]

    def run(threaded: bool):
        ctx.classifier = ColourClassifier()  # type: ignore[assignment]
        pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
        sent: list[tuple] = []
        monkeypatch.setattr(
            pipe,
            "_dispatch_eject",
            lambda items: sent.extend(
                (i.t_open, i.duration, i.nozzle_first, i.nozzle_last) for i in items
            ),
        )
        if not threaded:
            for f in frames:
                pipe.process_frame(f)
        else:
            pipe._queue = type(pipe._queue)(frames)  # 全部排着队：处理线程每次能取到好几块
            threads = [
                threading.Thread(target=t, daemon=True)
                for t in (pipe._process_loop, pipe._classify_loop)
            ]
            for t in threads:
                t.start()
            wait_until(lambda: pipe._chunks + pipe._errors >= n, timeout=30)
            pipe._stop.set()
            for t in threads:
                t.join(5)
                assert not t.is_alive()
        assert pipe._errors == 0 and pipe._chunks == n
        assert pipe._settings.bg_mode == bg_mode
        return sent, pipe.stats()

    want, st1 = run(False)
    got, st2 = run(True)
    assert st1["chunks_merged"] == 0 and st1["early_sent"] > 5
    assert st2["chunks_merged"] >= n // MERGE_MAX_CHUNKS - 1
    assert st1["selected"] == st2["selected"] == stones
    assert st1["blown"] == st2["blown"] > 10
    assert st2["dropped"] == 0 and st2["resets"] == 0 and st2["lost"] == 0
    extra = 0.0
    for z, (a, b) in enumerate(zip(_covered(want), _covered(got), strict=True)):
        for lo, hi in a:  # 逐块处理时吹到的每一段，合并处理时都整段吹到
            assert any(x <= lo + 1e-6 and hi <= y + 1e-6 for x, y in b), (z, lo, hi, b)
        extra += sum(y - x for x, y in b) - sum(y - x for x, y in a)
    # 多吹的只是"抢先一段"和"补一段"之间留的缝、以及太短没补的尾巴：每颗每个喷头不超过 3 毫秒
    assert 0.0 <= extra <= 0.003 * 8 * st1["blown"]


def test_only_contiguous_chunks_are_joined_and_never_when_sampling(ctx: AppContext):
    """接不上的块（跳号、行号不连、宽度变了）不接；采样时一块一块处理。"""
    from oresorter.camera.base import Frame
    from oresorter.runtime.pipeline import MERGE_MAX_CHUNKS

    def frame(seq: int, line: int, width: int = CAM_WIDTH) -> Frame:
        return Frame(seq, line, np.zeros((CHUNK, width, 3), np.uint8), 10.0 + seq, 1)

    pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
    pipe._queue.extend(frame(k, k * CHUNK) for k in range(MERGE_MAX_CHUNKS + 2))
    group = pipe._take_frames()
    assert [f.seq for f in group] == list(range(MERGE_MAX_CHUNKS))  # 一次最多这么多块
    joined = pipe._join_frames(group)
    assert joined.chunks == MERGE_MAX_CHUNKS and joined.seq == MERGE_MAX_CHUNKS - 1
    assert joined.line_start == 0 and joined.lines == MERGE_MAX_CHUNKS * CHUNK
    assert joined.ts == group[-1].ts
    assert pipe._join_frames(group[:1]) is group[0]  # 只有一块：原样，不拷贝
    pipe._queue.clear()

    for bad in (frame(2, CHUNK), frame(1, CHUNK + 1), frame(1, CHUNK, CAM_WIDTH - 8)):
        pipe._queue.extend([frame(0, 0), bad])
        assert [f.seq for f in pipe._take_frames()] == [0]
        assert len(pipe._queue) == 1
        pipe._queue.clear()

    ctx.store.create(1, "m1")
    sink = CaptureSink(ctx.store.samples(1), "A", 1, max_samples=5)
    sampling = Pipeline(ctx, ctx.cameras[1], mode="capture", sink=sink)
    sampling._queue.extend(frame(k, k * CHUNK) for k in range(3))
    assert len(sampling._take_frames()) == 1 and len(sampling._queue) == 2


def test_slow_classifier_does_not_block_stop_and_drops_only_in_acquire_queue(ctx: AppContext):
    """分类跟不上：已分割的块最多攒 CLASSIFY_QUEUE_MAX，积压在采集队列丢最旧；停止不被卡住。"""
    from oresorter.runtime.pipeline import CLASSIFY_QUEUE_MAX

    ctx.classifier = SlowClassifier(0.15)  # type: ignore[assignment]
    pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
    pipe.start()
    seen = 0
    try:
        deadline = time.monotonic() + 15
        while pipe.stats()["queue_dropped"] < 3 and time.monotonic() < deadline:
            seen = max(seen, len(pipe._cls_queue))
            time.sleep(0.005)
        assert pipe.stats()["queue_dropped"] >= 3 and pipe.stats()["errors"] == 0
        assert 1 <= seen <= CLASSIFY_QUEUE_MAX
    finally:
        t0 = time.monotonic()
        assert pipe.stop() is True
    assert time.monotonic() - t0 < 2.0 and not pipe._cls_queue
