"""``RuntimeService``：API 层唯一调用的业务门面（docs/03 全部接口的服务端实现）。

- 全部方法线程安全：运行控制（start/pause/stop/采样启停/故障反应）串行化在 ``_lock`` 下；
- 返回的 dict 即 docs/03 的响应体（字段名一致）；
- 错误用各层已有异常（``ConfigError`` / ``StoreError`` / ``TrainError`` / ``IllegalTransition`` /
  ``JobConflict`` / ``McuNack`` / ``McuTimeout`` / ``McuDisconnected``），设备离线等用
  ``oresorter.api.errors.ApiError``（API 层已注册 handler）。

流水线按相机各一条（多相机时 ``ctx.pipelines``），``ctx.pipeline`` 指向第一条；采样期间
``ctx.pipeline`` 是 capture 流水线（预览 / 快照共用其帧）。

行号时间轴（docs/01 §5.5、docs/04 §8）：SYNC（下位机编码器清零）与 ``camera.reset_line_counter()`` 只在
``start()`` 的 stopped → running 路径一处同时完成；恢复/重建流水线（采样后回到 paused、paused → running）
一律不重置行号也不再 SYNC，保证 ``EjectItem.line`` 与编码器同一零点。

``start()`` 的 409 原因：``check_start_preconditions`` 的枚举 + ``SAMPLING_IN_PROGRESS`` / ``IN_FAULT``，
以及本模块新增的 ``BACKGROUND_NOT_LEARNED``（column 模式列背景未学习，在 SYNC 之前预检）；相机开流失败
归入 ``CAMERA_DISCONNECTED``（同时置故障 ``CAMERA_{id}_DISCONNECTED``）。
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import threading
import time
import zipfile
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from pydantic import ValidationError

from oresorter.api.errors import ApiError
from oresorter.camera.base import (
    Camera,
    CameraDisconnected,
    CameraError,
    CameraParams,
    Frame,
)
from oresorter.config import (
    MAX_SENSOR_PX,
    MCU_SECTIONS,
    AppConfig,
    CameraConfig,
    CaptureSettings,
    ConfigError,
    camera_limits,
    deep_merge,
    parse_config,
    validation_error_to_config_error,
)
from oresorter.data import bundle
from oresorter.data.samples import StoreError, parse_sample_id
from oresorter.fsutil import atomic_write_bytes, disk_free_mb, ensure_dir, read_json
from oresorter.log import get_logger
from oresorter.mcu import protocol as P
from oresorter.mcu.link import McuDisconnected, McuError, McuNack, McuTimeout
from oresorter.ml import check as ml_check
from oresorter.ml.train import TrainError
from oresorter.runtime import state as S
from oresorter.runtime.density import empty_summary, latest_files, latest_summary
from oresorter.runtime.jobs import JobConflict, JobType
from oresorter.runtime.pipeline import (
    PIPELINE_ERROR_FAULT,
    BackgroundUnavailable,
    CameraStreamError,
    Pipeline,
    PipelineError,
    camera_fault_code,
)
from oresorter.runtime.scores import empty_summary as empty_scores
from oresorter.runtime.state import Event, IllegalTransition, RunState
from oresorter.runtime.tasks import (
    backup_task,
    capture_task,
    check_task,
    deploy_task,
    train_task,
    valve_test_cycle_task,
)
from oresorter.vision.background import (
    ColorBackground,
    ColumnBackground,
    background_path,
    make_background,
)
from oresorter.vision.nozzle import NozzleMap
from oresorter.vision.segment import draw_overlay, segment

if TYPE_CHECKING:
    from oresorter.runtime.context import AppContext

log = get_logger(__name__)

HMI_PARAM_SECTIONS: tuple[str, ...] = (
    "valve",
    "clean",
    "feed",
    "outputs",
    "machine",
    "blow",
    "capture",
)
"""PUT /params/{section} 可见的分组。"""
POWER_ENV = "ORESORTER_ALLOW_POWER"
"""置为 ``1`` 时 shutdown/reboot 真正执行 systemctl；缺省只记日志。"""
POWER_ACTION_DELAY_S = 2.0
POWER_CMD_TIMEOUT_S = 10.0
SNAPSHOT_JPEG_QUALITY = 85
PREVIEW_MAX_WIDTH = 2000
BG_LEARN_FRAMES_MAX = 1000  # 与 CaptureSettings.bg_learn_frames 上限一致
BG_COLOR_SAMPLE_PX = 1_000_000  # 取背景色时参与统计的像素上限（超出则等间隔抽样）
CAPTURE_WAIT_CANCEL_S = 3.0
VALVE_TEST_WAIT_CANCEL_S = 2.0
SNAPSHOT_COLLECT_MIN_S = 1.0
SNAPSHOT_COLLECT_MAX_S = 5.0
BACKGROUND_NOT_LEARNED = "BACKGROUND_NOT_LEARNED"
"""``start`` 的 409 原因：column 模式列背景未学习（docs/03 §4 枚举之外的新增值，需同步文档）。"""
ALL_JOB_TYPES: tuple[JobType, ...] = (
    JobType.train,
    JobType.check,
    JobType.capture,
    JobType.deploy,
    JobType.backup,
)
EXPORT_DIR = "exports"
EXPORTS_KEPT = 3
"""``{data_dir}/exports`` 里保留的模型包个数（每次导出后清掉更早的）。"""
BUNDLE_CAMERA_FIELDS = ("exposure_us", "line_rate_hz", "preamp_gain", "awb_mode", "wb_ratio")
"""写进模型包、导入时拿来和本机对比的相机成像参数。"""
BUNDLE_EXPOSURE_TOL = 0.10
BUNDLE_LINE_RATE_TOL = 0.05
BUNDLE_WB_TOL = 0.05
NOZZLE_FIELDS = ("start_px", "end_px", "offset_x", "nozzle_reverse")
DEVICE_PARAM_FIELDS = (
    "awb_mode",
    "exposure_us",
    "preamp_gain",
    "width",
    "offset_x",
    "height",
    "line_rate_hz",
    "trigger",
    "wb_ratio",
)


def _now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


class DeviceOffline(ApiError):
    """相机/下位机离线（HTTP 503 ``DEVICE_OFFLINE``）。"""

    def __init__(self, device: str, message: str, **detail: Any):
        super().__init__("DEVICE_OFFLINE", message, {"device": device, **detail})


# --------------------------------------------------------------------------------------
# 预览源
# --------------------------------------------------------------------------------------


class _PreviewSource:
    """一台相机的预览帧源（引用计数）：流水线在跑 → 复用其帧；否则自己开流，最后一个持有者释放时停流。"""

    def __init__(self, svc: RuntimeService, camera_id: int):
        self._svc = svc
        self.camera_id = int(camera_id)
        self._lock = threading.Lock()
        self.refcount = 0
        self._started_stream = False

    def acquire(self) -> None:
        with self._lock:
            self.refcount += 1

    def release(self) -> None:
        with self._lock:
            self.refcount = max(0, self.refcount - 1)
            last = self.refcount == 0
            started = self._started_stream
            if last:
                self._started_stream = False
        if last and started:
            pipe = self._svc._pipeline_for(self.camera_id)
            if pipe is None or not pipe.running:
                with contextlib.suppress(Exception):
                    self._svc.ctx.cameras[self.camera_id].stop_stream()

    def next_frame(self, after: Frame | None, timeout: float) -> Frame | None:
        timeout = max(0.0, float(timeout))
        pipe = self._svc._pipeline_for(self.camera_id)
        if pipe is not None and pipe.running:
            return pipe.wait_frame(after, timeout)
        cam = self._svc.ctx.cameras[self.camera_id]
        if not cam.connected:
            time.sleep(min(timeout, 0.2))
            return None
        try:
            if not cam.streaming:
                cam.start_stream(self._svc.ctx.cfg.camera(cam.id).runtime_chunk_lines)
                with self._lock:
                    self._started_stream = True
            return cam.get_frame(timeout)
        except CameraError as exc:
            log.debug("预览取帧失败", extra={"camera": cam.id, "err": str(exc)})
            time.sleep(min(timeout, 0.2))
            return None


class PreviewHandle:
    """``acquire_preview`` 返回的句柄：``get_frame(timeout)`` 取下一帧，``release()`` 归还。"""

    def __init__(self, source: _PreviewSource):
        self._src = source
        self._last: Frame | None = None
        self._released = False

    @property
    def camera_id(self) -> int:
        return self._src.camera_id

    def get_frame(self, timeout: float = 1.0) -> Frame | None:
        """下一帧（与上一帧不同）；超时 / 相机离线 / 已释放返回 None。"""
        if self._released:
            return None
        f = self._src.next_frame(self._last, timeout)
        if f is not None:
            self._last = f
        return f

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._src.release()

    def __enter__(self) -> PreviewHandle:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


# --------------------------------------------------------------------------------------
# RuntimeService
# --------------------------------------------------------------------------------------


class RuntimeService:
    """运行时门面。由 ``AppContext`` 构造并持有（``ctx.runtime``）。"""

    def __init__(self, ctx: AppContext):
        self.ctx = ctx
        self._lock = threading.RLock()
        self._preview_lock = threading.Lock()
        self._previews: dict[int, _PreviewSource] = {}
        self._resume_after_capture = False

    # ---- 便捷 ----
    @property
    def _sm(self):
        return self.ctx.state_machine

    @property
    def lock(self) -> threading.RLock:
        """运行控制临界区（可重入）。``AppContext.set_classifier`` 用它与建流水线互斥。"""
        return self._lock

    @property
    def cfg(self) -> AppConfig:
        return self.ctx.cfg

    def _camera(self, camera_id: int) -> Camera:
        cam = self.ctx.cameras.get(int(camera_id)) if isinstance(camera_id, int) else None
        if cam is None:
            raise ConfigError("NOT_FOUND", f"相机 {camera_id} 不存在", {"camera_id": camera_id})
        return cam

    def _camera_index(self, camera_id: int) -> int:
        return [c.id for c in self.cfg.cameras].index(camera_id)

    def _pipeline_for(self, camera_id: int) -> Pipeline | None:
        return self.ctx.pipelines.get(int(camera_id))

    # ==================================================================================
    # 状态 / 统计
    # ==================================================================================

    def snapshot(self) -> dict[str, Any]:
        """``GET /state``。"""
        return self.ctx.snapshot()

    def run_stats(self) -> dict[str, Any]:
        """``GET /run/stats``：``state.stats`` + ``since_start`` 累计。"""
        snap = self.ctx.stats.snapshot()
        snap["since_start"] = {
            "since": snap.get("since"),
            "elapsed_s": snap.get("elapsed_s"),
            "chunks_total": snap.get("chunks_total"),
            "dropped_chunks": snap.get("dropped_chunks"),
            "particles_total": snap.get("particles_total"),
            "blown_total": snap.get("blown_total"),
            "per_class_total": dict(snap.get("per_class_total") or {}),
        }
        snap["pipelines"] = {str(cid): p.stats() for cid, p in self.ctx.pipelines.items()}
        return snap

    def _density_camera(self, camera_id: int | None) -> int:
        ids = [c.id for c in self.cfg.cameras]
        if camera_id is None and ids:
            return ids[0]
        if camera_id not in ids:
            raise ApiError("NOT_FOUND", f"没有相机 {camera_id}", {"camera_id": camera_id})
        return int(camera_id)

    def density(self, camera_id: int | None = None) -> dict[str, Any]:
        """``GET /run/density``：本次（或最近一次）分选的石头密度汇总；从没运行过时 ``run_no=0``。"""
        cam = self._density_camera(camera_id)
        rec = self.ctx.density.get(cam)
        if rec is not None:
            return rec.summary()
        return latest_summary(self.ctx.data_dir / "density", cam) or empty_summary(cam)

    def scores(self, camera_id: int | None = None) -> dict[str, Any]:
        """``GET /run/scores``：本次（停止后为最近一次）分选里每颗矿石的分数分布和留下的小图清单。

        分数 = 模型给"要吹的类别"的概率之和，按 0~255 的刻度分格，与 ``blow.min_confidence`` 同一把尺子。
        只在内存里：还没分选过、或服务重启后 ``available=false``。
        """
        cam = self._density_camera(camera_id)
        threshold = int(self.cfg.blow.min_confidence)
        rec = self.ctx.scores.get(cam)
        out = rec.summary(threshold) if rec is not None else empty_scores(cam, threshold)
        pipe = self.ctx.pipelines.get(cam)
        out["running"] = bool(
            rec is not None and pipe is not None and pipe.mode == "sort" and pipe.running
        )
        return out

    def score_thumb(self, thumb_id: int, camera_id: int | None = None) -> bytes:
        """``GET /run/scores/thumbs/{id}``：一张小图（JPEG）；已被后来的矿石换掉 → 404。"""
        cam = self._density_camera(camera_id)
        rec = self.ctx.scores.get(cam)
        data = rec.thumb_jpeg(thumb_id) if rec is not None else None
        if data is None:
            raise ApiError("NOT_FOUND", "这张小图已经不在了", {"camera_id": cam, "id": thumb_id})
        return data

    def export_density(self, camera_id: int | None = None) -> Path:
        """``GET /run/density/export``：最近一次分选的记录和画面打成 zip；分选中 409（读盘会抢资源）。"""
        cam = self._density_camera(camera_id)
        if self.ctx.run_state in ("running", "paused"):
            raise ApiError("CONFLICT", "分选中不能导出，请先停止", {"reasons": ["ALREADY_RUNNING"]})
        files = latest_files(self.ctx.data_dir / "density", cam)
        if not files:
            raise ApiError("NOT_FOUND", "还没有密度记录，请先运行一次分选", {"camera_id": cam})
        out = ensure_dir(self.ctx.data_dir / "exports") / f"density_cam{cam}.zip"
        tmp = out.with_name(f".{out.name}.{threading.get_ident()}.tmp")
        try:
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, strict_timestamps=False) as z:
                for p in files:
                    z.write(p, p.name)
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
        return out

    # ==================================================================================
    # 运行控制
    # ==================================================================================

    def _set_pipelines(self, pipes: dict[int, Pipeline]) -> None:
        self.ctx.pipelines = dict(pipes)
        self.ctx.pipeline = next(iter(pipes.values()), None)

    def _start_sort_pipelines(self, *, blow_enabled: bool) -> None:
        """为每台相机建一条 sort 流水线并启动；任一失败则全部回收后抛出。"""
        pipes: dict[int, Pipeline] = {}
        try:
            for idx, cam_cfg in enumerate(self.cfg.cameras):
                cam = self.ctx.cameras[cam_cfg.id]
                p = Pipeline(self.ctx, cam, mode="sort", camera_index=idx)
                p.set_blow_enabled(blow_enabled)
                p.start()
                pipes[cam.id] = p
        except BaseException:
            for p in pipes.values():
                p.stop()
            raise
        self._set_pipelines(pipes)

    def _stop_pipelines(self) -> None:
        pipes = list(self.ctx.pipelines.values())
        self._set_pipelines({})
        for p in pipes:
            try:
                p.stop()
            except Exception:
                log.exception("停止流水线异常", extra={"camera": p.camera.id})

    def _require_backgrounds(self) -> None:
        """每台相机的分割背景必须可用（column 模式需已学习），否则 409 ``BACKGROUND_NOT_LEARNED``。

        在 SYNC 之前预检：不要先清零下位机编码器再因背景缺失失败。
        """
        settings = self.cfg.capture
        for cam_cfg in self.cfg.cameras:
            try:
                make_background(settings, self.ctx.backgrounds.get(cam_cfg.id))
            except ValueError as exc:
                raise ApiError(
                    "CONFLICT",
                    f"{exc}（请先学习相机 {cam_cfg.id} 的背景，或改用固定颜色背景）",
                    {
                        "state": self._sm.state.value,
                        "reasons": [BACKGROUND_NOT_LEARNED],
                        "camera_id": cam_cfg.id,
                    },
                ) from exc

    def _cancel_running_job(self, job_type: JobType, wait_s: float) -> None:
        """取消某类型正在跑的任务并最多等 ``wait_s`` 秒结束（等不到只记日志，不阻塞调用方）。"""
        job = self.ctx.jobs.running(job_type)
        if job is None:
            return
        self.ctx.jobs.cancel(job.job_id)
        try:
            self.ctx.jobs.wait(job.job_id, wait_s)
        except (TimeoutError, KeyError):
            log.warning("任务未在时限内结束", extra={"job_id": job.job_id, "type": job_type.value})

    def start(self) -> dict[str, Any]:
        """``POST /run/start``。

        - stopped → running：前置检查（含背景预检）→ 取消喷阀循环检测 → SYNC（编码器清零）+
          ``reset_line_counter`` → 启动流水线 → RUN；
        - paused → running：只发 RUN 并恢复吹气，**不** SYNC 也不重置行号（暂停期间编码器与行号同步冻结）；
          若分选流水线不在（采样后恢复失败），不重置行号地重建。

        409 原因：``NO_MODEL_DEPLOYED / CAMERA_DISCONNECTED / MCU_DISCONNECTED / SAMPLING_IN_PROGRESS / IN_FAULT``
        与 ``BACKGROUND_NOT_LEARNED``；相机开流失败 → ``CAMERA_DISCONNECTED``（已置相机故障）。
        """
        with self._lock:
            sm = self._sm
            state = sm.state
            reasons = S.check_start_preconditions(
                deployed_model_id=self.ctx.deployed_model_id,
                cameras_connected=all(c.connected for c in self.ctx.cameras.values()),
                mcu_connected=self.ctx.mcu.connected,
            )
            if state is RunState.sampling:
                reasons.append(S.SAMPLING_IN_PROGRESS)
            if state is RunState.fault:
                reasons.append(S.IN_FAULT)
            if self.ctx.box_lock.locked and state is not RunState.running:
                reasons.insert(0, S.LOCKED)
            if reasons:
                raise IllegalTransition(state, Event.start, reasons)
            if state is RunState.running:
                return {"run_state": state.value, "mcu_ack": True}
            self._require_backgrounds()
            if state is RunState.paused:
                self.ctx.mcu.run()
                if self.ctx.pipelines:
                    for p in self.ctx.pipelines.values():
                        p.set_blow_enabled(True)
                else:
                    try:
                        self._start_sort_pipelines(blow_enabled=True)
                    except PipelineError as exc:
                        self._stop_pipelines()
                        raise self._pipeline_start_error(exc) from exc
                new = sm.transition(Event.start)
                return {"run_state": new.value, "mcu_ack": True}
            # stopped：运行优先于正在进行的喷阀循环检测（任务收尾会下发 VALVE_TEST_STOP）
            self._cancel_running_job(JobType.valve_test, VALVE_TEST_WAIT_CANCEL_S)
            # 故障抖动后反应线程可能尚未回收旧流水线：先停掉，避免两条流水线共用一台相机
            self._stop_pipelines()
            self.ctx.stats.reset()
            for cam in self.ctx.cameras.values():
                cam.reset_line_counter()
            try:
                self._start_sort_pipelines(blow_enabled=True)
                self.ctx.mcu.run()
            except PipelineError as exc:
                self._stop_pipelines()
                raise self._pipeline_start_error(exc) from exc
            except BaseException:
                self._stop_pipelines()
                raise
            new = sm.transition(Event.start)
            log.info("开始运行", extra={"cameras": list(self.ctx.pipelines)})
            return {"run_state": new.value, "mcu_ack": True}

    def _pipeline_start_error(self, exc: PipelineError) -> ApiError:
        """流水线启动失败 → 带准确原因的 409（背景缺失 / 相机开流失败），其它视为内部错误。"""
        state = self._sm.state.value
        if isinstance(exc, BackgroundUnavailable):
            return ApiError(
                "CONFLICT", str(exc), {"state": state, "reasons": [BACKGROUND_NOT_LEARNED]}
            )
        if isinstance(exc, CameraStreamError):
            return ApiError(
                "CONFLICT",
                str(exc),
                {"state": state, "reasons": [S.CAMERA_DISCONNECTED], "camera_id": exc.camera_id},
            )
        return ApiError("INTERNAL", f"流水线启动失败: {exc}", {"state": state})

    def pause(self) -> dict[str, Any]:
        """``POST /run/pause``：PAUSE → 流水线停吹（继续分类统计）→ paused。"""
        with self._lock:
            sm = self._sm
            if sm.state is RunState.paused:
                return {"run_state": sm.state.value, "mcu_ack": True}
            if not sm.can(Event.pause):
                sm.transition(Event.pause)  # 抛出带原因的 IllegalTransition
            self.ctx.mcu.pause()
            for p in self.ctx.pipelines.values():
                p.set_blow_enabled(False)
            new = sm.transition(Event.pause)
            return {"run_state": new.value, "mcu_ack": True}

    def stop(self) -> dict[str, Any]:
        """``POST /run/stop``：取消采样 → STOP（失败只告警）→ 停流水线 → stopped（fault 态保持 fault）。"""
        self.ctx.cancel_auto_run()
        sampling = False
        with self._lock:
            sampling = self._sm.state is RunState.sampling
        if sampling:
            # 锁外等待：capture_task 的收尾（end_capture）需要拿锁
            self._cancel_running_job(JobType.capture, CAPTURE_WAIT_CANCEL_S)
        with self._lock:
            mcu_ack = True
            try:
                self.ctx.mcu.stop()
            except McuError as exc:
                mcu_ack = False
                log.warning("下发 STOP 失败", extra={"err": str(exc)})
            self._stop_pipelines()
            # 操作员的"停止"视为确认：清除流水线派生的故障（无帧超时 / 连续处理失败），
            # 全部故障清除后状态机回到 stopped，才允许再次 start；设备类故障仍由巡检 / 链路决定
            for cam_id in self.ctx.cameras:
                self.ctx.faults.clear(camera_fault_code(cam_id, "TIMEOUT"))
            self.ctx.faults.clear(PIPELINE_ERROR_FAULT)
            new = self._sm.transition(Event.stop)
            return {"run_state": new.value, "mcu_ack": mcu_ack}

    def quiesce(self) -> None:
        """进程退出前的收尾：停流水线、取消采样，不下发 MCU 指令（AppContext.stop 调用）。"""
        with self._lock:
            self._stop_pipelines()

    # ---- 采样生命周期（capture_task 调用）----
    def begin_capture(self, pipeline: Pipeline) -> None:
        """进入 sampling；来源为 paused 时挂起分选流水线（采样独占相机），并把 capture 流水线登记为 ``ctx.pipeline``。"""
        with self._lock:
            self._sm.transition(Event.capture_begin)
            if self._sm.previous is RunState.paused and self.ctx.pipelines:
                self._stop_pipelines()
                self._resume_after_capture = True
            else:
                self._resume_after_capture = False
            self._set_pipelines({pipeline.camera.id: pipeline})

    def end_capture(self, pipeline: Pipeline) -> RunState:
        """离开 sampling（已被 stop / 故障带走时忽略非法迁移）；回到 paused 时恢复分选流水线（不吹）。"""
        with self._lock:
            if self.ctx.pipeline is pipeline:
                self._set_pipelines({})
            try:
                new = self._sm.transition(Event.capture_end)
            except IllegalTransition as exc:
                new = self._sm.state
                log.info("采样结束时状态已改变", extra={"state": new.value, "why": exc.reasons})
            if new is RunState.paused and self._resume_after_capture:
                try:
                    self._start_sort_pipelines(blow_enabled=False)
                except Exception as exc:
                    log.exception("采样后恢复分选流水线失败")
                    self.ctx.faults.set("PIPELINE_ERROR", f"恢复流水线失败: {exc}")
            self._resume_after_capture = False
            return new

    # ---- 故障反应（AppContext 在故障置位后调用）----
    def on_fault_raised(self, code: str) -> None:
        """进入 fault：另起线程取消采样/喷阀检测任务、停流水线、尽力下发 STOP（不能在置故障的线程里 join 自己）。"""
        self.ctx.spawn(f"fault-react-{code}", self._react_to_fault, code)

    def _react_to_fault(self, code: str) -> None:
        """拿到 ``_lock`` 后 **复查** 状态机仍为 fault 再动作：故障抖动（置位后立刻清除）期间若操作员 /
        自动逻辑已重新 start，迟到的反应线程不得再 STOP + 停流水线（否则状态显示 running 而设备已停）。"""
        with self._lock:
            if self._sm.state is not RunState.fault:
                log.info(
                    "故障已清除且状态已改变，跳过故障处理",
                    extra={"fault": code, "state": self._sm.state.value},
                )
                return
            for jt in (JobType.capture, JobType.valve_test):
                job = self.ctx.jobs.running(jt)
                if job is not None:
                    self.ctx.jobs.cancel(job.job_id)
            had_pipelines = bool(self.ctx.pipelines)
            # 先让机器进入安全态（STOP），再回收流水线
            if (had_pipelines or code != S.MCU_DISCONNECTED) and self.ctx.mcu.connected:
                try:
                    self.ctx.mcu.stop()
                except McuError as exc:
                    log.warning("故障后下发 STOP 失败", extra={"fault": code, "err": str(exc)})
            self._stop_pipelines()
        log.warning("故障处理完成：流水线已停止", extra={"fault": code})

    # ==================================================================================
    # 参数
    # ==================================================================================

    def get_params(self) -> dict[str, Any]:
        """``GET /params``。"""
        cfg = self.cfg
        out: dict[str, Any] = {
            sec: getattr(cfg, sec).model_dump(mode="json") for sec in HMI_PARAM_SECTIONS
        }
        out["limits"] = self.ctx.config.limits()
        return out

    def update_params(self, section: str, patch: dict[str, Any]) -> dict[str, Any]:
        """``PUT /params/{section}``：校验 → 持久化 → 下发下位机（MCU 分组）→ 热更新流水线。

        - 下位机分组：成功 ``mcu_ack=True``；超时/断线 ``mcu_ack=False``（已持久化，重连后补发并以
          ``param_sync`` 事件通知）；NACK → 回滚配置并抛 ``McuNack``；
        - blow / capture：``mcu_ack=None``。
        """
        if section not in HMI_PARAM_SECTIONS:
            raise ConfigError("NOT_FOUND", f"未知参数分组: {section}", {"section": section})
        if not isinstance(patch, dict):
            raise ConfigError("VALIDATION", "请求体必须是对象", {"section": section})
        old = getattr(self.cfg, section).model_dump(mode="json")
        with self.ctx.suppress_param_sync():
            applied, warnings = self.ctx.config.update(section, patch)
        warnings = list(warnings)
        mcu_ack: bool | None = None
        if section in MCU_SECTIONS:
            params = P.params_for_section(self.cfg, section)
            try:
                self.ctx.mcu.set_params(params)
                mcu_ack = True
                self.ctx.events.publish(
                    "param_sync", {"section": section, "mcu_ack": True, "error": None}
                )
            except McuNack:
                with self.ctx.suppress_param_sync():
                    self.ctx.config.update(section, old)
                raise
            except (McuTimeout, McuDisconnected) as exc:
                mcu_ack = False
                self.ctx.mark_param_sync_pending(section)
                warnings.append(f"下位机未确认（{exc}），已保存，重连后自动补发")
                self.ctx.events.publish(
                    "param_sync", {"section": section, "mcu_ack": False, "error": str(exc)}
                )
        elif section == "capture":
            for p in list(self.ctx.pipelines.values()):
                try:
                    p.update_capture_settings(applied)  # type: ignore[arg-type]
                except PipelineError as exc:
                    warnings.append(f"相机 {p.camera.id} 流水线未能应用新参数: {exc}")
        elif section == "blow":
            for p in list(self.ctx.pipelines.values()):
                p.update_blow(applied)  # type: ignore[arg-type]
        return {
            "applied": applied.model_dump(mode="json"),
            "mcu_ack": mcu_ack,
            "warnings": warnings,
        }

    # ==================================================================================
    # 喷阀检测
    # ==================================================================================

    @staticmethod
    def _busy_reason(state: RunState) -> str:
        """非 stopped 状态拒绝操作时的 409 原因常量。paused 视为运行会话的一部分（ALREADY_RUNNING）。"""
        if state is RunState.fault:
            return S.IN_FAULT
        if state is RunState.sampling:
            return S.SAMPLING_IN_PROGRESS
        return S.ALREADY_RUNNING

    def _reject_if_busy(self, what: str) -> None:
        """喷阀检测/复位只允许 stopped 或 fault：running / paused / sampling 一律 409。

        paused 也拒绝：VALVE_TEST_CYCLE 会把下位机带到 VALVE_TEST、结束后变 STOPPED，而后端仍是 paused，
        两边状态不一致。调用方须持有 ``_lock``（与 start() 串行）。
        """
        state = self._sm.state
        if state in (RunState.running, RunState.paused, RunState.sampling):
            raise ApiError(
                "CONFLICT",
                f"{state.value} 状态不允许{what}（需先停止）",
                {"state": state.value, "reasons": [self._busy_reason(state)]},
            )

    def _check_hole(self, hole: int, name: str = "hole") -> int:
        total = self.cfg.total_nozzles
        if isinstance(hole, bool) or not isinstance(hole, int) or not (1 <= hole <= total):
            raise ConfigError(
                "PARAM_OUT_OF_RANGE",
                f"{name} = {hole} 超出范围 1~{total}",
                {"field": name, "input": hole, "range": [1, total]},
            )
        return hole

    def _check_blow_ms(self, duration_ms: float | None) -> float | None:
        """手动吹气 / 喷阀检测的开阀时长（ms）；None 表示用 ``valve.test_blow``。"""
        if duration_ms is None:
            return None
        hi = float(self.cfg.valve.max_blow)
        if (
            isinstance(duration_ms, bool)
            or not isinstance(duration_ms, (int, float))
            or not (0.1 <= float(duration_ms) <= hi)
        ):
            raise ConfigError(
                "PARAM_OUT_OF_RANGE",
                f"duration_ms = {duration_ms} 超出范围 0.1~{hi:g}（上限是喷阀参数里的单次开阀时长上限）",
                {"field": "duration_ms", "input": duration_ms, "range": [0.1, hi]},
            )
        return float(duration_ms)

    def valve_test_single(self, hole: int, duration_ms: float | None = None) -> dict[str, Any]:
        """``POST /valve/test/single``（running / paused / sampling → 409）。"""
        with self._lock:
            self._reject_if_busy("单阀检测")
            self._check_hole(hole)
            self.ctx.mcu.valve_test_single(hole, self._check_blow_ms(duration_ms))
        with contextlib.suppress(ConfigError), self.ctx.suppress_param_sync():
            self.ctx.config.update("valve_test", {"hole": hole})
        return {"accepted": True}

    def blow_range(self, first: int, last: int, duration_ms: float | None = None) -> dict[str, Any]:
        """``POST /mcu/debug/blow``：第 ``first``~``last`` 号喷嘴各吹一次（running / paused / sampling → 409）。

        用单阀检测指令逐个下发（下位机在停止状态下不执行 EJECT），所以各喷嘴先后差一个应答的时间，
        不是严格同时。
        """
        with self._lock:
            self._reject_if_busy("手动吹气")
            self._check_hole(first, "first")
            self._check_hole(last, "last")
            if first > last:
                raise ConfigError(
                    "VALIDATION",
                    f"first({first}) 不能大于 last({last})",
                    {"first": first, "last": last},
                )
            ms = self._check_blow_ms(duration_ms)
            for hole in range(first, last + 1):
                self.ctx.mcu.valve_test_single(hole, ms)
        return {"accepted": True, "count": last - first + 1}

    def mcu_debug(self) -> dict[str, Any]:
        """``GET /mcu/debug``：吹气调试页用的下位机链路快照。"""
        mcu = self.ctx.mcu
        pipe = self.ctx.pipeline
        pstats = None
        if pipe is not None:
            st = pipe.stats()
            pstats = {
                k: st[k]
                for k in (
                    "mode",
                    "running",
                    "blown",
                    "eject_sent",
                    "eject_failed",
                    "eject_skipped",
                    "send_dropped",
                    "last_latency_ms",
                    "line_rate_est",
                    "chunk_lines",
                    "eject_late",
                    "eject_past_close",
                    "eject_shifted",
                    "eject_too_late",
                    "lead_ms_min",
                    "lead_ms_p50",
                    "lead_ms_max",
                    "early_sent",
                    "early_extended",
                    "neighbor_extended",
                    "busy_wait_ms",
                    "busy_segment_ms",
                    "busy_classify_ms",
                    "classifier_backend",
                    "classify_prep_ms",
                    "classify_infer_ms",
                    "classify_batch",
                )
                if k in st
            }
        return {
            "run_state": self.ctx.run_state,
            "status": mcu.status.to_dict(),
            "link": mcu.debug_info(),
            "valve": self.cfg.valve.model_dump(),
            "nozzles": self.cfg.total_nozzles,
            "pipeline": pstats,
        }

    def valve_test_cycle(
        self,
        frm: int,
        to: int,
        interval_ms: int,
        duration_ms: float | None = None,
        once: bool = False,
    ) -> dict[str, Any]:
        """``POST /valve/test/cycle``：后台任务，``valve_test_stop`` / 取消任务结束（running / paused / sampling → 409）。

        ``once``：从 from 到 to 各吹一次就自己结束（总控开机自检用），不循环。
        """
        with self._lock:
            self._reject_if_busy("循环检测")
            self._check_hole(frm, "from")
            self._check_hole(to, "to")
            if frm > to:
                raise ConfigError(
                    "VALIDATION", f"from({frm}) 不能大于 to({to})", {"from": frm, "to": to}
                )
            if (
                isinstance(interval_ms, bool)
                or not isinstance(interval_ms, int)
                or not (1 <= interval_ms <= 65535)
            ):
                raise ConfigError(
                    "PARAM_OUT_OF_RANGE",
                    f"interval_ms = {interval_ms} 超出范围 1~65535",
                    {"field": "interval_ms", "input": interval_ms, "range": [1, 65535]},
                )
            ms = self._check_blow_ms(duration_ms)
            job = self.ctx.jobs.submit(
                JobType.valve_test,
                valve_test_cycle_task(self.ctx, frm, to, interval_ms, ms, once=once),
                meta={"from": frm, "to": to, "interval_ms": interval_ms, "once": once},
            )
        return {"job_id": job.job_id}

    def valve_test_stop(self) -> dict[str, Any]:
        """``POST /valve/test/stop``。"""
        job = self.ctx.jobs.running(JobType.valve_test)
        self._cancel_running_job(JobType.valve_test, VALVE_TEST_WAIT_CANCEL_S)
        try:
            self.ctx.mcu.valve_test_stop()
        except McuError as exc:
            if job is None:
                raise
            log.warning("VALVE_TEST_STOP 失败（任务已取消）", extra={"err": str(exc)})
        return {"stopped": True}

    def valve_reset(self) -> dict[str, Any]:
        """``POST /valve/reset``（running / paused / sampling → 409）。"""
        with self._lock:
            self._reject_if_busy("喷阀复位")
            self.ctx.mcu.valve_reset()
        return {"accepted": True, "mcu_ack": True}

    # ==================================================================================
    # 相机
    # ==================================================================================

    def list_cameras(self) -> list[dict[str, Any]]:
        """``GET /cameras``。"""
        out = []
        for cam_cfg in self.cfg.cameras:
            cam = self.ctx.cameras[cam_cfg.id]
            d = cam.info().to_dict()
            d["name"] = cam_cfg.name
            d["connected"] = cam.connected
            d["streaming"] = cam.streaming
            out.append(d)
        return out

    def _require_online(self, camera_id: int) -> Camera:
        cam = self._camera(camera_id)
        if not cam.connected:
            raise DeviceOffline("camera", f"相机 {camera_id} 离线", camera_id=camera_id)
        return cam

    def camera_params(self, camera_id: int) -> dict[str, Any]:
        """``GET /cameras/{id}/params``（从相机实时读取 + 算力盒侧的起止像素/块高 + limits）。"""
        cam = self._require_online(camera_id)
        try:
            params = cam.get_params()
        except CameraDisconnected as exc:
            raise DeviceOffline("camera", str(exc), camera_id=camera_id) from exc
        cam_cfg = self.cfg.camera(camera_id)
        d = params.to_dict()
        d.update(
            {
                "start_px": cam_cfg.start_px,
                "end_px": cam_cfg.end_px,
                "nozzle_reverse": cam_cfg.nozzle_reverse,
                "wb_ratio": self._read_wb_ratio(cam),
                "wb_ratio_saved": cam_cfg.wb_ratio,
                "runtime_chunk_lines": cam_cfg.runtime_chunk_lines,
                "nozzles": cam_cfg.nozzles,
                "limits": camera_limits(),
                "actual_line_rate_hz": self._actual_line_rate(cam),
                "preamp_gain_options": self._preamp_gain_options(cam),
            }
        )
        return d

    @staticmethod
    def _preamp_gain_options(cam: Camera) -> list[float]:
        """相机支持的前置放大器增益档位（不支持 / 读取失败为空）。"""
        try:
            return cam.preamp_gain_options()
        except CameraError:
            return []

    @staticmethod
    def _read_wb_ratio(cam: Camera) -> list[int] | None:
        """相机里当前的白平衡系数（读不到为 None）；读取失败不影响别的操作。"""
        try:
            v = cam.wb_ratio()
        except CameraError:
            return None
        return None if v is None else [int(x) for x in v]

    def _save_wb_ratio(self, camera_id: int, cam: Camera, patch: dict[str, Any]) -> CameraConfig:
        """做完一次白平衡后：把相机算出的系数读出来，和 ``patch`` 一起存进配置。"""
        ratio = self._read_wb_ratio(cam)
        if ratio is not None:
            patch = {**patch, "wb_ratio": ratio}
        try:
            applied_cfg, _ = self.ctx.config.update_camera(camera_id, patch)
        except ConfigError:
            # 相机读回的系数超出配置允许的范围：系数不存，其余照常保存
            patch.pop("wb_ratio", None)
            applied_cfg, _ = self.ctx.config.update_camera(camera_id, patch)
        return applied_cfg

    @staticmethod
    def _actual_line_rate(cam: Camera) -> float | None:
        """相机实际行频（读不到为 None）；读取失败不影响参数查询。"""
        try:
            v = cam.resulting_line_rate()
        except CameraError:
            return None
        return None if v is None else round(float(v), 1)

    @staticmethod
    def _check_exposure_fits(before: CameraConfig, patch: dict[str, Any], camera_id: int) -> None:
        """内触发时曝光时间必须短于一行的时间（1e6 / 行频 µs），否则相机会自己把实际行频降下来。

        只在本次请求改了曝光 / 行频 / 触发时检查，已存在的旧组合不妨碍改别的参数。
        """
        if not any(k in patch for k in ("exposure_us", "line_rate_hz", "trigger")):
            return
        trigger = patch.get("trigger", before.trigger)
        try:
            exposure = float(patch.get("exposure_us", before.exposure_us))
            rate = float(patch.get("line_rate_hz", before.line_rate_hz))
        except (TypeError, ValueError):
            return  # 类型不对交给后面的模型校验报错
        if trigger != "internal" or rate <= 0:
            return
        line_us = 1e6 / rate
        if exposure >= line_us:
            raise ConfigError(
                "PARAM_OUT_OF_RANGE",
                f"曝光时间 {exposure:g} µs 超过了行频 {rate:g} Hz 下一行的时间 {line_us:.1f} µs，"
                f"相机会自动降低实际行频。请把曝光改到 {int(line_us * 0.9)} µs 以下，或降低行频",
                {
                    "camera_id": camera_id,
                    "errors": [
                        {"field": "exposure_us", "value": exposure, "max": round(line_us, 1)}
                    ],
                },
            )

    def update_camera_params(self, camera_id: int, patch: dict[str, Any]) -> dict[str, Any]:
        """``PUT /cameras/{id}/params``：校验持久化 → 在线则下发相机 → 起止像素/offset 变化热更新喷头映射。"""
        cam = self._camera(camera_id)
        if not isinstance(patch, dict):
            raise ConfigError("VALIDATION", "请求体必须是对象", {"camera_id": camera_id})
        before = self.cfg.camera(camera_id)
        self._check_exposure_fits(before, patch, camera_id)
        applied_cfg, warnings = self.ctx.config.update_camera(camera_id, patch)
        warnings = list(warnings)
        device_changed = any(k in patch for k in DEVICE_PARAM_FIELDS)
        if "wb_ratio" in patch:
            cam.cfg = applied_cfg  # 驱动下发时从 cfg 取要写回的白平衡系数
        if device_changed:
            if cam.connected:
                try:
                    actual = cam.set_params(CameraParams.from_config(applied_cfg))
                except CameraDisconnected as exc:
                    warnings.append(f"相机掉线，参数已保存，连接后生效: {exc}")
                except CameraError as exc:
                    warnings.append(f"相机拒绝参数，已保存但未生效: {exc}")
                else:
                    diffs = {
                        k: v for k, v in actual.to_dict().items() if v != getattr(applied_cfg, k)
                    }
                    if applied_cfg.preamp_gain is None:
                        diffs.pop("preamp_gain", None)  # 没设过：相机是多少就是多少
                    if "preamp_gain" in diffs:
                        got = diffs["preamp_gain"]
                        warnings.append(
                            "相机不支持设置前置放大器增益"
                            if got is None
                            else f"前置放大器增益没有按设定生效，相机当前是 {got:g} 倍"
                        )
                        with contextlib.suppress(ConfigError):
                            applied_cfg, _ = self.ctx.config.update_camera(
                                camera_id, {"preamp_gain": diffs.pop("preamp_gain")}
                            )
                    if diffs:
                        warnings.append(
                            "相机按步进对齐了部分参数: "
                            + ", ".join(f"{k} → {v}" for k, v in diffs.items())
                        )
                        with contextlib.suppress(ConfigError):
                            applied_cfg, _ = self.ctx.config.update_camera(camera_id, diffs)
                    if patch.get("awb_mode") == "once":
                        # 这次下发里做了一次白平衡：把新系数存下来，否则下次会被旧的盖回去
                        applied_cfg = self._save_wb_ratio(camera_id, cam, {"awb_mode": "off"})
            else:
                warnings.append("相机离线，参数已保存，连接后生效")
            if self._pipeline_for(camera_id) is not None and any(
                k in patch for k in ("width", "offset_x", "height", "runtime_chunk_lines")
            ):
                warnings.append("图像尺寸/块高变化需重新开始运行后生效")
        cam.cfg = applied_cfg
        if any(getattr(before, k) != getattr(applied_cfg, k) for k in NOZZLE_FIELDS):
            pipe = self._pipeline_for(camera_id)
            if pipe is not None:
                pipe.update_nozzle_map(
                    NozzleMap.from_camera(applied_cfg, self._camera_index(camera_id)),
                    offset_x=applied_cfg.offset_x,
                )
        out = CameraParams.from_config(applied_cfg).to_dict()
        if out["preamp_gain"] is None and "preamp_gain" not in patch:
            del out["preamp_gain"]  # 没设过：相机保持自己的值，不报成"空"
        out.update(
            {
                "start_px": applied_cfg.start_px,
                "end_px": applied_cfg.end_px,
                "nozzle_reverse": applied_cfg.nozzle_reverse,
                "wb_ratio_saved": applied_cfg.wb_ratio,
                "runtime_chunk_lines": applied_cfg.runtime_chunk_lines,
            }
        )
        return {"applied": out, "warnings": warnings}

    def awb_once(self, camera_id: int) -> dict[str, Any]:
        """``POST /cameras/{id}/awb-once``：做一次白平衡并把配置锁定为 ``off``。"""
        cam = self._require_online(camera_id)
        try:
            cam.awb_once()
        except CameraDisconnected as exc:
            raise DeviceOffline("camera", str(exc), camera_id=camera_id) from exc
        applied_cfg = self._save_wb_ratio(camera_id, cam, {"awb_mode": "off"})
        cam.cfg = applied_cfg
        return {"applied": True, "wb_ratio": applied_cfg.wb_ratio}

    def nozzle_map(self, camera_id: int) -> dict[str, Any]:
        """``GET /cameras/{id}/nozzle-map``。"""
        cam_cfg = self.cfg.camera(camera_id)
        return NozzleMap.from_camera(cam_cfg, self._camera_index(camera_id)).to_dict()

    # ---- 图像获取与落盘 ----
    def _collect_timeout(self, camera_id: int, height: int) -> float:
        """运行中拼块的等待上限：约 3 倍"按行频走完 height 行"的时间，夹在 1~5 s。"""
        rate = max(1, int(self.cfg.camera(camera_id).line_rate_hz))
        return min(SNAPSHOT_COLLECT_MAX_S, max(SNAPSHOT_COLLECT_MIN_S, 3.0 * height / rate))

    def _grab_image(self, camera_id: int, height: int) -> tuple[np.ndarray, list[str]]:
        """取一幅 ``height`` 行的图像：流水线在跑时累积其连续块拼到请求高度（不打断采集），否则单次采集。

        返回 ``(image, warnings)``；运行中在时限内拼不够 ``height`` 行时返回已拼到的高度并给出 warning。
        """
        pipe = self._pipeline_for(camera_id)
        if pipe is not None and pipe.running:
            frames = pipe.collect_lines(height, self._collect_timeout(camera_id, height))
            if frames:
                image = (
                    frames[0].image
                    if len(frames) == 1
                    else np.concatenate([f.image for f in frames], axis=0)
                )
                image = np.ascontiguousarray(image[:height])
                warnings: list[str] = []
                if image.shape[0] < height:
                    warnings.append(
                        f"运行中快照取自流水线连续块，时限内仅拼到 {image.shape[0]} 行（请求 {height}）"
                    )
                return image, warnings
            raise ApiError(
                "INTERNAL",
                f"相机 {camera_id} 运行中未能从流水线取得图像",
                {"camera_id": camera_id, "state": self._sm.state.value},
            )
        cam = self._require_online(camera_id)
        try:
            return cam.snapshot(height), []
        except CameraDisconnected as exc:
            raise DeviceOffline("camera", str(exc), camera_id=camera_id) from exc
        except CameraError as exc:
            raise ApiError("INTERNAL", f"相机 {camera_id} 采集失败: {exc}") from exc

    def _background_for(self, camera_id: int, settings: CaptureSettings):
        try:
            return make_background(settings, self.ctx.backgrounds.get(camera_id))
        except ValueError as exc:
            raise ApiError(
                "CONFLICT",
                str(exc),
                {"reasons": ["BACKGROUND_NOT_LEARNED"], "camera_id": camera_id},
            ) from exc

    def _write_jpeg(self, sub_dir: str, name: str, rgb: np.ndarray, max_width: int) -> str:
        """缩放到 ``max_width``、JPEG 编码、原子写入 ``{data_dir}/{sub_dir}/{name}``，并裁剪旧文件；返回 URL。"""
        h, w = rgb.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            rgb = cv2.resize(
                rgb, (max_width, max(1, round(h * scale))), interpolation=cv2.INTER_AREA
            )
        ok, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), SNAPSHOT_JPEG_QUALITY],
        )
        if not ok:
            raise ApiError("INTERNAL", "JPEG 编码失败")
        target_dir = ensure_dir(self.ctx.data_dir / sub_dir)
        atomic_write_bytes(target_dir / name, buf.tobytes(), fsync=False)
        self._prune_dir(target_dir, int(self.cfg.system.max_snapshots_kept), protect=name)
        return f"/static/{sub_dir}/{name}"

    @staticmethod
    def _prune_dir(
        directory: Path, keep: int, protect: str | None = None, pattern: str = "*.jpg"
    ) -> None:
        """只保留文件名最新的 ``keep`` 张；``protect``（刚写入的那张）永不删除。

        文件名带时间戳。算力盒没有联网对时，时钟可能回到 1970 年，新文件的名字反而排在最前面，
        不保护的话刚写完就被当成"最旧的"删掉，界面拿到的地址打不开。
        """
        try:
            files = sorted(
                (p for p in directory.glob(pattern) if p.is_file() and p.name != protect),
                key=lambda p: p.name,
            )
        except OSError:
            return
        if protect is not None:
            keep -= 1
        for p in files[: max(0, len(files) - keep)]:
            with contextlib.suppress(OSError):
                p.unlink()

    def snapshot_image(
        self, camera_id: int, height: int, max_width: int = PREVIEW_MAX_WIDTH, overlay: bool = False
    ) -> dict[str, Any]:
        """``POST /cameras/{id}/snapshot``：运行/采样中把流水线的连续块拼到请求高度，否则单次采集；可叠画分割框。

        响应 ``{"image_url", "width", "height", "warnings", ["count"]}``：``height`` 为实际图像高度，运行中
        时限内拼不满时小于请求值并在 ``warnings`` 说明。
        """
        if (
            isinstance(height, bool)
            or not isinstance(height, int)
            or not (1 <= height <= MAX_SENSOR_PX)
        ):
            raise ConfigError(
                "PARAM_OUT_OF_RANGE",
                f"height = {height} 超出范围 1~{MAX_SENSOR_PX}",
                {"field": "height", "input": height, "range": [1, MAX_SENSOR_PX]},
            )
        if (
            isinstance(max_width, bool)
            or not isinstance(max_width, int)
            or not (16 <= max_width <= 16384)
        ):
            raise ConfigError(
                "PARAM_OUT_OF_RANGE",
                f"max_width = {max_width} 超出范围 16~16384",
                {"field": "max_width", "input": max_width, "range": [16, 16384]},
            )
        self._camera(camera_id)
        image, warnings = self._grab_image(camera_id, height)
        h, w = image.shape[:2]
        count = None
        if overlay:
            settings = self.cfg.capture
            bg = self._background_for(camera_id, settings)
            particles = segment(image, bg, settings)
            image = draw_overlay(image, particles)
            count = len(particles)
        url = self._write_jpeg("snapshots", f"cam{camera_id}_{_now_stamp()}.jpg", image, max_width)
        out: dict[str, Any] = {
            "image_url": url,
            "width": int(w),
            "height": int(h),
            "warnings": warnings,
        }
        if count is not None:
            out["count"] = count
        return out

    def capture_preview(
        self, camera_id: int, settings_override: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """``POST /capture/preview``：用（临时覆盖的）采集设置分割一帧并叠画，写入 ``previews/``。"""
        cam_cfg = self.cfg.camera(camera_id)
        settings = self.cfg.capture
        if settings_override:
            if not isinstance(settings_override, dict):
                raise ConfigError("VALIDATION", "settings 必须是对象", {})
            try:
                settings = CaptureSettings.model_validate(
                    deep_merge(settings.model_dump(mode="json"), settings_override)
                )
            except ValidationError as exc:
                raise validation_error_to_config_error(exc) from None
        image, warnings = self._grab_image(camera_id, cam_cfg.height)
        bg = self._background_for(camera_id, settings)
        particles = segment(image, bg, settings)
        overlay = draw_overlay(image, particles)
        url = self._write_jpeg(
            "previews", f"cam{camera_id}_{_now_stamp()}.jpg", overlay, PREVIEW_MAX_WIDTH
        )
        return {
            "image_url": url,
            "particles": [{"bbox": list(p.bbox), "area_px": int(p.area)} for p in particles],
            "count": len(particles),
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "warnings": warnings,
        }

    # ---- 分割背景（学习逐列背景 / 取固定背景色）----
    def background_status(self, camera_id: int) -> dict[str, Any]:
        """``GET /cameras/{id}/background``：当前背景模式、固定背景色、逐列背景是否已学习。"""
        self._camera(camera_id)
        settings = self.cfg.capture
        col = self.ctx.backgrounds.get(camera_id)
        learned = col is not None and col.ready
        return {
            "camera_id": camera_id,
            "bg_mode": settings.bg_mode,
            "bg_color": list(settings.bg_color),
            "bg_threshold": float(settings.bg_threshold),
            "ready": settings.bg_mode == "color" or learned,
            "column": {
                "learned": learned,
                "width": col.width if learned else None,
                "frames": col.frames_used if learned else None,
                "learned_at": col.learned_at if learned else None,
            },
        }

    def learn_background(
        self, camera_id: int, frames: int | None = None, apply: bool = True
    ) -> dict[str, Any]:
        """``POST /cameras/{id}/background/learn``：用空皮带帧学习逐列背景并保存、立即生效。

        只允许 stopped / fault（running / paused / sampling → 409，与喷阀检测同口径）：学习期间画面里
        不能有物料，且要独占相机单次采集。``apply=True`` 时同时把 ``capture.bg_mode`` 切到 ``column``。
        """
        n = self.cfg.capture.bg_learn_frames if frames is None else frames
        if isinstance(n, bool) or not isinstance(n, int) or not (1 <= n <= BG_LEARN_FRAMES_MAX):
            raise ConfigError(
                "PARAM_OUT_OF_RANGE",
                f"frames = {n} 超出范围 1~{BG_LEARN_FRAMES_MAX}",
                {"field": "frames", "input": n, "range": [1, BG_LEARN_FRAMES_MAX]},
            )
        cam_cfg = self.cfg.camera(camera_id)
        t0 = time.perf_counter()
        bg = ColumnBackground()
        last: list[np.ndarray] = []

        def _frames():
            for _ in range(n):
                img = cam.snapshot(cam_cfg.height)
                last[:] = [img]
                yield img

        with self._lock:
            self._reject_if_busy("学习背景")
            cam = self._require_online(camera_id)
            try:
                bg.learn(_frames())
            except CameraDisconnected as exc:
                raise DeviceOffline("camera", str(exc), camera_id=camera_id) from exc
            except CameraError as exc:
                raise ApiError("INTERNAL", f"相机 {camera_id} 采集失败: {exc}") from exc
            except ValueError as exc:
                raise ApiError("INTERNAL", f"学习背景失败: {exc}") from exc
            path = background_path(self.ctx.data_dir, camera_id)
            try:
                ensure_dir(path.parent)
                bg.save(path)
            except OSError as exc:
                raise ApiError("INTERNAL", f"保存背景失败: {exc}") from exc
            self.ctx.backgrounds[camera_id] = bg
        warnings: list[str] = []
        if apply and self.cfg.capture.bg_mode != "column":
            warnings += self.update_params("capture", {"bg_mode": "column"})["warnings"]
        url = self._write_jpeg(
            "snapshots", f"cam{camera_id}_{_now_stamp()}.jpg", last[0], PREVIEW_MAX_WIDTH
        )
        log.info(
            "列背景已学习（接口）",
            extra={"camera": camera_id, "frames": bg.frames_used, "width": bg.width},
        )
        return {
            "camera_id": camera_id,
            "bg_mode": self.cfg.capture.bg_mode,
            "width": bg.width,
            "frames": bg.frames_used,
            "learned_at": bg.learned_at,
            "seconds": round(time.perf_counter() - t0, 2),
            "image_url": url,
            "warnings": warnings,
        }

    def sample_background_color(
        self,
        camera_id: int,
        roi: Sequence[int] | None = None,
        height: int | None = None,
        apply: bool = True,
    ) -> dict[str, Any]:
        """``POST /cameras/{id}/background/color``：拍一幅图，取选区（缺省整幅）的中位数颜色作固定背景色。

        ``roi = [x0, y0, x1, y1]`` 为原图像素坐标（左闭右开），选区内应只有空皮带。``apply=True`` 时把
        ``capture.bg_mode`` 切到 ``color`` 并写入 ``bg_color``（运行中热生效）。``distance_p99`` 是选区内
        99% 像素与该颜色的 Lab 色差，明显大于 ``bg_threshold`` 说明选区不均匀。
        """
        cam_cfg = self.cfg.camera(camera_id)
        h_req = cam_cfg.height if height is None else height
        if (
            isinstance(h_req, bool)
            or not isinstance(h_req, int)
            or not (1 <= h_req <= MAX_SENSOR_PX)
        ):
            raise ConfigError(
                "PARAM_OUT_OF_RANGE",
                f"height = {h_req} 超出范围 1~{MAX_SENSOR_PX}",
                {"field": "height", "input": h_req, "range": [1, MAX_SENSOR_PX]},
            )
        image, warnings = self._grab_image(camera_id, h_req)
        h, w = image.shape[:2]
        if roi is None:
            x0, y0, x1, y1 = 0, 0, w, h
        else:
            ok = (
                len(roi) == 4
                and all(isinstance(v, int) and not isinstance(v, bool) for v in roi)
                and 0 <= roi[0] < roi[2] <= w
                and 0 <= roi[1] < roi[3] <= h
            )
            if not ok:
                raise ConfigError(
                    "PARAM_OUT_OF_RANGE",
                    f"roi = {list(roi)} 无效：需要 [x0, y0, x1, y1]，且 0 ≤ x0 < x1 ≤ {w}、0 ≤ y0 < y1 ≤ {h}",
                    {"field": "roi", "input": list(roi), "range": [0, 0, w, h]},
                )
            x0, y0, x1, y1 = (int(v) for v in roi)
        region = image[y0:y1, x0:x1]
        step = max(1, int(np.ceil(np.sqrt(region.shape[0] * region.shape[1] / BG_COLOR_SAMPLE_PX))))
        region = np.ascontiguousarray(region[::step, ::step])
        color = [int(v) for v in np.rint(np.median(region.reshape(-1, 3), axis=0))]
        p99 = float(np.percentile(ColorBackground(color).distance(region), 99))
        threshold = float(self.cfg.capture.bg_threshold)
        warnings = list(warnings)
        if p99 > threshold:
            warnings.append(
                f"选区内颜色不均匀（99% 像素色差 {p99:.1f}，大于背景阈值 {threshold:g}）："
                "选区里可能有物料，或皮带明暗差异较大，可调大阈值或改用逐列背景"
            )
        if apply:
            warnings += self.update_params("capture", {"bg_mode": "color", "bg_color": color})[
                "warnings"
            ]
        url = self._write_jpeg(
            "snapshots", f"cam{camera_id}_{_now_stamp()}.jpg", image, PREVIEW_MAX_WIDTH
        )
        return {
            "camera_id": camera_id,
            "bg_color": color,
            "applied": bool(apply),
            "bg_mode": self.cfg.capture.bg_mode,
            "bg_threshold": threshold,
            "distance_p99": round(p99, 2),
            "roi": [x0, y0, x1, y1],
            "image_url": url,
            "width": int(w),
            "height": int(h),
            "warnings": warnings,
        }

    # ---- 预览源 ----
    def acquire_preview(self, camera_id: int) -> PreviewHandle:
        """WS 预览取帧句柄（引用计数；流水线在跑时共用其帧，否则按需开流）。"""
        self._camera(camera_id)
        with self._preview_lock:
            src = self._previews.get(camera_id)
            if src is None:
                src = _PreviewSource(self, camera_id)
                self._previews[camera_id] = src
            src.acquire()
        return PreviewHandle(src)

    def preview_holders(self, camera_id: int) -> int:
        with self._preview_lock:
            src = self._previews.get(camera_id)
            return src.refcount if src is not None else 0

    # ==================================================================================
    # 模型
    # ==================================================================================

    def list_models(self) -> list[dict[str, Any]]:
        """``GET /models``。"""
        return self.ctx.store.list(self.ctx.deployed_model_id)

    def current_model(self) -> dict[str, Any] | None:
        """``GET /models/current``。"""
        mid = self.ctx.deployed_model_id
        if mid is None:
            return None
        return self.ctx.store.describe(mid, mid)

    def create_model(self, model_id: int, name: str = "", description: str = "") -> dict[str, Any]:
        """``POST /models/{id}``。"""
        self.ctx.store.create(model_id, name, description)
        return self.ctx.store.describe(model_id, self.ctx.deployed_model_id)

    def patch_model(self, model_id: int, patch: dict[str, Any]) -> dict[str, Any]:
        """``PATCH /models/{id}``（name / description）。"""
        if not isinstance(patch, dict):
            raise StoreError("VALIDATION", "请求体必须是对象", {"id": model_id})
        fields = {k: v for k, v in patch.items() if k in ("name", "description")}
        unknown = sorted(set(patch) - set(fields))
        if unknown:
            raise StoreError("VALIDATION", f"不允许修改的字段: {unknown}", {"unknown": unknown})
        if fields:
            self.ctx.store.update_meta(model_id, **fields)
        else:
            self.ctx.store.meta(model_id)
        return self.ctx.store.describe(model_id, self.ctx.deployed_model_id)

    def _job_touching_model(
        self,
        model_id: int,
        types: Sequence[JobType] = ALL_JOB_TYPES,
        *,
        exclude_job_id: str | None = None,
        backup_target_only: bool = False,
    ) -> str | None:
        """返回正在（排队/运行）操作 ``model_id`` 的任务 id，没有则 None。

        Args:
            types: 只看这些类型。
            exclude_job_id: 忽略该任务（训练任务收尾时提交自动重部署，要排除自己）。
            backup_target_only: 备份任务只按目标模型匹配（备份的源只读，不与部署/训练冲突）。
        """
        for jt in types:
            job = self.ctx.jobs.running(jt)
            if job is None or job.job_id == exclude_job_id:
                continue
            if jt is JobType.backup:
                hit = job.meta.get("target_id") == model_id or (
                    not backup_target_only and job.model_id == model_id
                )
            else:
                hit = job.model_id == model_id
            if hit:
                return job.job_id
        return None

    def _reject_if_model_busy(self, model_id: int, busy: str | None, what: str) -> None:
        if busy is not None:
            raise StoreError(
                "CONFLICT",
                f"模型 {model_id} 有任务在执行（{busy}），不能{what}",
                {"id": model_id, "job_id": busy},
            )

    def delete_model(self, model_id: int) -> None:
        """``DELETE /models/{id}``：当前部署 / 有任务在用 → CONFLICT。"""
        deployed = self.ctx.deployed_model_id
        if deployed == model_id:
            raise StoreError("CONFLICT", f"模型 {model_id} 正在使用，不能删除", {"id": model_id})
        busy = self._job_touching_model(model_id)
        if busy is not None:
            raise StoreError(
                "CONFLICT",
                f"模型 {model_id} 有任务在执行（{busy}）",
                {"id": model_id, "job_id": busy},
            )
        self.ctx.store.delete(model_id, deployed)

    def backup_model(
        self, model_id: int, target_id: int, overwrite: bool = False
    ) -> dict[str, Any]:
        """``POST /models/{id}/backup``。"""
        store = self.ctx.store
        store.meta(model_id)  # NOT_FOUND
        store.model_dir(target_id)  # 范围校验
        if target_id == self.ctx.deployed_model_id:
            raise StoreError(
                "CONFLICT", f"目标模型 {target_id} 正在使用，不能覆盖", {"target_id": target_id}
            )
        if store.exists(target_id) and not overwrite:
            raise StoreError(
                "CONFLICT",
                f"目标模型 {target_id} 已存在，需确认覆盖",
                {"src": model_id, "dst": target_id},
            )
        busy = self._job_touching_model(target_id)
        if busy is not None:
            raise StoreError(
                "CONFLICT", f"目标模型 {target_id} 有任务在执行（{busy}）", {"job_id": busy}
            )
        job = self.ctx.jobs.submit(
            JobType.backup,
            backup_task(self.ctx, model_id, target_id, bool(overwrite)),
            model_id=model_id,
            meta={"target_id": target_id, "overwrite": bool(overwrite)},
        )
        return {"job_id": job.job_id}

    def deploy_model(self, model_id: int, *, exclude_job_id: str | None = None) -> dict[str, Any]:
        """``POST /models/{id}/deploy``：未训练 → CONFLICT；该模型正在训练 / 被备份覆盖 → CONFLICT。

        Args:
            exclude_job_id: 互斥检查时忽略的任务（``train_task`` 收尾提交自动重部署时传自己的 job_id）。
        """
        store = self.ctx.store
        store.meta(model_id)
        if not store.trained(model_id):
            raise StoreError("CONFLICT", f"模型 {model_id} 未训练", {"id": model_id})
        busy = self._job_touching_model(
            model_id,
            (JobType.train, JobType.backup),
            exclude_job_id=exclude_job_id,
            backup_target_only=True,
        )
        self._reject_if_model_busy(model_id, busy, "部署")
        job = self.ctx.jobs.submit(
            JobType.deploy, deploy_task(self.ctx, model_id), model_id=model_id
        )
        return {"job_id": job.job_id}

    # ---- 模型包：导出 / 导入（docs/03 §8.1）----
    def _bundle_camera(self) -> dict[str, Any] | None:
        """本机第一台相机当前保存的成像参数（写进模型包 / 导入时对比）。"""
        cams = self.cfg.cameras
        if not cams:
            return None
        doc = cams[0].model_dump(mode="json")
        return {k: doc.get(k) for k in BUNDLE_CAMERA_FIELDS}

    def export_model(self, model_id: int) -> tuple[Path, dict[str, Any]]:
        """``GET /models/{id}/export``：打包到 ``{data_dir}/exports``，返回 (zip 路径, manifest)。

        未训练 → CONFLICT；该模型正在训练 / 被备份或导入覆盖 → CONFLICT。
        """
        store = self.ctx.store
        store.meta(model_id)
        busy = self._job_touching_model(
            model_id, (JobType.train, JobType.backup), backup_target_only=True
        )
        self._reject_if_model_busy(model_id, busy, "导出")
        out_dir = ensure_dir(self.ctx.data_dir / EXPORT_DIR)
        path = out_dir / f"oresorter-model-{model_id}-{_now_stamp()}.zip"
        manifest = bundle.export_bundle(store, model_id, path, camera=self._bundle_camera())
        self._prune_dir(out_dir, EXPORTS_KEPT, protect=path.name, pattern="*.zip")
        return path, manifest

    def _bundle_camera_warnings(self, theirs: Any) -> list[str]:
        """模型包里的相机参数与本机差得多时给出提示（只提示，不拦）。"""
        mine = self._bundle_camera()
        if not isinstance(theirs, dict) or mine is None:
            return []
        out: list[str] = []

        def far(a: Any, b: Any, tol: float) -> bool:
            try:
                a, b = float(a), float(b)
            except (TypeError, ValueError):
                return False
            return abs(a - b) > tol * max(abs(a), abs(b), 1e-9)

        if far(theirs.get("exposure_us"), mine["exposure_us"], BUNDLE_EXPOSURE_TOL):
            out.append(
                f"曝光时间不一样：训练的盒子 {theirs.get('exposure_us')}，本机 {mine['exposure_us']}"
            )
        if far(theirs.get("line_rate_hz"), mine["line_rate_hz"], BUNDLE_LINE_RATE_TOL):
            out.append(
                f"行频不一样：训练的盒子 {theirs.get('line_rate_hz')}，本机 {mine['line_rate_hz']}"
            )
        if "preamp_gain" in theirs and theirs["preamp_gain"] != mine["preamp_gain"]:
            ga, gb = (
                "没设过" if g is None else f"{g} 倍"
                for g in (theirs["preamp_gain"], mine["preamp_gain"])
            )
            out.append(f"前置放大器增益不一样：训练的盒子 {ga}，本机 {gb}")
        wa, wb = theirs.get("wb_ratio"), mine["wb_ratio"]
        if isinstance(wa, list) and len(wa) == 3:
            if not (isinstance(wb, list) and len(wb) == 3):
                out.append("本机还没有保存白平衡，请对着白纸做一次白平衡")
            elif any(far(x, y, BUNDLE_WB_TOL) for x, y in zip(wa, wb, strict=True)):
                out.append(f"白平衡不一样：训练的盒子 红绿蓝 {wa}，本机 {wb}")
        if out:
            out.append("两台成像不一致时识别可能不准，请先把相机参数调成一样再用")
        return out

    def import_model(
        self,
        model_id: int,
        path: str | Path,
        *,
        overwrite: bool = False,
        deploy: bool = False,
        origin: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """``POST /models/{id}/import``：把模型包导入为模型 ``model_id``，可接着提交部署。

        - 目标已存在且 ``overwrite=False`` → CONFLICT；有任务在用目标模型 → CONFLICT；
        - 目标是当前部署的模型：只有 ``deploy=True``（导入后马上重新部署）才允许覆盖，否则 CONFLICT；
        - 目标已存在时保留它的样本，只换训练结果（见 :mod:`oresorter.data.bundle`）。

        返回 ``{"model", "source", "warnings", "deploy_job_id"}``。
        """
        store = self.ctx.store
        store.model_dir(model_id)  # 范围校验
        if store.exists(model_id) and not overwrite:
            raise StoreError(
                "CONFLICT", f"目标模型 {model_id} 已存在，需确认覆盖", {"id": model_id}
            )
        if model_id == self.ctx.deployed_model_id and not deploy:
            raise StoreError(
                "CONFLICT",
                f"模型 {model_id} 正在使用，只能在导入后立即部署时覆盖",
                {"id": model_id},
            )
        self._reject_if_model_busy(model_id, self._job_touching_model(model_id), "导入")
        _, manifest = bundle.import_bundle(
            store, path, model_id, overwrite=overwrite, origin=origin
        )
        warnings = self._bundle_camera_warnings(manifest.get("camera"))
        deploy_job_id: str | None = None
        if deploy:
            deploy_job_id = self.deploy_model(model_id)["job_id"]
        return {
            "model": store.describe(model_id, self.ctx.deployed_model_id),
            "source": manifest.get("source"),
            "warnings": warnings,
            "deploy_job_id": deploy_job_id,
        }

    def model_metrics(self, model_id: int) -> dict[str, Any]:
        """``GET /models/{id}/metrics``：``train/metrics.json`` 全文。"""
        store = self.ctx.store
        store.meta(model_id)
        path = store.train_dir(model_id) / "metrics.json"
        try:
            doc = read_json(path, default=None)
        except ValueError as exc:
            raise StoreError("INTERNAL", "metrics.json 损坏", {"path": str(path)}) from exc
        if not isinstance(doc, dict):
            raise StoreError("NOT_FOUND", f"模型 {model_id} 尚无训练指标", {"id": model_id})
        return doc

    def train_model(self, model_id: int, classes: Sequence[str] | None = None) -> dict[str, Any]:
        """``POST /models/{id}/train``：预检样本数（``detail.insufficient``）→ 提交训练任务。

        已有训练任务 → ``JobConflict``；该模型正在部署 / 被备份覆盖 → ``StoreError CONFLICT``
        （训练会重写 ``train/`` 产物，不能与读取它们的部署并行）。
        """
        store = self.ctx.store
        store.meta(model_id)
        # 训练和详细检查都要占满显卡，同一时间只跑一个（不论是不是同一个模型）
        for jt in (JobType.train, JobType.check):
            running = self.ctx.jobs.running(jt)
            if running is not None:
                raise JobConflict(jt, running.job_id)
        busy = self._job_touching_model(
            model_id, (JobType.deploy, JobType.backup), backup_target_only=True
        )
        self._reject_if_model_busy(model_id, busy, "训练")
        class_names = list(self.cfg.system.class_names)
        counts = store.samples(model_id).counts()
        if classes is None:
            chosen = [c for c in class_names if counts.get(c, 0) > 0]
        else:
            chosen = [str(c) for c in classes]
            if not chosen:
                raise TrainError("VALIDATION", "classes 不能为空", {"classes": []})
            if len(set(chosen)) != len(chosen):
                raise TrainError("VALIDATION", f"classes 含重复类别: {chosen}", {"classes": chosen})
            unknown = [c for c in chosen if c not in class_names]
            if unknown:
                raise TrainError(
                    "VALIDATION", f"未知类别: {unknown}", {"unknown": unknown, "classes": chosen}
                )
        need = int(self.cfg.ml.min_samples_per_class)
        insufficient = {c: counts.get(c, 0) for c in chosen if counts.get(c, 0) < need}
        if insufficient:
            raise TrainError(
                "VALIDATION",
                "样本不足: "
                + ", ".join(f"{c} 仅 {n} 张（需 ≥ {need}）" for c, n in insufficient.items()),
                {"insufficient": insufficient, "min_samples_per_class": need},
            )
        if len(chosen) < 2:
            raise TrainError(
                "VALIDATION",
                f"至少需要 2 个有样本的类别，当前 {len(chosen)} 个",
                {"classes": chosen, "insufficient": {}},
            )
        job = self.ctx.jobs.submit(
            JobType.train,
            train_task(self.ctx, model_id, chosen if classes is not None else None),
            model_id=model_id,
            meta={"classes": chosen},
        )
        return {"job_id": job.job_id}

    # ---- 样本详细检查 ----
    def _check_classes(self, model_id: int) -> list[str] | None:
        """详细检查用哪些类别：训练过的模型用它训练时的类别（顺序按系统配置），否则交给检查程序自己定。"""
        trained = [str(c) for c in self.ctx.store.meta(model_id).classes]
        if not trained:
            return None
        return [c for c in self.cfg.system.class_names if c in trained]

    def check_model(self, model_id: int) -> dict[str, Any]:
        """``POST /models/{id}/check``：预检样本数 → 提交详细检查任务。

        已有训练或检查任务 → ``JobConflict``；该模型正被备份覆盖 → ``StoreError CONFLICT``。检查只读样本、
        结果写 ``check/``，不影响 ``train/`` 的产物和已部署的模型。
        """
        store = self.ctx.store
        store.meta(model_id)
        for jt in (JobType.check, JobType.train):
            running = self.ctx.jobs.running(jt)
            if running is not None:
                raise JobConflict(jt, running.job_id)
        busy = self._job_touching_model(model_id, (JobType.backup,), backup_target_only=True)
        self._reject_if_model_busy(model_id, busy, "检查")
        counts = store.samples(model_id).counts()
        classes = self._check_classes(model_id)
        chosen = (
            classes
            if classes is not None
            else [c for c in self.cfg.system.class_names if counts.get(c, 0) > 0]
        )
        need = int(self.cfg.ml.min_samples_per_class)
        insufficient = {c: counts.get(c, 0) for c in chosen if counts.get(c, 0) < need}
        if insufficient:
            raise TrainError(
                "VALIDATION",
                "样本不足: "
                + ", ".join(f"{c} 仅 {n} 张（需 ≥ {need}）" for c, n in insufficient.items()),
                {"insufficient": insufficient, "min_samples_per_class": need},
            )
        if len(chosen) < 2:
            raise TrainError(
                "VALIDATION",
                f"至少需要 2 个有样本的类别，当前 {len(chosen)} 个",
                {"classes": chosen, "insufficient": {}},
            )
        job = self.ctx.jobs.submit(
            JobType.check,
            check_task(self.ctx, model_id, classes),
            model_id=model_id,
            meta={"classes": chosen},
        )
        return {"job_id": job.job_id}

    def _check_estimate_s(self, model_id: int, total: int) -> float | None:
        """按上一次训练每轮的用时估一次详细检查要多久；没有训练记录 → None。"""
        doc = read_json(self.ctx.store.train_dir(model_id) / "metrics.json", default=None)
        if not isinstance(doc, dict):
            return None
        secs = [float(h.get("seconds", 0) or 0) for h in doc.get("history") or []]
        trained_on = int(doc.get("train_size", 0) or 0)
        if not secs or trained_on <= 0 or total <= 0:
            return None
        folds = ml_check.CHECK_FOLDS
        epochs = min(int(self.cfg.ml.max_epochs), ml_check.CHECK_MAX_EPOCHS)
        per_epoch = sum(secs) / len(secs) * (total * (folds - 1) / folds) / trained_on
        return round(per_epoch * epochs * folds, 1)

    def model_check(self, model_id: int) -> dict[str, Any]:
        """``GET /models/{id}/check``：上一次详细检查的结果（没有 → ``available=False``）+ 预计用时。

        判错的每一项补上样本 id 和图片地址；检查之后被删掉的样本 ``exists=False``（还在回收站里的仍带图）。
        ``stale``：检查之后参与检查的类别样本有增删。
        """
        store = self.ctx.store
        store.meta(model_id)
        repo = store.samples(model_id)
        counts = repo.counts()
        classes = self._check_classes(model_id)
        total_now = sum(
            n
            for c, n in counts.items()
            if (classes is None and n > 0) or (classes and c in classes)
        )
        out: dict[str, Any] = {
            "available": False,
            "stale": False,
            "estimate_s": self._check_estimate_s(model_id, total_now),
            "misjudged": [],
        }
        path = ml_check.check_dir(store.model_dir(model_id)) / ml_check.RESULT_FILE
        try:
            doc = read_json(path, default=None)
        except ValueError as exc:
            raise StoreError("INTERNAL", "check.json 损坏", {"path": str(path)}) from exc
        if not isinstance(doc, dict):
            return out
        checked = [str(c) for c in doc.get("classes") or []]
        now = repo.fingerprints()
        before = doc.get("fingerprints") or {}
        items: list[dict[str, Any]] = []
        for m in doc.get("misjudged") or []:
            item = {
                "n": int(m["n"]),
                "cls": str(m["cls"]),
                "pred": str(m["pred"]),
                "conf": float(m["conf"]),
                "sample_id": f"{model_id}/{m['cls']}/{m['stem']}",
                "thumb_url": None,
                "image_url": None,
                "exists": False,
            }
            try:
                sample = repo.get(item["sample_id"])
            except StoreError:
                sample = None
            if sample is not None:
                d = sample.to_dict()
                item.update(
                    thumb_url=d["thumb_url"], image_url=d["image_url"], exists=not sample.deleted
                )
            items.append(item)
        out.update(
            {
                "available": True,
                "stale": any(now.get(c) != before.get(c) for c in checked),
                "checked_at": doc.get("checked_at"),
                "classes": checked,
                "folds": doc.get("folds"),
                "epochs": doc.get("epochs"),
                "duration_s": doc.get("duration_s"),
                "total": int(doc.get("total", 0) or 0),
                "accuracy": doc.get("accuracy"),
                "labels": doc.get("labels") or checked,
                "matrix": doc.get("matrix") or [],
                "stop_reason": doc.get("stop_reason"),
                "misjudged": items,
            }
        )
        return out

    # ==================================================================================
    # 类别配置
    # ==================================================================================

    def get_classes(self) -> dict[str, Any]:
        """``GET /config/classes``。"""
        return {
            "class_names": list(self.cfg.system.class_names),
            "max_models": int(self.cfg.system.max_models),
        }

    def set_classes(self, class_names: Sequence[str]) -> dict[str, Any]:
        """``PUT /config/classes``：需停止状态且所有模型未训练；整体替换配置并同步样本库与统计。"""
        if not isinstance(class_names, (list, tuple)) or not class_names:
            raise ConfigError("VALIDATION", "class_names 不能为空", {})
        names = [str(c) for c in class_names]
        if len(set(names)) != len(names):
            raise ConfigError("VALIDATION", "class_names 不能重复", {"class_names": names})
        with self._lock:
            if names == list(self.cfg.system.class_names):
                return self.get_classes()
            if self._sm.state is not RunState.stopped:
                raise ApiError(
                    "CONFLICT",
                    "只能在停止状态修改类别",
                    {
                        "state": self._sm.state.value,
                        "reasons": [self._busy_reason(self._sm.state)],
                    },
                )
            trained = [i for i in self.ctx.store.created_ids() if self.ctx.store.trained(i)]
            if trained:
                raise StoreError(
                    "CONFLICT", "需所有模型未训练才能修改类别", {"trained_models": trained}
                )
            data = self.cfg.model_dump(mode="json")
            data["system"]["class_names"] = names
            data["blow"]["classes"] = [c for c in data["blow"]["classes"] if c in names]
            new_cfg = parse_config(data)
            new_cfg.system.data_dir = self.cfg.system.data_dir
            self.ctx.store.set_class_names(names)
            self.ctx.config.replace(new_cfg)
            self.ctx.replace_stats(names)
        self.ctx.events.publish("state", self.ctx.snapshot())
        return self.get_classes()

    # ==================================================================================
    # 样本
    # ==================================================================================

    def start_capture(
        self,
        model_id: int,
        cls: str,
        camera_id: int,
        max_samples: int = 200,
        max_frames: int | None = 50,
        timeout_s: float = 120.0,
    ) -> dict[str, Any]:
        """``POST /models/{id}/classes/{cls}/capture``。"""
        sm = self._sm
        if not sm.can(Event.capture_begin):
            sm.transition(Event.capture_begin)  # 抛出带原因的 IllegalTransition
        self.ctx.store.meta(model_id)
        if cls not in self.cfg.system.class_names:
            raise StoreError(
                "VALIDATION",
                f"未知类别: {cls!r}",
                {"cls": cls, "class_names": list(self.cfg.system.class_names)},
            )
        self._require_online(camera_id)
        for name, value, lo, hi in (
            ("max_samples", max_samples, 1, 100_000),
            ("timeout_s", timeout_s, 1, 86_400),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not (lo <= value <= hi)
            ):
                raise ConfigError(
                    "PARAM_OUT_OF_RANGE",
                    f"{name} = {value} 超出范围 {lo}~{hi}",
                    {"field": name, "input": value, "range": [lo, hi]},
                )
        if max_frames is not None and (
            isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1
        ):
            raise ConfigError(
                "PARAM_OUT_OF_RANGE",
                f"max_frames = {max_frames} 必须 ≥ 1",
                {"field": "max_frames", "input": max_frames},
            )
        free = disk_free_mb(self.ctx.data_dir)
        if free < self.cfg.system.min_free_disk_mb:
            raise StoreError(
                "CONFLICT",
                f"磁盘空间不足：剩余 {free:.0f} MB，低于阈值 {self.cfg.system.min_free_disk_mb} MB",
                {"free_mb": round(free, 1), "min_free_mb": self.cfg.system.min_free_disk_mb},
            )
        job = self.ctx.jobs.submit(
            JobType.capture,
            capture_task(
                self.ctx,
                model_id,
                cls,
                camera_id,
                int(max_samples),
                int(max_frames) if max_frames is not None else None,
                float(timeout_s),
            ),
            model_id=model_id,
            meta={"class": cls, "camera_id": camera_id, "max_samples": int(max_samples)},
        )
        return {"job_id": job.job_id}

    def list_samples(
        self,
        model_id: int,
        cls: str,
        offset: int = 0,
        limit: int = 100,
        include_deleted: bool = False,
    ) -> dict[str, Any]:
        """``GET /models/{id}/classes/{cls}/samples``。"""
        total, items = self.ctx.store.samples(model_id).list(cls, include_deleted, offset, limit)
        return {"total": total, "items": [s.to_dict() for s in items]}

    def delete_sample(self, sample_id: str) -> dict[str, Any]:
        """``DELETE /samples/{sample_id}``：已删除 / 不存在的样本 → ``deleted=False``（``undo_batch`` 为 None）。"""
        mid, _, _ = parse_sample_id(sample_id)
        batch = self.ctx.store.samples(mid).soft_delete([sample_id])
        return {"deleted": batch is not None, "undo_batch": batch}

    def delete_samples(self, ids: Sequence[str]) -> dict[str, Any]:
        """``POST /samples/delete``：按（模型, 类别）分组，各成一个可撤销批次。"""
        if not ids:
            raise StoreError("VALIDATION", "ids 不能为空", {})
        groups: dict[tuple[int, str], list[str]] = {}
        for sid in dict.fromkeys(ids):
            mid, cls, _ = parse_sample_id(sid)
            groups.setdefault((mid, cls), []).append(sid)
        deleted = 0
        batches: list[str] = []
        for (mid, _cls), group in groups.items():
            batch = self.ctx.store.samples(mid).soft_delete(group)
            if batch is not None:
                batches.append(batch)
                deleted += len(group)
        return {"deleted": deleted, "undo_batches": batches}

    def restore_sample(self, sample_id: str) -> dict[str, Any]:
        """``POST /samples/{sample_id}/restore``。"""
        mid, _, _ = parse_sample_id(sample_id)
        return {"restored": self.ctx.store.samples(mid).restore(sample_id)}

    def undo_delete(self, model_id: int, cls: str) -> dict[str, Any]:
        """``POST /models/{id}/classes/{cls}/undo-delete``（无可撤销 → StoreError NOT_FOUND）。"""
        return {"restored": self.ctx.store.samples(model_id).undo_last(cls)}

    def clear_samples(self, model_id: int, cls: str) -> dict[str, Any]:
        """``DELETE /models/{id}/classes/{cls}/samples``。"""
        n, batch = self.ctx.store.samples(model_id).clear(cls)
        return {"deleted": n, "undo_batch": batch}

    # ==================================================================================
    # 任务
    # ==================================================================================

    def get_job(self, job_id: str) -> dict[str, Any]:
        """``GET /jobs/{job_id}``。"""
        job = self.ctx.jobs.get(job_id)
        if job is None:
            raise ApiError("NOT_FOUND", f"任务不存在: {job_id}", {"job_id": job_id})
        return job.to_dict()

    def list_jobs(self, active: bool = False) -> list[dict[str, Any]]:
        """``GET /jobs?active=``。"""
        return [j.to_dict() for j in self.ctx.jobs.list(active_only=active)]

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """``POST /jobs/{job_id}/cancel``：不存在/已结束返回 ``cancelled=False``。"""
        return {"cancelled": bool(self.ctx.jobs.cancel(job_id))}

    # ==================================================================================
    # 系统
    # ==================================================================================

    def save(self) -> dict[str, Any]:
        """``POST /system/save``：刷运行时长、显式落盘并导出备份。"""
        self.ctx.flush_uptime()
        path = self.ctx.config.export_backup()
        return {"saved": True, "backup_path": str(path)}

    def shutdown(self, reboot: bool = False) -> dict[str, Any]:
        """``POST /system/shutdown`` / ``/reboot``：先停机，2 s 后在后台执行 ``systemctl poweroff|reboot``。

        只有配置 ``system.allow_power_actions=true``（或环境变量 ``ORESORTER_ALLOW_POWER=1``）时才真正执行，
        否则只记日志（开发机 / 测试安全）。
        """
        try:
            self.stop()
        except Exception as exc:
            log.warning("关机前停止失败，继续", extra={"err": str(exc)})
        action = "reboot" if reboot else "poweroff"
        self.ctx.spawn(f"power-{action}", self._power_action, action)
        return {"accepted": True, "action": action}

    def _power_action(self, action: str) -> None:
        self.ctx.stop_event.wait(POWER_ACTION_DELAY_S)
        cmd = ["systemctl", action]
        # 服务以普通用户在后台运行，直接 systemctl 通常会被系统拒绝（没有登录会话）；
        # 安装脚本给这个用户开了只能关机 / 重启的 sudo 权限（deploy/power_sudoers.sh）
        cmds = [cmd, ["sudo", "-n", "/usr/bin/systemctl", action]]
        allowed = bool(self.ctx.cfg.system.allow_power_actions) or os.environ.get(POWER_ENV) == "1"
        if not allowed:
            log.warning(
                "电源操作未执行（system.allow_power_actions=false；真机请在 jetson.yaml 置 true）",
                extra={"cmd": cmd},
            )
            return
        self.ctx.flush_uptime()
        errors: list[str] = []
        for c in cmds:
            try:
                r = subprocess.run(
                    c, check=False, timeout=POWER_CMD_TIMEOUT_S, capture_output=True, text=True
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                errors.append(f"{c[0]}: {exc}")
                continue
            if r.returncode == 0:
                log.info("已交给系统关机 / 重启", extra={"cmd": c})
                return
            errors.append(f"{c[0]}: {(r.stderr or '').strip() or r.returncode}")
        log.error("电源操作失败，机器没有关", extra={"cmd": cmd, "err": "；".join(errors)})
