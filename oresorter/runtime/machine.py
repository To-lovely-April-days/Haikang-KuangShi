"""整机流程（只在总控上起作用，docs/01 §3.1.1、docs/03 §15、docs/07）。

总控一头管着各分选盒子（走它们的 HTTP 接口，见 ``runtime.fleet``），一头连着整机主控板
（供料、清灰、喷阀气源、灯光、气压、电源，走 ``ctx.mcu``，``mcu_profile = "mainboard"``）。
本模块把两头按顺序串起来：

- 运行：各盒子开始分选 → 等"开料前等待" → 开供料；
- 停止：关供料 → 等"停料后等待" → 各盒子停止；
- 清灰：（运行中先按停止的顺序停下）→ 清灰开、关 →（按运行的顺序恢复）；
- 开机自检：各盒子的喷孔依次各吹一次 → 清灰一次；
- 关机：停下 → 各盒子软关机 → 都掉线后再等一会儿 → 通知主控板断电 → 总控自己关机；
- 气压不足 / 主控板断线 / 急停：运行中自动按停止的顺序停下；
- 故障表：盒子掉线、盒子自己的故障、主控板的故障汇总成一张表，带历史记录。

线程：一个流程线程（所有流程在它里面一个接一个地跑，不会交叉），一个查盒子状态的线程
（盒子掉线时查询要等超时，放在流程线程里会让等待时间不准）。HTTP 线程只做检查和排队。
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING, Any

from oresorter.api.errors import ApiError
from oresorter.config import BoxConfig
from oresorter.fsutil import atomic_write_json
from oresorter.log import get_logger
from oresorter.mcu import protocol as P
from oresorter.mcu.link import LinkEvent, McuError
from oresorter.runtime.fleet import RUN_TIMEOUT_S

if TYPE_CHECKING:
    from oresorter.runtime.context import AppContext

log = get_logger(__name__)

TICK_S = 0.2
BOX_POLL_S = 2.0
WAIT_SLICE_S = 0.1
FAULT_FILE = "faults.json"
FAULT_HISTORY_MAX = 200
JOB_POLL_S = 0.3
SELFTEST_EXTRA_S = 15.0
"""等一个盒子自检完的上限 = 孔数 × 间隔 + 这么多秒。"""

IDLE, STARTING, RUNNING, STOPPING, CLEANING, SELFTEST, SHUTDOWN = (
    "idle",
    "starting",
    "running",
    "stopping",
    "cleaning",
    "selftest",
    "shutdown",
)
STATE_TEXT = {
    IDLE: "已停止",
    STARTING: "正在启动",
    RUNNING: "运行中",
    STOPPING: "正在停止",
    CLEANING: "清灰中",
    SELFTEST: "开机自检",
    SHUTDOWN: "正在关机",
}
OUTPUT_PARAMS: dict[str, int] = {
    "valve": P.ParamId.VALVE_SUPPLY_ON,
    "feeder": P.ParamId.FEEDER_ON,
    "clean": P.ParamId.CLEAN_ON,
    "light": P.ParamId.LIGHT_ON,
}
OUTPUT_TEXT = {"valve": "喷阀", "feeder": "给料", "clean": "清灰", "light": "灯光"}
LAYER_TEXT = {"upper": "上层", "lower": "下层", "none": "未用"}

MAINBOARD_FAULTS: dict[int, tuple[str, str, str]] = {
    P.EventCode.LOW_PRESSURE: ("气压不足", "检查气源和空压机。气压恢复后自动消除", "pressure"),
    P.EventCode.FEEDER_FAULT: ("给料机故障", "检查给料机", "device"),
    P.EventCode.EMERGENCY_STOP: ("急停触发", "确认安全后松开急停按钮", "device"),
}
"""主控板故障位 → (文字, 怎么处理, 类别)。类别 pressure / device 会让设备停下且不能运行。"""
STOP_CATEGORIES = ("pressure", "device")


def _iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def box_fault_text(code: str) -> tuple[str, str]:
    """盒子自己报的故障码 → (文字, 怎么处理)。"""
    parts = code.split("_")
    if code.startswith("CAMERA_") and code.endswith("_DISCONNECTED"):
        return "相机掉线", "检查相机的电源和网线"
    if code.startswith("CAMERA_") and code.endswith("_TIMEOUT"):
        return "相机没有图像", "检查相机和触发信号"
    if code == "MCU_DISCONNECTED":
        return "阀板断线", "检查盒子到阀板的线"
    if code == "MODEL_LOAD_FAILED":
        return "方案加载失败", "到这个盒子里重新调用方案"
    if code.startswith(("MCU_FAULT_", "MCU_EVENT_")):
        try:
            ev = P.EventCode(int(parts[-1], 16))
            return "阀板：" + P.EVENT_TEXT[ev], "到这个盒子的界面里查看"
        except (ValueError, KeyError):
            return f"阀板故障 {parts[-1]}", "到这个盒子的界面里查看"
    return code, "到这个盒子的界面里查看"


class Machine:
    """整机流程。非总控的盒子上只有 ``snapshot`` 可用（``enabled = false``），其余方法返回 409。"""

    def __init__(self, ctx: AppContext, *, clock: Callable[[], float] = time.monotonic):
        self.ctx = ctx
        self._clock = clock
        self._lock = threading.RLock()
        self._cmds: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.state = IDLE
        self._phase: dict[str, Any] | None = None
        self.outputs: dict[str, bool] = {
            "valve": True,
            "feeder": False,
            "clean": False,
            "light": True,
        }
        """运行中的输出状态，不存盘：每次开机喷阀开、给料关、灯亮（docs/07 §5）。"""
        self._need_push = True
        self._run_started: float | None = None
        self._next_clean: float | None = None
        self._boxes: list[dict[str, Any]] = []
        self._boxes_known = False
        self._quiet_boxes = False
        """开机等盒子上线、关机等盒子掉线的时候为真：这时盒子不在线不算故障。"""
        self._active: dict[str, dict[str, Any]] = {}
        self._history: list[dict[str, Any]] = []
        self._last: dict[str, Any] | None = None
        self._shutdown_seen = False
        self._no_board = False
        """这一次是操作工确认后在主控板不在线时运行的：只让各盒子分选，供料不归总控管，也不因为主控板
        不在线而停下。主控板一连上就取消，之后再断线照常停。"""
        self._fault_path = ctx.data_dir / FAULT_FILE
        self._load_history()
        ctx.mcu.on_event(self._on_mcu_event)

    # ------------------------------------------------------------------ 基础
    @property
    def enabled(self) -> bool:
        return self.ctx.cfg.fleet.role == "master"

    @property
    def _mp(self) -> Any:
        return self.ctx.cfg.machine

    def _require(self) -> None:
        if not self.enabled:
            raise ApiError("CONFLICT", "本机不是总控，没有整机流程", {"role": "sorter"})

    def start(self) -> None:
        """起线程（``AppContext.start`` 调）。非总控什么都不做。"""
        if not self.enabled or self._threads:
            return
        self._stop.clear()
        if self._mp.selftest_on_boot and self._targets():
            self._cmds.put(("selftest", {}))
        for name, fn in (("machine", self._loop), ("machine-boxes", self._box_loop)):
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5.0)
        self._threads.clear()

    def _on_mcu_event(self, ev: LinkEvent) -> None:
        if ev.kind == "connected":
            self._need_push = True

    def _targets(self) -> list[BoxConfig]:
        """名单里填了地址、分了层的盒子，按编号排。"""
        boxes = [b for b in self.ctx.cfg.fleet.boxes if b.host and b.layer != "none"]
        return sorted(boxes, key=lambda b: b.id)

    # ------------------------------------------------------------------ 线程
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                name, args = self._cmds.get(timeout=TICK_S)
            except queue.Empty:
                name, args = "", {}
            try:
                self.ctx.license.tick()
                self._poll()
                if name:
                    self._exec(name, args)
                else:
                    self._react()
            except Exception:
                log.exception("整机流程异常", extra={"cmd": name, "state": self.state})
                with self._lock:
                    self._phase = None
                    if self.state not in (RUNNING, SHUTDOWN):
                        self.state = IDLE

    def _box_loop(self) -> None:
        while True:
            docs = self._refresh_boxes()
            try:
                self._sync_box_locks(docs)
            except Exception:
                log.exception("同步锁机状态异常")
            if self._stop.wait(BOX_POLL_S):
                return

    def _sync_box_locks(self, docs: list[dict[str, Any]]) -> None:
        """总控锁没锁，各盒子就跟着锁没锁（盒子自己不验授权码）。正在分选的那一轮不打断。"""
        want = self.ctx.license.locked
        fleet = self.ctx.fleet
        targets = {b.id: b for b in self._targets()}
        todo = [
            targets[int(d["id"])]
            for d in docs
            # locked 为空 = 这个盒子的程序还是没有锁机功能的旧版本，发了也没用，不去打扰它
            if d.get("online")
            and int(d["id"]) in targets
            and d.get("locked") is not None
            and bool(d["locked"]) != want
        ]
        if not todo:
            return
        timeout = fleet.cfg.request_timeout_s
        fleet._each(
            todo, lambda c, _b: c.post_json("/system/lock", {"locked": want}, timeout=timeout) or {}
        )
        log.info("已通知盒子锁机状态", extra={"locked": want, "boxes": [b.id for b in todo]})

    def _refresh_boxes(self) -> list[dict[str, Any]]:
        try:
            docs = self.ctx.fleet.status(force=True)
        except Exception as e:
            log.warning("查询盒子状态失败", extra={"err": str(e)})
            return self._boxes
        with self._lock:
            self._boxes = docs
            self._boxes_known = True
        return docs

    def _exec(self, name: str, args: dict[str, Any]) -> None:
        log.info("整机流程开始", extra={"cmd": name, "state": self.state})
        fn = {
            "start": self._do_start,
            "stop": self._do_stop,
            "clean": self._do_clean,
            "selftest": self._do_selftest,
            "shutdown": self._do_shutdown,
        }[name]
        try:
            fn(**args)
        finally:
            with self._lock:
                self._phase = None
        log.info("整机流程结束", extra={"cmd": name, "state": self.state})

    def _react(self) -> None:
        """没有流程在跑时，对主控板的状态作出反应。"""
        if self._shutdown_requested() and self.state != SHUTDOWN and not self._shutdown_seen:
            self._shutdown_seen = True
            self._exec("shutdown", {"reason": "设备上的关机键"})
            return
        if self.state != RUNNING:
            return
        block = self._stop_reason()
        if block:
            self._exec("stop", {"reason": block})
            return
        with self._lock:
            due = self._next_clean is not None and self._clock() >= self._next_clean
        if due and self._no_board:
            self._schedule_clean()  # 主控板不在线清不了灰，不要为它停一次分选
        elif due:
            self._exec("clean", {"auto": True})

    # ------------------------------------------------------------------ 主控板
    def _mb_codes(self) -> list[int]:
        st = self.ctx.mcu.status
        return list(st.fault_codes) if st.connected else []

    def _pressure_low(self) -> bool:
        return int(P.EventCode.LOW_PRESSURE) in self._mb_codes()

    def _shutdown_requested(self) -> bool:
        return int(P.EventCode.SHUTDOWN_REQUEST) in self._mb_codes()

    def _stop_reason(self) -> str | None:
        """运行中必须停下来的原因；没有则 None。"""
        if not self.ctx.mcu.connected:
            return None if self._no_board else "和主控板的通讯中断"
        for code in self._mb_codes():
            item = MAINBOARD_FAULTS.get(code)
            if item and item[2] in STOP_CATEGORIES:
                return item[0]
        return None

    def _send(self, params: dict[int, int]) -> bool:
        try:
            self.ctx.mcu.set_params(params)
            return True
        except McuError as e:
            log.warning("主控板没有执行", extra={"params": params, "err": str(e)})
            return False

    def _set_out(self, **kw: bool) -> bool:
        """改输出状态并发给主控板；主控板没应答返回 False（状态照记，重连后补发）。"""
        with self._lock:
            self.outputs.update({k: bool(v) for k, v in kw.items()})
        return self._send({OUTPUT_PARAMS[k]: int(bool(v)) for k, v in kw.items()})

    def _push_all(self) -> None:
        """主控板（重）连上或它自己进过安全态：流量、气压门槛和当前输出状态全部重发。"""
        with self._lock:
            # 断过线之后主控板已经把供料和清灰关了，这边也按关算；要不要再开由流程决定
            self.outputs["feeder"] = False
            self.outputs["clean"] = False
            outs = dict(self.outputs)
        params = dict(P.params_from_config(self.ctx.cfg))
        params.update({OUTPUT_PARAMS[k]: int(v) for k, v in outs.items()})
        if self._send(params):
            self._need_push = False

    def _poll(self) -> None:
        mcu = self.ctx.mcu
        if mcu.connected:
            self._no_board = False
            lost = int(P.EventCode.HEARTBEAT_LOST_STOPPED) in self._mb_codes()
            if self._need_push or lost:
                was_feeding = self.outputs["feeder"]
                self._push_all()
                if was_feeding and self.state == RUNNING:
                    # 供料被主控板关过：当作通讯中断处理，按停止的顺序停下，由操作工重新点运行
                    self._cmds.put(("stop", {"reason": "和主控板的通讯中断过，供料已被关闭"}))
        self._refresh_faults()

    # ------------------------------------------------------------------ 进度
    def _begin(self, key: str, title: str, steps: list[str]) -> None:
        with self._lock:
            self._phase = {
                "key": key,
                "title": title,
                "steps": [{"text": t, "status": "pending", "note": ""} for t in steps],
                "index": -1,
                "remaining_s": None,
                "detail": "",
            }

    def _step(self, i: int, note: str = "") -> None:
        with self._lock:
            ph = self._phase
            if ph is None:
                return
            for j, s in enumerate(ph["steps"]):
                s["status"] = "done" if j < i else "now" if j == i else "pending"
            if 0 <= i < len(ph["steps"]):
                ph["steps"][i]["note"] = note
            ph["index"] = i
            ph["remaining_s"] = None

    def _note(self, note: str, detail: str | None = None) -> None:
        with self._lock:
            ph = self._phase
            if ph is None:
                return
            if 0 <= ph["index"] < len(ph["steps"]):
                ph["steps"][ph["index"]]["note"] = note
            if detail is not None:
                ph["detail"] = detail

    def _set_state(self, state: str) -> None:
        with self._lock:
            self.state = state

    def _wait(self, seconds: float, *, abort: Callable[[], bool] | None = None) -> bool:
        """等 ``seconds`` 秒，期间照常巡检；返回 False = 程序要退出了，或 ``abort()`` 为真。"""
        end = self._clock() + max(0.0, float(seconds))
        while True:
            remain = end - self._clock()
            with self._lock:
                if self._phase is not None:
                    self._phase["remaining_s"] = round(max(0.0, remain), 1)
            if remain <= 0:
                return True
            if self._stop.wait(min(WAIT_SLICE_S, remain)):
                return False
            self._poll()
            if abort is not None and abort():
                return False

    # ------------------------------------------------------------------ 流程
    def _boxes_run(self, action: str) -> dict[str, Any]:
        try:
            return self.ctx.fleet.run(action, layer="all")
        except ApiError as e:
            return {"action": action, "ok": 0, "failed": 0, "boxes": [], "error": e.message}

    def _result(self, action: str, **kw: Any) -> None:
        with self._lock:
            self._last = {"action": action, "time": _iso(), **kw}

    @staticmethod
    def _failed(res: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {"id": b["id"], "message": b.get("message", "")}
            for b in res.get("boxes", [])
            if not b.get("ok")
        ]

    def _schedule_clean(self) -> None:
        c = self.ctx.cfg.clean
        with self._lock:
            ok = c.enabled and c.period > 0
            self._next_clean = self._clock() + c.period * 60.0 if ok else None

    def _do_start(self, no_board: bool = False) -> bool:
        w = self._mp.feed_on_wait_s
        self._no_board = no_board
        self._set_state(STARTING)
        self._begin("start", "正在启动", ["各盒子开始分选", f"等 {w:g} 秒", "打开供料"])
        self._step(0)
        res = self._boxes_run("start")
        failed = self._failed(res)
        if not res.get("ok"):
            self._set_state(IDLE)
            self._result(
                "start",
                ok=False,
                message=res.get("error") or "没有一个盒子能运行",
                failed_boxes=failed,
            )
            return False
        self._step(1)
        if not self._wait(w, abort=lambda: self._stop_reason() is not None):
            reason = self._stop_reason() or "程序退出"
            self._boxes_run("stop")
            self._set_state(IDLE)
            self._result("start", ok=False, message=f"{reason}，没有运行", failed_boxes=failed)
            return False
        self._step(2)
        if self._no_board:
            message = "主控板不在线，总控没有打开供料"
        else:
            message = "" if self._set_out(feeder=True) else "主控板没有应答，供料没有打开"
        with self._lock:
            self.state = RUNNING
            self._run_started = self._clock()
        self._schedule_clean()
        self._result(
            "start",
            ok=True,
            message=message,
            failed_boxes=failed,
        )
        return True

    def _do_stop(self, reason: str = "") -> None:
        w = self._mp.feed_off_wait_s
        self._set_state(STOPPING)
        self._begin("stop", "正在停止", ["关闭供料", f"等 {w:g} 秒", "各盒子停止分选"])
        self._step(0)
        self._set_out(feeder=False, clean=False)
        self._step(1)
        self._wait(w)
        self._step(2)
        res = self._boxes_run("stop")
        with self._lock:
            self.state = IDLE
            self._run_started = None
            self._next_clean = None
        self._result(
            "stop", ok=True, message=reason, failed_boxes=self._failed(res), auto=bool(reason)
        )

    def _clean_cycles(self, count: int) -> None:
        c = self.ctx.cfg.clean
        n = max(1, int(count))
        try:
            for i in range(n):
                self._note(f"第 {i + 1} / {n} 次" if n > 1 else "")
                self._set_out(clean=True)
                self._wait(c.time)
                self._set_out(clean=False)
                if i < n - 1:
                    self._wait(self._mp.clean_gap_s)
        finally:
            if self.outputs["clean"]:
                self._set_out(clean=False)

    def _do_clean(self, auto: bool = False) -> None:
        was_running = self.state == RUNNING
        on_w, off_w = self._mp.feed_on_wait_s, self._mp.feed_off_wait_s
        title = "自动清灰中" if auto else "清灰中"
        self._set_state(CLEANING)
        if not was_running:
            self._begin("clean", title, ["清灰"])
            self._step(0)
            self._clean_cycles(self.ctx.cfg.clean.count)
            self._set_state(IDLE)
            self._result("clean", ok=True, message="")
            return
        self._begin(
            "clean",
            title,
            ["停止供料", "等皮带上的料走完", "清灰", "恢复分选", f"等 {on_w:g} 秒后开始供料"],
        )
        self._step(0)
        self._set_out(feeder=False)
        self._step(1)
        self._wait(off_w)
        self._boxes_run("stop")
        self._step(2)
        self._clean_cycles(self.ctx.cfg.clean.count)
        reason = self._stop_reason()
        if reason or self._stop.is_set():
            with self._lock:
                self.state = IDLE
                self._run_started = None
                self._next_clean = None
            self._result("clean", ok=False, message=f"{reason or '程序退出'}，清灰后没有恢复分选")
            return
        self._step(3)
        res = self._boxes_run("start")
        self._step(4)
        ok = self._wait(on_w, abort=lambda: self._stop_reason() is not None)
        if not res.get("ok") or not ok:
            self._boxes_run("stop")
            with self._lock:
                self.state = IDLE
                self._run_started = None
                self._next_clean = None
            self._result(
                "clean", ok=False, message="清灰后没能恢复分选", failed_boxes=self._failed(res)
            )
            return
        self._set_out(feeder=True)
        self._set_state(RUNNING)
        self._schedule_clean()
        self._result("clean", ok=True, message="", failed_boxes=self._failed(res))

    def _online_ids(self) -> set[int]:
        with self._lock:
            return {int(d["id"]) for d in self._boxes if d.get("online")}

    def _do_selftest(self) -> None:
        targets = self._targets()
        if not targets:
            return
        self._set_state(SELFTEST)
        self._begin("selftest", "开机自检", ["喷孔依次吹气", "清灰一次", "完成，可以分选"])
        self._step(0, "等各盒子开机")
        self._quiet_boxes = True
        try:
            deadline = self._clock() + self._mp.selftest_wait_boxes_s
            want = {b.id for b in targets}
            while not self._stop.is_set():
                self._refresh_boxes()
                if want <= self._online_ids() or self._clock() >= deadline:
                    break
                self._wait(1.0)
        finally:
            self._quiet_boxes = False
        skipped: list[dict[str, Any]] = []
        online = self._online_ids()
        for n, box in enumerate(targets, 1):
            if self._stop.is_set():
                return
            head = f"正在检查 {len(targets)} 个盒子里的第 {n} 个"
            self._note(f"{box.id} 号盒子", head)
            if box.id not in online:
                skipped.append({"id": box.id, "message": "不在线"})
                continue
            try:
                self._selftest_box(box, head)
            except Exception as e:  # 一个盒子自检失败不耽误其它盒子
                msg = getattr(e, "message", None) or str(e)
                skipped.append({"id": box.id, "message": msg})
                log.warning("盒子自检失败", extra={"box": box.id, "err": msg})
        self._step(1)
        self._note("", "")
        if self.ctx.mcu.connected:
            self._clean_cycles(1)
        self._step(2)
        self._set_state(IDLE)
        for s in skipped:
            self._log_event(
                f"box{s['id']}:SELFTEST",
                self._box_source(s["id"]),
                "开机自检跳过了这个盒子",
                s["message"],
            )
        self._result("selftest", ok=not skipped, message="", failed_boxes=skipped)

    def _selftest_box(self, box: BoxConfig, head: str) -> None:
        fleet = self.ctx.fleet
        client = fleet._client(box)
        timeout = fleet.cfg.request_timeout_s
        # 盒子开机后会自己开始分选（auto_run_on_boot），分选中不许测阀：先停下，测完停着等操作工点"运行"
        client.post_json("/run/stop", timeout=RUN_TIMEOUT_S)
        holes = int(client.get_json("/params", timeout=timeout)["limits"]["valve_test"]["hole"][1])
        iv = int(self._mp.selftest_interval_ms)
        body = {"from": 1, "to": holes, "interval_ms": iv, "once": True}
        job_id = client.post_json("/valve/test/cycle", body, timeout=timeout)["job_id"]
        deadline = self._clock() + holes * iv / 1000.0 + SELFTEST_EXTRA_S
        while True:
            job = client.get_json(f"/jobs/{job_id}", timeout=timeout)
            status = job.get("status")
            done = min(holes, round(float(job.get("progress") or 0.0) * holes))
            self._note(f"{box.id} 号盒子 · 第 {done} / {holes} 孔", head)
            if status == "succeeded":
                return
            if status in ("failed", "cancelled"):
                raise RuntimeError(job.get("message") or "自检没有做完")
            if self._clock() >= deadline:
                raise RuntimeError("自检超时")
            if self._stop.wait(JOB_POLL_S):
                return

    def _do_shutdown(self, reason: str = "") -> None:
        mp = self._mp
        was = self.state
        self._set_state(SHUTDOWN)
        wait_s = mp.power_off_wait_s
        self._begin(
            "shutdown",
            "正在关机",
            [
                "停止供料和分选",
                "各盒子关机",
                f"全部关完后等 {wait_s:g} 秒",
                "通知主控板断电",
                "总控关机",
            ],
        )
        self._step(0)
        self._set_out(feeder=False, clean=False)
        if was in (RUNNING, STARTING, CLEANING):
            self._wait(mp.feed_off_wait_s)
        self._boxes_run("stop")
        with self._lock:
            self._run_started = None
            self._next_clean = None

        self._step(1)
        self._quiet_boxes = True
        fleet = self.ctx.fleet
        self._refresh_boxes()
        ids = self._online_ids()
        targets = [b for b in self._targets() if b.id in ids]
        if targets:
            fleet._each(
                targets,
                lambda c, _b: c.post_json("/system/shutdown", timeout=fleet.cfg.request_timeout_s)
                or {},
            )
        deadline = self._clock() + mp.box_shutdown_timeout_s
        left: list[int] = sorted(b.id for b in targets)
        while left and not self._stop.is_set():
            self._refresh_boxes()
            ids = self._online_ids()
            left = [i for i in left if i in ids]
            self._note(f"已关 {len(targets) - len(left)} / {len(targets)}")
            if not left or self._clock() >= deadline:
                break
            self._wait(1.0)
        if left:
            self._note("、".join(f"{i} 号" for i in left) + "盒子没有关掉，不再等")
            for i in left:  # 弹窗随总控关机就没了，记下来下次开机还能看到
                self._log_event(
                    f"box{i}:SHUTDOWN",
                    self._box_source(i),
                    "关机时这个盒子没有关掉",
                    "在这个盒子上重新运行一次安装脚本（补关机权限），再看它的日志",
                )
            log.warning("有盒子没有关掉", extra={"boxes": left})

        self._step(2)
        if self.ctx.mcu.connected:
            self._wait(wait_s)
        else:  # 这段等待是给"主控板断电"留的；主控板不在线就没有断电这一步，不白等
            self._note("主控板不在线，不等")
        self._step(3)
        try:
            self.ctx.mcu.power_off(int(mp.power_off_delay_s))
        except McuError as e:
            self._note("主控板没有应答")
            log.warning("关机通知没有送到主控板", extra={"err": str(e)})
        self._step(4)
        self._result("shutdown", ok=True, message=reason, failed_boxes=[{"id": i} for i in left])
        self.ctx.runtime.shutdown()

    # ------------------------------------------------------------------ 故障表
    def _box_source(self, box_id: int) -> str:
        layer = self.ctx.cfg.fleet.box(int(box_id)).layer
        tail = f"（{LAYER_TEXT[layer]}）" if layer in ("upper", "lower") else ""
        return f"{box_id} 号盒子{tail}"

    def _current_faults(self) -> dict[str, tuple[str, str, str, str]]:
        """现在成立的故障：key → (来源, 文字, 怎么处理, 类别)。"""
        out: dict[str, tuple[str, str, str, str]] = {}
        mcu = self.ctx.mcu
        if not mcu.connected:
            out["mainboard:OFFLINE"] = (
                "主控板",
                "和主控板的通讯中断",
                "检查总控到主控板的线和主控板的电源",
                "comm",
            )
        else:
            for code in self._mb_codes():
                item = MAINBOARD_FAULTS.get(code)
                if item:
                    out[f"mainboard:{code:04X}"] = ("主控板", item[0], item[1], item[2])
        with self._lock:
            boxes, known = list(self._boxes), self._boxes_known
        if not known or self._quiet_boxes or self.state == SHUTDOWN:
            return out
        targets = {b.id for b in self._targets()}
        for d in boxes:
            bid = int(d["id"])
            if bid not in targets or not d.get("configured"):
                continue  # 名单刚改过、这一轮状态还是改之前查的：等下一轮
            src = self._box_source(bid)
            if not d.get("online"):
                out[f"box{bid}:OFFLINE"] = (src, "盒子不在线", "检查这个盒子的电源和网线", "comm")
                continue
            for code in d.get("faults") or []:
                text, hint = box_fault_text(str(code))
                out[f"box{bid}:{code}"] = (src, text, hint, "comm")
        return out

    def _refresh_faults(self) -> None:
        cur = self._current_faults()
        changed = False
        with self._lock:
            for key, (src, text, hint, cat) in cur.items():
                if key not in self._active:
                    entry = {
                        "key": key,
                        "source": src,
                        "text": text,
                        "hint": hint,
                        "category": cat,
                        "since": _iso(),
                        "until": None,
                    }
                    self._active[key] = entry
                    self._history.insert(0, entry)
                    changed = True
            for key in [k for k in self._active if k not in cur]:
                self._active.pop(key)["until"] = _iso()
                changed = True
            if changed:
                del self._history[FAULT_HISTORY_MAX:]
        if changed:
            self._save_history()

    def _log_event(self, key: str, source: str, text: str, hint: str) -> None:
        """记一条"发生过"的事（不是持续的故障），比如开机自检跳过了某个盒子。"""
        now = _iso()
        with self._lock:
            self._history.insert(
                0,
                {
                    "key": key,
                    "source": source,
                    "text": text,
                    "hint": hint,
                    "category": "event",
                    "since": now,
                    "until": now,
                },
            )
            del self._history[FAULT_HISTORY_MAX:]
        self._save_history()

    def _load_history(self) -> None:
        try:
            data = json.loads(self._fault_path.read_text(encoding="utf-8"))
            items = [d for d in data.get("history", []) if isinstance(d, dict) and d.get("key")]
        except (OSError, ValueError, AttributeError):
            items = []
        for d in items:  # 上次没等到恢复就关机了：算到上次关机为止
            if d.get("until") is None:
                d["until"] = d.get("since")
        self._history = items[:FAULT_HISTORY_MAX]

    def _save_history(self) -> None:
        with self._lock:
            data = {"history": [dict(d) for d in self._history]}
        try:
            atomic_write_json(self._fault_path, data)
        except OSError:
            log.exception("写故障记录失败")

    # ------------------------------------------------------------------ 接口
    def _active_faults(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(d) for d in self._active.values()]

    def faults(self, active_only: bool = False) -> dict[str, Any]:
        """``GET /machine/faults``：正在发生的在前，其余按时间倒序。"""
        self._require()
        with self._lock:
            items = [dict(d) for d in self._history]
        items.sort(key=lambda d: d["until"] is not None)
        if active_only:
            items = [d for d in items if d["until"] is None]
        return {"active": sum(1 for d in items if d["until"] is None), "items": items}

    def _busy(self, what: str) -> None:
        if self.state != IDLE and self.state != RUNNING:
            raise ApiError(
                "CONFLICT",
                f"{STATE_TEXT[self.state]}，现在不能{what}",
                {"state": self.state, "reasons": ["BUSY"]},
            )

    def request_start(self, force: bool = False) -> dict[str, Any]:
        """``POST /machine/start``。气压不足等 → 409；有通讯故障且没带 ``force`` → 409（界面弹窗确认后带上再发）。"""
        self._require()
        self._busy("运行")
        if self.state == RUNNING:
            raise ApiError("CONFLICT", "已经在运行", {"state": self.state, "reasons": ["BUSY"]})
        if self.ctx.license.locked:
            raise ApiError(
                "CONFLICT",
                "设备使用期限已到，输入授权码后才能运行",
                {"state": self.state, "reasons": ["LOCKED"]},
            )
        self._poll()
        faults = self._active_faults()
        hard = [f for f in faults if f["category"] in STOP_CATEGORIES]
        if hard:
            raise ApiError(
                "CONFLICT",
                f"{hard[0]['text']}，不能分选",
                {"state": self.state, "reasons": ["BLOCKED"], "faults": hard},
            )
        if faults and not force:
            raise ApiError(
                "CONFLICT",
                "有通讯故障，确认后才运行",
                {"state": self.state, "reasons": ["NEED_CONFIRM"], "faults": faults},
            )
        self._set_state(STARTING)
        self._cmds.put(("start", {"no_board": not self.ctx.mcu.connected}))
        return {"accepted": True, "state": self.state}

    def request_stop(self) -> dict[str, Any]:
        """``POST /machine/stop``：运行中走完整的停止顺序；已停止时只是让各盒子都停下。"""
        self._require()
        if self.state in (SELFTEST, SHUTDOWN, STOPPING):
            self._busy("停止")
        self._cmds.put(("stop", {}))
        return {"accepted": True, "state": self.state}

    def request_clean(self) -> dict[str, Any]:
        """``POST /machine/clean``：手动清灰。运行中走"停下 → 清灰 → 恢复"，已停止时直接清。"""
        self._require()
        self._busy("清灰")
        if not self.ctx.mcu.connected:
            raise ApiError("DEVICE_OFFLINE", "主控板不在线，不能清灰", {"device": "mainboard"})
        self._cmds.put(("clean", {}))
        return {"accepted": True, "state": self.state}

    def request_shutdown(self) -> dict[str, Any]:
        """``POST /machine/shutdown``：整机关机。"""
        self._require()
        if self.state == SHUTDOWN:
            raise ApiError("CONFLICT", "已经在关机", {"state": self.state, "reasons": ["BUSY"]})
        self._shutdown_seen = True
        self._set_state(SHUTDOWN)
        self._cmds.put(("shutdown", {"reason": "界面上点了关机"}))
        return {"accepted": True, "state": self.state}

    def set_outputs(self, patch: dict[str, Any]) -> dict[str, Any]:
        """``POST /machine/outputs``：手动开关喷阀 / 给料 / 灯光（清灰走 ``request_clean``）。"""
        self._require()
        self._busy("手动开关")
        bad = [k for k in patch if k not in ("valve", "feeder", "light")]
        if bad or not patch or any(not isinstance(v, bool) for v in patch.values()):
            raise ApiError(
                "VALIDATION", "只能开关 valve / feeder / light，值为 true 或 false", {"fields": bad}
            )
        if patch.get("feeder") and not self.ctx.mcu.connected:
            raise ApiError("DEVICE_OFFLINE", "主控板不在线，不能开给料", {"device": "mainboard"})
        if patch.get("feeder") and (reason := self._stop_reason()):
            raise ApiError("CONFLICT", f"{reason}，不能开给料", {"reasons": ["BLOCKED"]})
        ack = self._set_out(**patch)
        return {"outputs": dict(self.outputs), "mcu_ack": ack}

    def snapshot(self) -> dict[str, Any]:
        """``GET /machine``：界面每秒取一次。"""
        if not self.enabled:
            return {"enabled": False}
        mcu = self.ctx.mcu
        st = mcu.status
        faults = self._active_faults()
        hard = [f for f in faults if f["category"] in STOP_CATEGORIES]
        c = self.ctx.cfg.clean
        now = self._clock()
        with self._lock:
            phase = None
            if self._phase is not None:
                phase = {**self._phase, "steps": [dict(s) for s in self._phase["steps"]]}
            return {
                "enabled": True,
                "state": self.state,
                "state_text": STATE_TEXT[self.state],
                "phase": phase,
                "outputs": dict(self.outputs),
                "mainboard": {
                    "connected": bool(st.connected),
                    "pressure_low": int(P.EventCode.LOW_PRESSURE) in st.fault_codes,
                    "pressure_kpa": None if st.pressure is None else st.pressure / 10.0,
                },
                "run": {
                    "elapsed_s": (
                        None if self._run_started is None else int(now - self._run_started)
                    ),
                },
                "clean": {
                    "enabled": bool(c.enabled),
                    "period_min": c.period,
                    "next_in_s": (
                        None if self._next_clean is None else max(0, int(self._next_clean - now))
                    ),
                },
                "faults": faults,
                "locked": self.ctx.license.locked,
                "can_start": self.state == IDLE and not hard and not self.ctx.license.locked,
                "blocked_by": hard[0]["text"] if hard else None,
                "need_confirm": bool(faults) and not hard,
                "last": dict(self._last) if self._last else None,
            }
