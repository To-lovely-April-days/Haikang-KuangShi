"""下位机链路抽象 ``McuLink`` 与数据类型（docs/02 §3.6），以及串口实现 ``SerialMcuLink``。

- ``McuLink``：接口、类型与基于 ``send`` 的高层便捷方法，Mock 与串口实现共用；
- ``SerialTransport``：用标准库 ``termios`` 打开串口（不依赖 pyserial，算力盒上不用额外装包）；
- ``SerialMcuLink``：三个后台线程（连接管理 / 读取 / 心跳），指数退避重连、按 SEQ 匹配 ACK、
  超时重发同一 SEQ、心跳看门狗、时钟同步、读取下位机事件（协议见 docs/04_下位机协议_v0.2_定义稿.md）。

时间：协议里的时刻都以下位机时钟（0.1 ms）表示。主机侧统一用 ``time.monotonic()`` 秒，
``SerialMcuLink`` 在发送时按心跳测得的时钟差换算。
"""

from __future__ import annotations

import contextlib
import os
import select
import struct
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from oresorter.log import get_logger
from oresorter.mcu import protocol as P

if TYPE_CHECKING:
    from oresorter.config import AppConfig

log = get_logger(__name__)


class McuError(Exception):
    """下位机链路通用错误。"""


class McuTimeout(McuError):
    """等待 ACK 超时（已重发到上限）。"""


class McuDisconnected(McuError):
    """链路未连接。"""


class McuNack(McuError):
    """下位机拒绝（ACK result ≠ 0）。"""

    def __init__(self, result: int, cmd: int, detail: str = ""):
        self.result = result
        self.cmd = cmd
        text = P.ACK_RESULT_TEXT.get(result, f"result={result}")
        super().__init__(f"下位机拒绝 cmd=0x{cmd:02X}: {text}{(' ' + detail) if detail else ''}")


@dataclass(slots=True)
class Ack:
    ok: bool
    result: int
    data: bytes = b""
    seq: int = -1
    elapsed_ms: float = 0.0
    retries: int = 0

    @property
    def result_text(self) -> str:
        return P.ACK_RESULT_TEXT.get(self.result, f"result={self.result}")


@dataclass(slots=True)
class EjectItem:
    """一条喷阀指令：开阀时刻 + 开阀时长 + 全局喷头区间（1 起，含两端）。

    ``t_open`` 是主机时钟（``time.monotonic()``，秒），``duration`` 是秒；链路发送时换算成下位机时钟。
    """

    t_open: float
    duration: float
    nozzle_first: int
    nozzle_last: int


@dataclass
class McuStatus:
    """GET /state 的 ``mcu`` 段。"""

    connected: bool = False
    state: str = "unknown"
    last_heartbeat_ms: float | None = None
    rtt_ms: float | None = None
    faults: list[str] = field(default_factory=list)
    fault_codes: list[int] = field(default_factory=list)
    """STATUS 故障位图里置位的事件码（``faults`` 是它们的文字，另加链路自己的故障）。"""
    queue_len: int = 0
    pressure: int | None = None
    counters: dict[str, int] = field(default_factory=dict)
    reconnects: int = 0
    ack_timeouts: int = 0
    port: str = ""
    synced: bool = False
    """是否已完成时钟同步（未同步时喷阀指令发不出去）。"""
    sync_jitter_ms: float | None = None
    """最近一段时间时钟差测量值的波动（最大 − 最小），反映同步误差的量级。"""
    boot_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("last_heartbeat_ms", "rtt_ms", "sync_jitter_ms"):
            if d[k] is not None:
                d[k] = round(d[k], 2)
        return d


@dataclass(slots=True)
class LinkEvent:
    """链路事件：``kind`` ∈ connected | disconnected | status | event | counters | fault | nack。"""

    kind: str
    data: dict[str, Any]
    ts: float = field(default_factory=time.monotonic)


EventCallback = Callable[[LinkEvent], None]
EjectPrepare = Callable[[list[EjectItem]], list[EjectItem]]
"""``send_eject`` 的写出前回调：拿到这一批，返回实际要发的（可改时刻、可删）。"""

_M32 = 0xFFFFFFFF


def host_ticks(now: float | None = None) -> int:
    """主机时钟换成协议时间单位（0.1 ms，u32 回绕）。"""
    return int((time.monotonic() if now is None else now) * 1000 * P.TICKS_PER_MS) & _M32


def _ms_to_ticks(ms: float) -> int:
    return max(1, min(0xFFFF, round(float(ms) * P.TICKS_PER_MS)))


class McuLink(ABC):
    """下位机链路。后端是唯一主机：所有控制与参数都经这里下发。

    线程安全：``send`` 可被多个线程调用（内部串行化）；``send_eject`` 由发送线程高频调用，不等 ACK。
    """

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self._listeners: list[EventCallback] = []
        self._listeners_lock = threading.Lock()

    # ---- 连接 ----
    @abstractmethod
    def connect(self) -> None:
        """建立连接（串口实现为启动后台连接/心跳线程，不阻塞等待成功）。"""

    @abstractmethod
    def close(self) -> None: ...

    @property
    @abstractmethod
    def connected(self) -> bool: ...

    @property
    @abstractmethod
    def status(self) -> McuStatus: ...

    # ---- 收发 ----
    @abstractmethod
    def send(
        self, cmd: int, payload: bytes = b"", *, need_ack: bool = True, timeout: float | None = None
    ) -> Ack:
        """发送一帧。``need_ack`` 时阻塞等待 ACK（含重发），超时抛 McuTimeout，被拒抛 McuNack，
        未连接抛 McuDisconnected。``timeout=None`` 用实现自己的默认 ACK 超时（串口为 ``ack_timeout``）。
        ``need_ack=False`` 立即返回 ``Ack(ok=True, result=0)``。"""

    @abstractmethod
    def send_eject(self, batch: list[EjectItem], *, prepare: EjectPrepare | None = None) -> None:
        """发送喷阀批（不等 ACK；超过 100 条自动拆帧）。未连接 / 未完成时钟同步时静默丢弃并计数。

        ``prepare`` 在**真正写出之前**调一次（串口已经轮到这一批、不会再等了），返回实际要发的指令，
        可以改时刻、可以删掉几条；返回空列表就什么都不发。调用方用它按"此刻"修正来不及的指令——
        从调用本方法到写出之间可能要等上一帧的应答（心跳约 3 ms），在调用之前算就把这段等待漏掉了。
        回调在持有发送锁时执行，要快，不能再调本链路的发送方法。
        """

    def debug_info(self) -> dict[str, Any]:
        """调试页用的链路内部信息（计数、时钟同步、最近收发的帧）。"""
        return {}

    def supports(self, cmd: int) -> bool:
        """下位机是否实现了这条指令（``system.mcu_profile``）。

        不支持的指令 ``send`` 不会真的发出去，直接返回成功——这样下位机固件只写了一部分时，
        运行 / 停止 / 下发参数这些流程照常走，不会因为等不到应答而报链路故障。
        """
        allowed = P.PROFILE_COMMANDS.get(self.cfg.system.mcu_profile)
        return allowed is None or int(cmd) in allowed

    # ---- 事件 ----
    def on_event(self, cb: EventCallback) -> Callable[[], None]:
        with self._listeners_lock:
            self._listeners.append(cb)

        def off() -> None:
            with self._listeners_lock:
                if cb in self._listeners:
                    self._listeners.remove(cb)

        return off

    def _emit(self, kind: str, **data: Any) -> None:
        with self._listeners_lock:
            cbs = list(self._listeners)
        ev = LinkEvent(kind, data)
        for cb in cbs:
            try:
                cb(ev)
            except Exception:
                log.exception("下位机事件回调异常", extra={"kind": kind})

    # ---- 高层便捷方法（基于 send）----
    def heartbeat(self, host_time: int | None = None, timeout: float = 0.2) -> P.StatusPayload:
        if host_time is None:
            host_time = host_ticks()
        ack = self.send(P.Cmd.HEARTBEAT, P.pack_heartbeat(host_time), timeout=timeout)
        return P.StatusPayload.unpack(ack.data)

    def run(self) -> Ack:
        return self.send(P.Cmd.RUN)

    def pause(self) -> Ack:
        return self.send(P.Cmd.PAUSE)

    def stop(self) -> Ack:
        return self.send(P.Cmd.STOP)

    def set_params(self, params: dict[int, int]) -> Ack:
        """批量写参数；越界由下位机拒绝（result=3），整批不生效。"""
        if not params:
            return Ack(ok=True, result=0)
        return self.send(P.Cmd.SET_PARAM, P.pack_set_param(params))

    def get_params(self, ids: list[int]) -> dict[int, int]:
        if not self.supports(P.Cmd.GET_PARAM):
            return {}
        ack = self.send(P.Cmd.GET_PARAM, P.pack_get_param(ids))
        return P.unpack_param_values(ack.data)

    def push_all_params(self) -> Ack:
        """重连后/启动时全量下发配置中的下位机参数。"""
        return self.set_params(P.params_from_config(self.cfg))

    def valve_test_single(
        self, hole: int, duration_ms: float | None = None, *, wait_ack: bool = True
    ) -> Ack:
        """喷嘴 ``hole`` 立即吹一次；``duration_ms`` 缺省取 ``valve.test_blow``。

        ``wait_ack=False``：发出去就返回，不等应答、不重发（连续轮吹用：应答偶尔坏一帧时不停顿，
        也不会因为重发让同一个阀多吹一次）。
        """
        ticks = _ms_to_ticks(self.cfg.valve.test_blow if duration_ms is None else duration_ms)
        return self.send(
            P.Cmd.VALVE_TEST_SINGLE, P.pack_valve_test_single(hole, ticks), need_ack=wait_ack
        )

    def valve_test_cycle(
        self, frm: int, to: int, interval_ms: int, duration_ms: float | None = None
    ) -> Ack:
        ticks = _ms_to_ticks(self.cfg.valve.test_blow if duration_ms is None else duration_ms)
        return self.send(
            P.Cmd.VALVE_TEST_CYCLE, P.pack_valve_test_cycle(frm, to, interval_ms, ticks)
        )

    def read_events(self) -> list[P.EventPayload]:
        """取走下位机缓存的事件（下位机没实现这条指令时返回空）。"""
        if not self.supports(P.Cmd.READ_EVENTS):
            return []
        return P.unpack_events(self.send(P.Cmd.READ_EVENTS).data)

    def valve_test_stop(self) -> Ack:
        return self.send(P.Cmd.VALVE_TEST_STOP)

    def valve_reset(self) -> Ack:
        return self.send(P.Cmd.VALVE_RESET)

    def power_off(self, delay_s: int) -> Ack:
        """关机通知（主控板）：对面应答后等 ``delay_s`` 秒切断整机电源。"""
        return self.send(P.Cmd.POWER_OFF, P.pack_power_off(delay_s))

    def clean_now(self) -> Ack:
        return self.send(P.Cmd.CLEAN_NOW)

    def reset_link(self) -> Ack:
        return self.send(P.Cmd.RESET_LINK)


# --------------------------------------------------------------------------------------
# 传输层
# --------------------------------------------------------------------------------------


class Transport(ABC):
    """字节流传输：串口，或测试里连 ``MockMcuServer`` 的回环。"""

    name: str = ""

    @abstractmethod
    def read(self, timeout: float) -> bytes | None:
        """读到的字节；``timeout`` 内没有数据返回 ``None``；对端关闭 / 设备被拔出抛 ``OSError``。"""

    @abstractmethod
    def write(self, data: bytes) -> None:
        """全部写出；失败抛 ``OSError``。"""

    @abstractmethod
    def close(self) -> None:
        """关闭；可重复调用，会唤醒阻塞在 ``read`` 的线程。"""


class SerialTransport(Transport):
    """串口（8N1，原始模式），只用标准库 ``termios``。

    读线程阻塞在 ``select`` 时由另一线程关闭：用一条自唤醒管道叫醒它，由读线程先退出再关描述符，
    避免"描述符被关闭后编号又被别处复用"。
    """

    WRITE_TIMEOUT_S = 1.0

    def __init__(self, port: str, baudrate: int):
        import termios

        self.name = port
        self.baudrate = int(baudrate)
        speed = getattr(termios, f"B{self.baudrate}", None)
        if speed is None:
            raise OSError(f"本系统不支持波特率 {self.baudrate}")
        fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            attrs = termios.tcgetattr(fd)
            attrs[0] = 0  # iflag：不做任何输入转换
            attrs[1] = 0  # oflag
            attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL  # 8 数据位、无校验、1 停止位
            attrs[3] = 0  # lflag：非规范模式、无回显
            attrs[4] = attrs[5] = speed
            attrs[6][termios.VMIN] = 0
            attrs[6][termios.VTIME] = 0
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            termios.tcflush(fd, termios.TCIOFLUSH)
        except termios.error as exc:
            os.close(fd)
            raise OSError(f"串口 {port} 配置失败: {exc}") from exc
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        self._wake_r, self._wake_w = os.pipe()
        self._closed = False
        self._io_lock = threading.Lock()  # 读线程持有期间描述符不会被关

    def read(self, timeout: float) -> bytes | None:
        with self._io_lock:
            if self._closed:
                raise OSError("串口已关闭")
            ready, _, _ = select.select([self._fd, self._wake_r], [], [], timeout)
            if self._closed or self._wake_r in ready:
                raise OSError("串口已关闭")
            if not ready:
                return None
            data = os.read(self._fd, 65536)
        if not data:
            raise OSError("串口无数据返回（设备可能已拔出）")
        return data

    def write(self, data: bytes) -> None:
        if self._closed:
            raise OSError("串口已关闭")
        view = memoryview(data)
        deadline = time.monotonic() + self.WRITE_TIMEOUT_S
        while view:
            try:
                n = os.write(self._fd, view)
            except BlockingIOError:
                n = 0
            view = view[n:]
            if view:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise OSError("串口写超时")
                select.select([], [self._fd], [], remaining)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(OSError):
            os.write(self._wake_w, b"x")
        with self._io_lock:
            for fd in (self._fd, self._wake_r, self._wake_w):
                with contextlib.suppress(OSError):
                    os.close(fd)


TransportFactory = Callable[[], Transport]

# --------------------------------------------------------------------------------------
# 串口链路
# --------------------------------------------------------------------------------------

_STATUS_SIZE = struct.calcsize(P.StatusPayload.FMT)
_THREAD_JOIN_S = 2.0
_RTT_SANE_MS = 60_000
_SYNC_WINDOW = 30  # 时钟同步取最近多少次心跳（100 ms 一次 → 3 s）
_SYNC_MIN_SAMPLES = 3  # 至少这么多次才认为同步完成
_SYNC_JUMP_TICKS = 2000  # 时钟差一次跳变超过 200 ms：下位机重启过（或时钟被改了），重新同步
_FRAME_LOG_SIZE = 200
_FRAME_LOG_HEX_BYTES = 48


class _Waiter:
    """一次需 ACK 的请求的等待者：按 SEQ 登记，读线程收到应答后填结果并唤醒。"""

    __slots__ = ("cmd", "data", "disconnected", "event", "result", "seq")

    def __init__(self, seq: int, cmd: int):
        self.seq = seq
        self.cmd = cmd
        self.event = threading.Event()
        self.result: int = -1
        self.data: bytes = b""
        self.disconnected = False


class _Conn:
    """一次连接的句柄（传输 + 建立时刻），用身份比较判断是否仍是当前连接。"""

    __slots__ = ("t_connected", "tr")

    def __init__(self, tr: Transport):
        self.tr = tr
        self.t_connected = time.monotonic()


class SerialMcuLink(McuLink):
    """串口下位机链路（算力盒为主机，RS422 全双工 / RS485）。

    线程模型（全部 daemon，``close()`` 在 2 s 内 join）：

    - ``mcu-conn`` 连接管理：未连接时打开串口，失败按 ``backoff_min→backoff_max`` 指数退避；打开后发
      ``connected`` 事件，``auto_push_params`` 时全量下发参数 + RESET_LINK；之后等待断开通知。
      串口"打开成功"不代表下位机在线：收不到 STATUS 时由心跳看门狗判超时、关闭并重开。
    - ``mcu-reader`` 读取：``Transport.read`` → ``FrameParser`` → 分发：ACK 按 SEQ 匹配等待者；
      STATUS 同时更新状态、心跳时刻与时钟同步。读失败 → 断开。
    - ``mcu-heartbeat`` 心跳：每 ``heartbeat_interval``（100 ms）发一帧 HEARTBEAT。**心跳不等 ACK、
      不重发**；距上次收到 STATUS 超过 ``heartbeat_timeout``（500 ms）→
      ``fault(code=MCU_HEARTBEAT_TIMEOUT)`` 并断开重连。STATUS 里 ``events_pending > 0`` 时由本线程
      发 READ_EVENTS 取走事件。

    ``send``：发送锁内分配 SEQ（1..65535 回绕）并写出；需 ACK 时等待 ``ack_timeout``，超时重发
    **同一 SEQ** 最多 ``ack_retries`` 次，仍无应答 → ``fault(code=MCU_ACK_TIMEOUT)``、断开重连并抛
    ``McuTimeout``。等待期间链路断开 → 抛 ``McuDisconnected``。

    时钟同步：每次 STATUS 给出一个时钟差样本 ``mcu_time_rx − host_time_echo − 帧传输时间``。传输与
    处理延迟只会让样本偏大，所以取最近 ``_SYNC_WINDOW`` 个样本的最小值；样本不足
    ``_SYNC_MIN_SAMPLES`` 个时视为未同步，喷阀指令不发。时钟差一次跳变超过 200 ms 判为下位机重启
    （复位后时钟从 0 重新计），清空样本重新同步。

    本实现按全双工收发（现场是 RS422）。两线 RS485 半双工要求"等应答期间不发任何帧"，这里没有做，
    换成两线制之前需要补上。

    事件时序约定：``connected`` 属性先于 ``disconnected`` 事件翻转为 False；``close()`` 可在事件回调内
    调用（不会 join 当前线程）。
    """

    def __init__(
        self,
        cfg: AppConfig,
        *,
        port: str | None = None,
        baudrate: int | None = None,
        transport_factory: TransportFactory | None = None,
        heartbeat_interval: float = 0.1,
        heartbeat_timeout: float = 0.5,
        ack_timeout: float = 0.05,
        ack_retries: int = 3,
        backoff_min: float = 0.5,
        backoff_max: float = 5.0,
        auto_push_params: bool = True,
        recv_timeout: float = 0.2,
        bus_reply_wait: float = 0.01,
        frame_gap: float = 0.001,
    ):
        super().__init__(cfg)
        self.port = port or cfg.system.mcu_serial_port
        self.baudrate = int(baudrate or cfg.system.mcu_baudrate)
        self._transport_factory: TransportFactory = transport_factory or (
            lambda: SerialTransport(self.port, self.baudrate)
        )
        self.heartbeat_interval = float(heartbeat_interval)
        self.heartbeat_timeout = float(heartbeat_timeout)
        self.ack_timeout = float(ack_timeout)
        self.ack_retries = int(ack_retries)
        self.backoff_min = float(backoff_min)
        self.backoff_max = float(backoff_max)
        self.auto_push_params = bool(auto_push_params)
        self.recv_timeout = float(recv_timeout)
        self.bus_reply_wait = float(bus_reply_wait)
        self.frame_gap = float(frame_gap)

        self._lock = threading.RLock()  # 保护连接句柄、等待者表、状态缓存与计数
        self._send_lock = threading.Lock()  # 串行化 SEQ 分配 + 写出
        self._stop = threading.Event()
        self._wake_conn = threading.Event()  # 通知连接线程：当前连接已断开
        self._conn_ready = threading.Event()  # 通知读线程：有新连接
        self._online = False  # 当前连接上是否收到过 STATUS（串口能打开不等于下位机在线）
        self._online_evt = threading.Event()
        self._threads: list[threading.Thread] = []
        self._conn: _Conn | None = None
        self._seq = 0
        self._waiters: dict[int, _Waiter] = {}
        self._unwaited: deque[int] = deque(
            maxlen=64
        )  # 不等应答就返回的帧的 SEQ（应答到了不算"迟到"）
        # 总线占用（协议 1.5：等应答期间不发别的帧）。以下三项只在持有 _send_lock 时改写
        self._bus_idle = threading.Event()
        self._bus_idle.set()
        self._bus_deadline = 0.0  # 上一帧的应答最晚等到什么时候
        self._bus_next_tx = 0.0  # 上一帧发完并留出帧间隔之后，最早什么时候能发下一帧
        self._bus_wait_expired = 0

        self._ever_connected = False
        self._reconnects = 0
        self._ack_timeouts = 0
        self._heartbeat_timeouts = 0
        self._late_acks = 0
        self._crc_errors = 0
        self._hb_sent = 0
        self._status_recv = 0
        self._last_status: P.StatusPayload | None = None
        self._last_status_t: float | None = None
        self._rtt_ms: float | None = None
        self._event_faults: dict[int, str] = {}  # 事件里 level=2 的文字（重连后清空）
        self._hb_fault = False
        self._hb_nack_result = int(P.AckResult.OK)
        self._backoff = self.backoff_min
        # 时钟同步
        self._sync_ref: int | None = None  # 第一个样本（u32），其余样本存相对它的有符号差
        self._sync_deltas: deque[int] = deque(maxlen=_SYNC_WINDOW)
        self._boot_id: int | None = None
        self._boot_changes = 0
        self._boot_id_drift = 0  # boot_id 变了但时钟连续的次数（固件把它做成计数器时会一直涨）
        # 一帧心跳在线上占的时间（0.1 ms）：每字节 10 位
        hb_len = P.HEADER_LEN + 4 + P.CRC_LEN
        self._hb_tx_ticks = round(hb_len * 10 / self.baudrate * 1000 * P.TICKS_PER_MS)
        # 调试
        self._frame_log: deque[dict[str, Any]] = deque(maxlen=_FRAME_LOG_SIZE)
        self.eject_dropped_offline = 0
        self.eject_dropped_nosync = 0
        self.eject_frames_sent = 0
        self.eject_items_sent = 0
        self._skipped_unsupported = 0
        self._warn_short_status = True
        self._last_status_raw = b""  # 最近一帧 STATUS 的原始负载（调试页显示）
        self._last_bad_frame = b""  # 最近一个校验不过的帧（调试用）

    # ---- 生命周期 ----
    def connect(self) -> None:
        """启动后台线程（不阻塞等待连上）。可在 ``close()`` 之后再次调用。"""
        with self._lock:
            if any(t.is_alive() for t in self._threads):
                return
            # 每次 connect 新建 stop 事件并传给线程：上一代线程持有的旧事件保持置位，不会被复活
            stop = threading.Event()
            self._stop = stop
            self._wake_conn.clear()
            self._conn_ready.clear()
            self._threads = [
                threading.Thread(
                    target=self._conn_loop, args=(stop,), name="mcu-conn", daemon=True
                ),
                threading.Thread(
                    target=self._reader_loop, args=(stop,), name="mcu-reader", daemon=True
                ),
                threading.Thread(
                    target=self._heartbeat_loop, args=(stop,), name="mcu-heartbeat", daemon=True
                ),
            ]
            for t in self._threads:
                t.start()
        log.info("下位机链路启动", extra={"port": self.port, "baudrate": self.baudrate})

    def close(self) -> None:
        """停止线程、关闭串口、唤醒所有等待者（抛 McuDisconnected）、发 ``disconnected`` 事件。可重复调用。"""
        self._stop.set()
        with self._lock:
            threads, self._threads = self._threads, []
            conn = self._conn
            self._wake_conn.set()
        if conn is not None:
            self._drop_conn(conn, "close", emit=False)
        me = threading.current_thread()
        for t in threads:
            if t is me:
                continue  # 回调内 close()：不能 join 自己，当前线程随 stop 自行退出
            t.join(_THREAD_JOIN_S)
            if t.is_alive():
                log.error("下位机线程未能在时限内退出", extra={"thread_name": t.name})
        with self._lock:
            conn = self._conn
        if conn is not None:
            self._drop_conn(conn, "close", emit=False)
        if threads:
            log.info("下位机链路已关闭", extra={"port": self.port})
            self._emit("disconnected", reason="close")

    @property
    def connected(self) -> bool:
        """下位机在线：串口已打开，并且在这次打开后收到过 STATUS。"""
        return self._conn is not None and self._online

    # ---- 连接管理线程 ----
    def _reset_sync(self) -> None:
        """调用方须持有 ``_lock``。"""
        self._sync_ref = None
        self._sync_deltas.clear()

    def _conn_loop(self, stop: threading.Event) -> None:
        backoff = self.backoff_min
        while not stop.is_set():
            try:
                tr = self._transport_factory()
            except OSError as exc:
                log.warning(
                    "下位机串口打开失败，退避重试",
                    extra={"port": self.port, "err": str(exc), "backoff_s": round(backoff, 2)},
                )
                with self._lock:
                    self._backoff = backoff
                if stop.wait(backoff):
                    break
                backoff = min(backoff * 2, self.backoff_max)
                continue
            conn = _Conn(tr)
            with self._lock:
                if stop.is_set():
                    tr.close()
                    break
                self._conn = conn
                self._event_faults.clear()
                self._hb_fault = False
                self._hb_nack_result = int(P.AckResult.OK)
                self._last_status = None
                self._last_status_t = None
                self._rtt_ms = None
                self._boot_id = None
                self._reset_sync()
                self._online = False
                self._online_evt.clear()
                self._wake_conn.clear()
                status_before = self._status_recv
                self._conn_ready.set()
            log.debug("下位机串口已打开，等待应答", extra={"port": self.port})
            # 等第一帧 STATUS：收到才算连上（没收到由心跳看门狗断开，下面的循环负责退避重开）
            while not stop.is_set() and not self._online_evt.wait(0.05):
                with self._lock:
                    if self._conn is not conn:
                        break
            with self._lock:
                online = self._conn is conn and self._online
                if online:
                    reconnect = self._ever_connected
                    self._ever_connected = True
                    if reconnect:
                        self._reconnects += 1
                    reconnects = self._reconnects
            if online and not stop.is_set():
                log.info(
                    "下位机已连接" if not reconnect else "下位机已重连",
                    extra={"port": self.port, "baudrate": self.baudrate, "reconnects": reconnects},
                )
                self._emit("connected", port=self.port, reconnects=reconnects)
                if self.auto_push_params:
                    self._initial_push()
            while not stop.is_set():
                self._wake_conn.wait(1.0)
                with self._lock:
                    if self._conn is not conn:
                        break
                    self._wake_conn.clear()  # 误唤醒
            if stop.is_set():
                break
            # 只有"稳定"连接（收到过 STATUS 且存活 ≥ 2×heartbeat_timeout）断开才重置退避；
            # 打开后一直没有应答的（下位机没上电 / 没接线）沿用上一轮退避并继续翻倍，避免刷屏。
            lived = time.monotonic() - conn.t_connected
            with self._lock:
                saw_status = self._status_recv > status_before
            stable = saw_status and lived >= 2 * self.heartbeat_timeout
            if stable:
                backoff = self.backoff_min
            else:
                log.warning(
                    "下位机无应答或连接不稳定，退避重试",
                    extra={
                        "lived_ms": round(lived * 1000, 1),
                        "saw_status": saw_status,
                        "backoff_s": round(backoff, 2),
                    },
                )
            with self._lock:
                self._backoff = backoff
            if stop.wait(backoff):
                break
            if not stable:
                backoff = min(backoff * 2, self.backoff_max)

    def _initial_push(self) -> None:
        """连接建立后：全量下发参数 + RESET_LINK。失败只记日志，由上层决定是否重试。"""
        try:
            ack = self.push_all_params()
            log.info("下位机参数已全量下发", extra={"retries": ack.retries})
        except McuError as exc:
            log.warning("下位机参数全量下发失败", extra={"err": str(exc)})
            return
        try:
            self.reset_link()
            log.info("下位机 RESET_LINK 完成")
        except McuError as exc:
            log.warning("下位机 RESET_LINK 失败", extra={"err": str(exc)})

    def _drop_conn(self, conn: _Conn, reason: str, *, emit: bool = True) -> bool:
        """断开指定连接（若仍是当前连接）：关串口、唤醒等待者、通知连接线程重连。"""
        with self._lock:
            if self._conn is not conn:
                return False
            was_online = self._online
            self._conn = None
            self._online = False
            self._conn_ready.clear()
            waiters = list(self._waiters.values())
            self._waiters.clear()
            self._last_status_t = None
            self._rtt_ms = None
            self._reset_sync()
            self._wake_conn.set()
        for w in waiters:
            w.disconnected = True
            w.event.set()
        conn.tr.close()
        if was_online:
            log.warning(
                "下位机链路断开",
                extra={"port": self.port, "reason": reason, "pending_acks": len(waiters)},
            )
        if emit and was_online:
            self._emit("disconnected", reason=reason)
        return True

    # ---- 读线程 ----
    def _reader_loop(self, stop: threading.Event) -> None:
        while not stop.is_set():
            if not self._conn_ready.wait(0.5):
                continue
            conn = self._conn
            if conn is None:
                continue
            parser = P.FrameParser()
            crc_seen = 0
            while not stop.is_set():
                try:
                    data = conn.tr.read(self.recv_timeout)
                except OSError as exc:
                    self._drop_conn(conn, f"读取错误: {exc}")
                    break
                if self._conn is not conn:
                    break
                if data is None:
                    continue
                for frame in parser.feed(data):
                    self._bus_idle.set()  # 收到了应答，总线空出来了
                    self._log_frame("rx", frame.cmd, frame.seq, frame.payload)
                    self._dispatch(frame)
                if parser.crc_errors != crc_seen:
                    self._bus_idle.set()  # 应答到了，只是校验不过；总线也空出来了
                    with self._lock:
                        self._crc_errors += parser.crc_errors - crc_seen
                        self._last_bad_frame = parser.last_bad
                    log.warning(
                        "下位机帧 CRC 错误",
                        extra={
                            "crc_errors": parser.crc_errors,
                            "resyncs": parser.resyncs,
                            "hex": parser.last_bad[:64].hex(" ").upper(),
                        },
                    )
                    crc_seen = parser.crc_errors

    def _dispatch(self, frame: P.McuFrame) -> None:
        if not frame.is_ack:
            log.debug("忽略非应答帧", extra={"cmd": f"0x{frame.cmd:02X}", "seq": frame.seq})
            return
        if frame.cmd == P.Report.STATUS:
            self._on_status(frame)
        elif frame.payload:
            self._resolve_waiter(frame.seq, frame.cmd, frame.payload[0], frame.payload[1:])
        else:
            log.warning("ACK 帧无 result 字节", extra={"cmd": f"0x{frame.cmd:02X}"})

    def _on_status(self, frame: P.McuFrame) -> None:
        """STATUS(0x81)：HEARTBEAT 的应答（payload = result + StatusPayload）。

        任何 CRC 正确的 0x81 帧（包括只有 result 字节的拒绝应答）都说明对端活着，先刷新看门狗；
        只有带完整 StatusPayload 的帧才更新状态快照、RTT 与时钟同步。
        """
        payload = frame.payload
        now = time.monotonic()
        with self._lock:
            if self._conn is not None:
                self._last_status_t = now
                self._hb_fault = False
        self._last_status_raw = bytes(payload)
        if len(payload) >= 1 + P.STATUS_MIN_LEN:
            result, data = payload[0], payload[1:]
        elif payload:  # 只有 result：下位机拒绝了心跳（例如 fault 态回 DEVICE_FAULT）
            self._note_heartbeat_result(payload[0])
            self._resolve_waiter(frame.seq, frame.cmd, payload[0], b"")
            return
        else:
            log.warning("STATUS 帧为空", extra={"seq": frame.seq})
            return
        try:
            sp = P.StatusPayload.unpack_lenient(data)
        except P.ProtocolError as exc:
            log.warning("STATUS 负载解析失败", extra={"err": str(exc)})
            return
        if len(data) < _STATUS_SIZE and self._warn_short_status:
            self._warn_short_status = False
            log.warning(
                "下位机的 STATUS 比协议规定的短，缺的字段按 0 处理",
                extra={"got": 1 + len(data), "expect": 1 + _STATUS_SIZE},
            )
        self._note_heartbeat_result(result)
        changed_from: str | None = None
        rebooted = False
        with self._lock:
            prev = self._last_status
            self._last_status = sp
            self._status_recv += 1
            if self._conn is not None and not self._online:
                self._online = True
                self._online_evt.set()
            rtt = P.ticks_diff(host_ticks(now), sp.host_time_echo) / P.TICKS_PER_MS
            if 0 <= rtt < _RTT_SANE_MS:
                self._rtt_ms = rtt
            # 时钟差样本：下位机收到心跳末字节的时刻 − 主机开始发的时刻 − 这一帧在线上的时间
            sample = (sp.mcu_time_rx - sp.host_time_echo - self._hb_tx_ticks) & _M32
            # 下位机重启的判据：时钟差突然跳了一大截（复位后 mcu_time 从 0 重新计）。
            # 不单看 boot_id：有的固件把它做成了每帧自增的计数，那样每次心跳都会被当成"重启"，
            # 永远对不上时。boot_id 变了但时钟连续的，只记一次提示，照常同步。
            jumped = (
                self._sync_ref is not None
                and bool(self._sync_deltas)
                and abs(P.ticks_diff(sample, (self._sync_ref + min(self._sync_deltas)) & _M32))
                > _SYNC_JUMP_TICKS
            )
            if jumped:
                rebooted = True
                self._boot_changes += 1
                self._reset_sync()
            elif self._boot_id is not None and sp.boot_id != self._boot_id:
                self._boot_id_drift += 1
            self._boot_id = sp.boot_id
            if self._sync_ref is None:
                self._sync_ref = sample
            self._sync_deltas.append(P.ticks_diff(sample, self._sync_ref))
            if prev is None or prev.state != sp.state:
                changed_from = prev.state_text if prev is not None else None
        self._resolve_waiter(frame.seq, frame.cmd, result, data)
        if rebooted:
            log.warning("下位机时钟跳变（重启过），重新同步时钟", extra={"boot_id": sp.boot_id})
            self._emit("reboot", boot_id=sp.boot_id)
        if changed_from is not None or prev is None:
            self._emit(
                "status",
                state=sp.state_text,
                prev_state=changed_from,
                queue_len=sp.queue_len,
                faults=sp.fault_codes(),
            )

    def _note_heartbeat_result(self, result: int) -> None:
        """记录心跳应答 result 的变化（被拒绝 ↔ 正常），只在变化时打日志。"""
        with self._lock:
            if result == self._hb_nack_result:
                return
            prev, self._hb_nack_result = self._hb_nack_result, int(result)
        if result != P.AckResult.OK:
            log.warning(
                "下位机对心跳返回错误应答（链路保持连接）",
                extra={"result": result, "text": P.ACK_RESULT_TEXT.get(result, f"result={result}")},
            )
        else:
            log.info("下位机心跳应答恢复正常", extra={"prev_result": prev})

    def _resolve_waiter(self, seq: int, cmd: int, result: int, data: bytes) -> None:
        with self._lock:
            w = self._waiters.get(seq)
            if w is not None and (w.cmd & 0x7F) != (cmd & 0x7F):
                log.warning(
                    "ACK 指令码与等待者不匹配",
                    extra={"seq": seq, "cmd": f"0x{cmd:02X}", "expect": f"0x{w.cmd:02X}"},
                )
                w = None
            if w is not None:
                del self._waiters[seq]
            elif cmd != P.Report.STATUS and seq not in self._unwaited:
                self._late_acks += 1  # 重发超时后迟到的 ACK，或下位机多发
        if w is not None:
            w.result = result
            w.data = data
            w.event.set()

    def _pull_events(self) -> None:
        """READ_EVENTS：取走下位机缓存的事件并逐条发 ``event``。"""
        try:
            events = self.read_events()
        except (McuError, P.ProtocolError) as exc:
            log.debug("读取下位机事件失败", extra={"err": str(exc)})
            return
        for ev in events:
            if ev.level >= 2:
                with self._lock:
                    self._event_faults[ev.code] = ev.text
                log.warning(
                    "下位机故障事件",
                    extra={"code": f"0x{ev.code:04X}", "text": ev.text, "detail": ev.detail},
                )
            else:
                log.info(
                    "下位机事件",
                    extra={
                        "code": f"0x{ev.code:04X}",
                        "level": ev.level,
                        "text": ev.text,
                        "detail": ev.detail,
                    },
                )
            self._emit("event", code=ev.code, level=ev.level, detail=ev.detail, text=ev.text)

    # ---- 心跳线程 ----
    def _heartbeat_loop(self, stop: threading.Event) -> None:
        last_counters = 0.0
        while not stop.wait(self.heartbeat_interval):
            conn = self._conn
            if conn is None:
                continue
            now = time.monotonic()
            with self._lock:
                last = self._last_status_t if self._last_status_t is not None else conn.t_connected
                sp = self._last_status
            age = now - last
            if age > self.heartbeat_timeout:
                with self._lock:
                    self._hb_fault = True
                    self._heartbeat_timeouts += 1
                if self._online:  # 从没应答过的（下位机没上电 / 没接线）不算"掉线"，不报故障事件
                    log.warning(
                        "心跳超时，置链路故障并重连",
                        extra={"age_ms": round(age * 1000, 1), "timeout_s": self.heartbeat_timeout},
                    )
                    self._emit("fault", code="MCU_HEARTBEAT_TIMEOUT", age_ms=round(age * 1000, 1))
                self._drop_conn(conn, "心跳超时")
                continue
            try:
                self._request(
                    P.Cmd.HEARTBEAT,
                    None,  # 负载（主机时钟）在发送锁内、写出前一刻才取，减小同步误差
                    need_ack=False,
                    timeout=self.ack_timeout,
                    retries=0,
                    fault_on_timeout=False,
                )
                with self._lock:
                    self._hb_sent += 1
            except McuError as exc:
                log.debug("心跳发送失败", extra={"err": str(exc)})
                continue
            if sp is not None and sp.events_pending > 0 and self.supports(P.Cmd.READ_EVENTS):
                self._pull_events()
            if sp is not None and now - last_counters >= 1.0:
                last_counters = now
                self._emit("counters", **sp.counters())  # 每秒一次，供界面刷新计数

    # ---- 收发 ----
    def _alloc_seq(self) -> int:
        """1..65535 回绕（0 不用，便于区分"未分配"）。调用方须持有 ``_send_lock``。"""
        self._seq = self._seq % 0xFFFF + 1
        return self._seq

    def _log_frame(self, direction: str, cmd: int, seq: int, payload: bytes) -> None:
        """记进调试用的帧环形缓冲；心跳和状态帧太密，不记。"""
        if cmd in (P.Cmd.HEARTBEAT, P.Report.STATUS):
            return
        try:
            name = P.Cmd(cmd & 0x7F).name + ("_ACK" if cmd & P.ACK_FLAG else "")
        except ValueError:
            name = f"0x{cmd:02X}"
        self._frame_log.append(
            {
                "t": round(time.time(), 3),
                "dir": direction,
                "cmd": name,
                "seq": seq,
                "len": len(payload),
                "hex": payload[:_FRAME_LOG_HEX_BYTES].hex(" ").upper()
                + (" …" if len(payload) > _FRAME_LOG_HEX_BYTES else ""),
            }
        )

    def _bus_acquire(self) -> None:
        """发送前等总线空闲：上一帧的应答回来（最长 ``bus_reply_wait``），并留出帧间隔。

        调用方须持有 ``_send_lock``。不这样做的话，心跳和别的指令可能紧挨着发出去，下位机正在
        处理 / 应答前一帧时收到后一帧，容易把后一帧丢掉（表现为指令偶尔要重发、动作卡顿）。
        """
        if not self._bus_idle.is_set():
            remaining = self._bus_deadline - time.monotonic()
            if remaining <= 0 or not self._bus_idle.wait(remaining):
                self._bus_wait_expired += 1
            self._bus_idle.set()
        gap = self._bus_next_tx - time.monotonic()
        if gap > 0:
            time.sleep(gap)

    def _bus_occupy(self, nbytes: int, *, expect_reply: bool) -> None:
        """登记即将写出的一帧占用总线多久；须在写出 **之前** 调（应答可能在写函数返回前就到）。"""
        t_end = time.monotonic() + nbytes * 10 / self.baudrate  # 每字节 10 位
        self._bus_next_tx = t_end + self.frame_gap
        if expect_reply:
            self._bus_deadline = t_end + self.bus_reply_wait
            self._bus_idle.clear()

    def _write(self, conn: _Conn, data: bytes) -> None:
        try:
            conn.tr.write(data)
        except OSError as exc:
            self._drop_conn(conn, f"发送错误: {exc}")
            raise McuDisconnected(f"下位机发送失败: {exc}") from exc

    def send(
        self, cmd: int, payload: bytes = b"", *, need_ack: bool = True, timeout: float | None = None
    ) -> Ack:
        """发送一帧；``timeout`` 为 None 时用 ``ack_timeout``。详见类文档。"""
        if not self.connected:
            raise McuDisconnected(f"下位机未连接 ({self.port})")
        if not self.supports(cmd):
            self._skipped_unsupported += 1
            return Ack(ok=True, result=0)
        return self._request(
            cmd,
            payload,
            need_ack=need_ack,
            timeout=self.ack_timeout if timeout is None else float(timeout),
            retries=self.ack_retries,
            fault_on_timeout=True,
        )

    def _request(
        self,
        cmd: int,
        payload: bytes | None,
        *,
        need_ack: bool,
        timeout: float,
        retries: int,
        fault_on_timeout: bool,
    ) -> Ack:
        t0 = time.monotonic()
        waiter: _Waiter | None = None
        with self._send_lock:
            self._bus_acquire()
            seq = self._alloc_seq()
            if payload is None:  # 心跳：时钟在这里取
                payload = P.pack_heartbeat(host_ticks())
            data = P.encode(cmd, payload, seq=seq)
            # "取当前连接"与"登记等待者"在同一个 _lock 临界区内，见 _drop_conn
            with self._lock:
                conn = self._conn
                if conn is None:
                    raise McuDisconnected(f"下位机未连接 ({self.port})")
                if need_ack:
                    waiter = _Waiter(seq, cmd)
                    self._waiters[seq] = waiter
                elif cmd not in (P.Cmd.HEARTBEAT, P.Cmd.EJECT):
                    self._unwaited.append(seq)
            self._bus_occupy(len(data), expect_reply=cmd != P.Cmd.EJECT)
            try:
                self._write(conn, data)
            except McuDisconnected:
                if waiter is not None:
                    with self._lock:
                        self._waiters.pop(seq, None)
                raise
            self._log_frame("tx", cmd, seq, payload)
        if waiter is None:
            return Ack(ok=True, result=0, seq=seq, elapsed_ms=(time.monotonic() - t0) * 1000)

        attempt = 0
        timed_out = False
        try:
            while True:
                if waiter.event.wait(timeout):
                    break
                if attempt >= retries:
                    timed_out = True
                    break
                attempt += 1
                log.warning(
                    "ACK 超时，重发同一 SEQ",
                    extra={"cmd": f"0x{cmd:02X}", "seq": seq, "attempt": attempt},
                )
                with self._send_lock:
                    self._bus_acquire()
                    self._bus_occupy(len(data), expect_reply=True)
                    self._write(conn, data)  # 失败直接抛 McuDisconnected
        finally:
            with self._lock:
                self._waiters.pop(seq, None)
        elapsed = (time.monotonic() - t0) * 1000
        if waiter.disconnected or (not timed_out and not waiter.event.is_set()):
            raise McuDisconnected(f"等待 ACK 期间链路断开 cmd=0x{cmd:02X} seq={seq}")
        if timed_out:
            with self._lock:
                self._ack_timeouts += 1
            log.warning(
                "ACK 超时，重发已达上限",
                extra={"cmd": f"0x{cmd:02X}", "seq": seq, "retries": attempt},
            )
            if fault_on_timeout:
                self._emit("fault", code="MCU_ACK_TIMEOUT", cmd=cmd, seq=seq, retries=attempt)
                self._drop_conn(conn, f"ACK 超时 cmd=0x{cmd:02X}")
            raise McuTimeout(f"下位机未应答 cmd=0x{cmd:02X} seq={seq}（重发 {attempt} 次）")
        if waiter.result != P.AckResult.OK:
            self._emit("nack", cmd=cmd, result=waiter.result, seq=seq)
            raise McuNack(waiter.result, cmd)
        return Ack(
            ok=True,
            result=waiter.result,
            data=waiter.data,
            seq=seq,
            elapsed_ms=elapsed,
            retries=attempt,
        )

    # ---- 时钟 ----
    def _sync_state(self) -> tuple[int | None, float | None, int]:
        """``(时钟差 u32 或 None, 波动 ms 或 None, 样本数)``；调用方须持有 ``_lock``。"""
        n = len(self._sync_deltas)
        if self._sync_ref is None or n == 0:
            return None, None, 0
        lo, hi = min(self._sync_deltas), max(self._sync_deltas)
        jitter = (hi - lo) / P.TICKS_PER_MS
        if n < _SYNC_MIN_SAMPLES:
            return None, jitter, n
        return (self._sync_ref + lo) & _M32, jitter, n

    def mcu_time(self, host_time_s: float | None = None) -> int | None:
        """主机时刻（``time.monotonic()`` 秒）换成下位机时钟（0.1 ms，u32）；未同步返回 None。"""
        with self._lock:
            offset, _, _ = self._sync_state()
        if offset is None:
            return None
        return (host_ticks(host_time_s) + offset) & _M32

    def send_eject(self, batch: list[EjectItem], *, prepare: EjectPrepare | None = None) -> None:
        """喷阀批：换算到下位机时钟，按 100 条拆帧，一次写出；不等 ACK。

        未连接计 ``eject_dropped_offline``；未完成时钟同步计 ``eject_dropped_nosync``。
        ``prepare`` 在等到总线空闲之后、写出之前调（见基类说明）。
        """
        if not batch:
            return
        with self._send_lock:
            self._bus_acquire()
            with self._lock:
                conn = self._conn
                offset, _, _ = self._sync_state()
            if conn is None:
                self.eject_dropped_offline += len(batch)
                return
            if offset is None:
                self.eject_dropped_nosync += len(batch)
                return
            if prepare is not None:
                batch = prepare(batch)
                if not batch:
                    return
            items = [
                (
                    (host_ticks(b.t_open) + offset) & _M32,
                    _ms_to_ticks(b.duration * 1000.0),
                    int(b.nozzle_first),
                    int(b.nozzle_last),
                )
                for b in batch
            ]
            frames = []
            for i in range(0, len(items), P.EJECT_MAX_ITEMS):
                chunk = items[i : i + P.EJECT_MAX_ITEMS]
                seq = self._alloc_seq()
                payload = P.pack_eject(chunk)
                frames.append(P.encode(P.Cmd.EJECT, payload, seq=seq))
                self._log_frame("tx", P.Cmd.EJECT, seq, payload)
            blob = b"".join(frames)
            self._bus_occupy(len(blob), expect_reply=False)
            try:
                self._write(conn, blob)
            except McuDisconnected:
                self.eject_dropped_offline += len(batch)
                return
            self.eject_frames_sent += len(frames)
            self.eject_items_sent += len(items)

    # ---- 状态 ----
    @property
    def status(self) -> McuStatus:
        now = time.monotonic()
        with self._lock:
            sp = self._last_status
            last_t = self._last_status_t
            alive = self._conn is not None and self._online and last_t is not None
            faults: list[str] = []
            if sp is not None:
                for c in sp.fault_codes():
                    if c in P.EventCode._value2member_map_:
                        faults.append(P.EVENT_TEXT[P.EventCode(c)])
            for txt in self._event_faults.values():
                if txt not in faults:
                    faults.append(txt)
            if self._hb_fault:
                faults.append("心跳超时")
            if self._hb_nack_result != P.AckResult.OK:
                text = P.ACK_RESULT_TEXT.get(self._hb_nack_result, f"result={self._hb_nack_result}")
                faults.append(f"心跳被拒绝: {text}")
            offset, jitter, _ = self._sync_state()
            return McuStatus(
                connected=alive,
                state=sp.state_text if (alive and sp is not None) else "unknown",
                last_heartbeat_ms=(now - last_t) * 1000 if (alive and last_t) else None,
                rtt_ms=self._rtt_ms,
                faults=faults,
                fault_codes=sp.fault_codes() if (alive and sp is not None) else [],
                queue_len=sp.queue_len if sp is not None else 0,
                pressure=None if (sp is None or sp.pressure == 0xFFFF) else sp.pressure,
                counters=sp.counters() if sp is not None else {},
                reconnects=self._reconnects,
                ack_timeouts=self._ack_timeouts,
                port=self.port,
                synced=alive and offset is not None,
                sync_jitter_ms=jitter,
                boot_id=self._boot_id,
            )

    def debug_counters(self) -> dict[str, Any]:
        """链路内部计数（排障用）；``backoff_s`` 为最近一次断开/打开失败后采用的退避秒数。"""
        with self._lock:
            return {
                "reconnects": self._reconnects,
                "ack_timeouts": self._ack_timeouts,
                "heartbeat_timeouts": self._heartbeat_timeouts,
                "heartbeat_nack_result": self._hb_nack_result,
                "backoff_s": self._backoff,
                "late_acks": self._late_acks,
                "bus_wait_expired": self._bus_wait_expired,
                "crc_errors": self._crc_errors,
                "hb_sent": self._hb_sent,
                "status_recv": self._status_recv,
                "boot_changes": self._boot_changes,
                "boot_id_drift": self._boot_id_drift,
                "eject_frames_sent": self.eject_frames_sent,
                "eject_items_sent": self.eject_items_sent,
                "eject_dropped_offline": self.eject_dropped_offline,
                "eject_dropped_nosync": self.eject_dropped_nosync,
                "skipped_unsupported": self._skipped_unsupported,
            }

    def debug_info(self) -> dict[str, Any]:
        with self._lock:
            offset, jitter, n = self._sync_state()
            frames = list(self._frame_log)
        raw = self._last_status_raw
        return {
            "kind": "serial",
            "port": self.port,
            "baudrate": self.baudrate,
            "profile": self.cfg.system.mcu_profile,
            "status_len": len(raw),
            "status_expect_len": 1 + _STATUS_SIZE,
            "status_hex": raw.hex(" ").upper(),
            "last_bad_frame_hex": self._last_bad_frame[:64].hex(" ").upper(),
            "sync": {
                "synced": offset is not None,
                "samples": n,
                "jitter_ms": None if jitter is None else round(jitter, 2),
                "offset_ticks": offset,
            },
            "link": self.debug_counters(),
            "frames": frames,
        }
