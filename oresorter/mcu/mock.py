"""Mock 下位机（协议 v0.2）。

- ``McuModel``：下位机内部状态模型——本地时钟、参数表、喷阀队列与执行规则、事件缓存、计数；
- ``MockMcuLink``：进程内实现 ``McuLink``，直接调用 ``McuModel``，可注入 ACK 超时、NACK、掉线。
  开发机与大部分测试用它；
- ``MockMcuServer`` + ``SocketTransport``：讲帧协议的回环服务端，带故障注入（丢 ACK、延迟 ACK、静默、
  CRC 错误、主动断线），**只用于测试** ``SerialMcuLink`` 的收发、重发、看门狗与时钟同步——
  产品里下位机只走串口。
"""

from __future__ import annotations

import contextlib
import random
import socket
import threading
import time
from collections import OrderedDict, deque
from typing import TYPE_CHECKING, Any

from oresorter.log import get_logger
from oresorter.mcu import protocol as P
from oresorter.mcu.link import (
    Ack,
    EjectItem,
    EjectPrepare,
    McuDisconnected,
    McuLink,
    McuNack,
    McuStatus,
    McuTimeout,
    Transport,
    TransportFactory,
)

if TYPE_CHECKING:
    from oresorter.config import AppConfig

log = get_logger(__name__)

_M32 = 0xFFFFFFFF
EVENT_BUFFER_SIZE = 16

FiredItem = tuple[int, int, int, int]
"""已执行的喷阀条目 ``(实际开阀时刻, 实际时长, nozzle_first, nozzle_last)``，下位机时钟 / 0.1 ms。"""


class McuModel:
    """下位机内部状态模型（协议无关），MockMcuLink 与 MockMcuServer 共用。

    时钟：``mcu_time = (monotonic − 上电时刻) × 10000 + clock_offset``（0.1 ms，u32 回绕）。
    ``clock_offset`` 让下位机时钟与主机时钟不同起点，用来验证时钟同步。
    """

    def __init__(
        self,
        queue_capacity: int = 1000,
        *,
        clock_offset: int = 0,
        watchdog_s: float | None = None,
    ):
        self.lock = threading.RLock()
        self.params: dict[int, int] = {pid: lo for pid, (lo, _hi) in P.PARAM_LIMITS.items()}
        self.params[P.ParamId.NOZZLE_COUNT] = 64
        self.params[P.ParamId.MAX_BLOW] = 2000
        self.state = P.McuState.STOPPED
        self.queue_capacity = queue_capacity
        self.clock_offset = int(clock_offset)
        self.watchdog_s = watchdog_s
        self._t_boot = time.monotonic()
        self.boot_id = random.randint(1, 0xFFFF)
        self.eject_queue: deque[FiredItem] = deque()
        self.fired: list[FiredItem] = []
        self.eject_rx = 0
        self.eject_done = 0
        self.eject_partial = 0
        self.eject_late = 0
        self.eject_dropped = 0
        self.faults = 0
        self.events: deque[P.EventPayload] = deque(maxlen=EVENT_BUFFER_SIZE)
        self.valve_tests: list[tuple[str, tuple[int, ...]]] = []
        self.clean_count = 0
        self.pressure = 0xFFFF
        """STATUS 里报的气压（0.1 kPa）；0xFFFF = 没有读数。"""
        self.power_off_delay: int | None = None
        """收到过的关机通知里的延时（秒）；没收到过为 None。"""
        self.reset_link_count = 0
        self.last_host_time = 0
        self._last_rx: float | None = None

    # ---- 时钟 ----
    def ticks_at(self, host_time_s: float) -> int:
        """主机时刻（``time.monotonic()`` 秒）对应的下位机时钟。"""
        return (
            int((host_time_s - self._t_boot) * 1000 * P.TICKS_PER_MS) + self.clock_offset
        ) & _M32

    def mcu_time(self) -> int:
        return self.ticks_at(time.monotonic())

    def reboot(self) -> None:
        """模拟下位机复位：时钟归零、boot_id 变化、队列与事件清空、回到停止状态。"""
        with self.lock:
            self._t_boot = time.monotonic()
            self.clock_offset = 0
            old = self.boot_id
            while self.boot_id == old:
                self.boot_id = random.randint(1, 0xFFFF)
            self.state = P.McuState.STOPPED
            self.eject_queue.clear()
            self.events.clear()
            self.faults = 0

    def push_event(self, code: int, level: int, detail: int = 0) -> None:
        """记一条事件（缓存满了丢最旧的）；level=2 同时置故障位。"""
        with self.lock:
            self.events.append(P.EventPayload(int(code), int(level), int(detail), self.mcu_time()))
            if level >= 2 and 0 <= int(code) < 32:
                self.faults |= 1 << int(code)

    # ---- 指令处理：返回 (result, data) ----
    def handle(self, cmd: int, payload: bytes) -> tuple[int, bytes]:
        with self.lock:
            now = time.monotonic()
            self._check_watchdog(now)
            self._last_rx = now
            try:
                return self._handle(cmd, payload)
            except (P.ProtocolError, P.struct.error):
                return P.AckResult.UNKNOWN_CMD, b""

    def _check_watchdog(self, now: float) -> None:
        if (
            self.watchdog_s is not None
            and self._last_rx is not None
            and now - self._last_rx > self.watchdog_s
            and self.state in (P.McuState.RUNNING, P.McuState.PAUSED, P.McuState.VALVE_TEST)
        ):
            self.state = P.McuState.FAULT
            self.eject_queue.clear()
            self.push_event(P.EventCode.HEARTBEAT_LOST_STOPPED, 2)

    def _nozzles(self) -> int:
        return self.params[P.ParamId.NOZZLE_COUNT]

    def _handle(self, cmd: int, payload: bytes) -> tuple[int, bytes]:
        res = P.AckResult
        if cmd == P.Cmd.HEARTBEAT:
            rx = self.mcu_time()
            if len(payload) >= 4:
                self.last_host_time = int.from_bytes(payload[:4], "little")
            return res.OK, self.status_payload(rx).pack()
        if cmd == P.Cmd.RUN:
            if self.state == P.McuState.FAULT:
                return res.BAD_STATE, b""
            self.state = P.McuState.RUNNING
            self.eject_rx = self.eject_done = self.eject_partial = 0
            self.eject_late = self.eject_dropped = 0
            return res.OK, b""
        if cmd == P.Cmd.PAUSE:
            if self.state not in (P.McuState.RUNNING, P.McuState.PAUSED):
                return res.BAD_STATE, b""
            self.state = P.McuState.PAUSED
            self.eject_queue.clear()
            return res.OK, b""
        if cmd == P.Cmd.STOP:
            self.state = P.McuState.STOPPED
            self.eject_queue.clear()
            self.faults &= ~(1 << int(P.EventCode.HEARTBEAT_LOST_STOPPED))
            return res.OK, b""
        if cmd == P.Cmd.POWER_OFF:
            lo, hi = P.POWER_OFF_DELAY_RANGE
            if len(payload) != 1 or not lo <= payload[0] <= hi:
                return res.OUT_OF_RANGE, b""
            self.power_off_delay = payload[0]
            self.faults &= ~(1 << int(P.EventCode.SHUTDOWN_REQUEST))
            return res.OK, b""
        if cmd == P.Cmd.SET_PARAM:
            params = P.unpack_set_param(payload)
            if P.check_param_range(params):
                return res.OUT_OF_RANGE, b""
            self.params.update(params)
            return res.OK, b""
        if cmd == P.Cmd.GET_PARAM:
            ids = P.unpack_get_param(payload)
            if any(i not in self.params for i in ids):
                return res.OUT_OF_RANGE, b""
            return res.OK, P.pack_param_values({i: self.params[i] for i in ids})
        if cmd == P.Cmd.VALVE_TEST_SINGLE:
            if self.state == P.McuState.RUNNING:
                return res.BAD_STATE, b""
            hole, duration = P.struct.unpack("<HH", payload[:4])
            if not (1 <= hole <= self._nozzles()):
                return res.OUT_OF_RANGE, b""
            if not (1 <= duration <= self.params[P.ParamId.MAX_BLOW]):
                return res.OUT_OF_RANGE, b""
            self.valve_tests.append(("single", (hole, duration)))
            self.fired.append((self.mcu_time(), duration, hole, hole))
            return res.OK, b""
        if cmd == P.Cmd.VALVE_TEST_CYCLE:
            if self.state == P.McuState.RUNNING:
                return res.BAD_STATE, b""
            frm, to, interval, duration = P.struct.unpack("<HHHH", payload[:8])
            if not (1 <= frm <= to <= self._nozzles()):
                return res.OUT_OF_RANGE, b""
            if not (1 <= duration <= self.params[P.ParamId.MAX_BLOW]):
                return res.OUT_OF_RANGE, b""
            self.state = P.McuState.VALVE_TEST
            self.valve_tests.append(("cycle", (frm, to, interval, duration)))
            return res.OK, b""
        if cmd == P.Cmd.VALVE_TEST_STOP:
            if self.state == P.McuState.VALVE_TEST:
                self.state = P.McuState.STOPPED
            self.valve_tests.append(("stop", ()))
            return res.OK, b""
        if cmd == P.Cmd.VALVE_RESET:
            self.valve_tests.append(("reset", ()))
            return res.OK, b""
        if cmd == P.Cmd.CLEAN_NOW:
            self.clean_count += 1
            return res.OK, b""
        if cmd == P.Cmd.EJECT:
            self._on_eject(P.unpack_eject(payload))
            return res.OK, b""
        if cmd == P.Cmd.READ_EVENTS:
            events = list(self.events)
            self.events.clear()
            return res.OK, P.pack_events(events)
        if cmd == P.Cmd.RESET_LINK:
            self.eject_queue.clear()
            self.events.clear()
            self.reset_link_count += 1
            return res.OK, b""
        return res.UNKNOWN_CMD, b""

    def _on_eject(self, items: list[tuple[int, int, int, int]]) -> None:
        """EJECT 执行规则（docs/04 v0.2 §6.2）。"""
        now = self.mcu_time()
        max_blow = self.params[P.ParamId.MAX_BLOW]
        n = self._nozzles()
        for t_open, duration, nf, nl in items:
            self.eject_rx += 1
            if self.state != P.McuState.RUNNING:
                self.eject_dropped += 1
                continue
            if not (1 <= nf <= nl <= n) or not (1 <= duration <= max_blow):
                self.eject_dropped += 1
                continue
            t_close = (t_open + duration) & _M32
            if P.ticks_diff(t_close, now) <= 0:
                self.eject_late += 1
                continue
            lead = P.ticks_diff(t_open, now)
            if lead <= 0:  # 开阀时刻已过、关阀时刻未到：立即开阀，吹剩下的一段
                self.eject_partial += 1
                self.fired.append((now, P.ticks_diff(t_close, now), nf, nl))
                continue
            if lead > P.EJECT_HORIZON_TICKS:
                self.eject_dropped += 1
                continue
            if len(self.eject_queue) >= self.queue_capacity:
                self.eject_dropped += 1
                self.push_event(P.EventCode.EJECT_QUEUE_OVERFLOW, 1)
                continue
            self.eject_queue.append((t_open, duration, nf, nl))
        self.settle()

    def settle(self) -> None:
        """把关阀时刻已过的排队条目标记为已执行。"""
        with self.lock:
            now = self.mcu_time()
            keep: deque[FiredItem] = deque()
            for it in self.eject_queue:
                if P.ticks_diff((it[0] + it[1]) & _M32, now) <= 0:
                    self.eject_done += 1
                    self.fired.append(it)
                else:
                    keep.append(it)
            self.eject_queue = keep

    def status_payload(self, mcu_time_rx: int | None = None) -> P.StatusPayload:
        with self.lock:
            self.settle()
            return P.StatusPayload(
                state=int(self.state),
                boot_id=self.boot_id,
                mcu_time_rx=self.mcu_time() if mcu_time_rx is None else mcu_time_rx,
                host_time_echo=self.last_host_time,
                faults=self.faults,
                queue_len=len(self.eject_queue),
                pressure=self.pressure,
                events_pending=len(self.events),
                eject_rx=self.eject_rx,
                eject_done=self.eject_done,
                eject_partial=self.eject_partial,
                eject_late=self.eject_late,
                eject_dropped=self.eject_dropped,
            )


class MockMcuLink(McuLink):
    """进程内 Mock 链路：``send`` 直接调用 ``McuModel.handle``，没有传输层。"""

    def __init__(self, cfg: AppConfig):
        super().__init__(cfg)
        self.model = McuModel()
        self._connected = False
        self._lock = threading.RLock()
        self._seq = 0
        self._last_hb: float | None = None
        self._rtt_ms: float | None = None
        self._reconnects = 0
        self._ack_timeouts = 0
        self.eject_dropped_offline = 0
        self.eject_items_sent = 0
        self.sent_log: deque[tuple[int, bytes]] = deque(maxlen=1000)
        self._frame_log: deque[dict[str, Any]] = deque(maxlen=200)
        # 故障注入
        self.fail_acks_remaining = 0
        self.nack_next: int | None = None
        self.latency_s = 0.0

    # ---- 连接 ----
    def connect(self) -> None:
        with self._lock:
            if self._connected:
                return
            self._connected = True
            self._reconnects += 1 if self._seq else 0
        self._emit("connected")

    def close(self) -> None:
        with self._lock:
            self._connected = False
        self._emit("disconnected")

    @property
    def connected(self) -> bool:
        return self._connected

    def set_offline(self, offline: bool) -> None:
        """模拟掉线/恢复。"""
        if offline:
            self.close()
        else:
            self.connect()

    # ---- 收发 ----
    def _log_frame(self, cmd: int, seq: int, payload: bytes) -> None:
        if cmd == P.Cmd.HEARTBEAT:
            return
        try:
            name = P.Cmd(cmd).name
        except ValueError:
            name = f"0x{cmd:02X}"
        self._frame_log.append(
            {
                "t": round(time.time(), 3),
                "dir": "tx",
                "cmd": name,
                "seq": seq,
                "len": len(payload),
                "hex": payload[:48].hex(" ").upper() + (" …" if len(payload) > 48 else ""),
            }
        )

    def send(
        self, cmd: int, payload: bytes = b"", *, need_ack: bool = True, timeout: float | None = None
    ) -> Ack:
        if not self._connected:
            raise McuDisconnected("Mock 下位机未连接")
        if not self.supports(cmd):
            return Ack(ok=True, result=0)
        with self._lock:
            self._seq = (self._seq + 1) & 0xFFFF
            seq = self._seq
            self.sent_log.append((cmd, payload))
            self._log_frame(cmd, seq, payload)
            if need_ack and self.fail_acks_remaining > 0:
                self.fail_acks_remaining -= 1
                self._ack_timeouts += 1
                raise McuTimeout(f"Mock 下位机未应答 cmd=0x{cmd:02X}（注入故障）")
            if need_ack and self.nack_next is not None:
                result, self.nack_next = self.nack_next, None
                self._emit("nack", cmd=cmd, result=result)
                raise McuNack(result, cmd)
        if self.latency_s > 0:
            time.sleep(self.latency_s)
        t0 = time.monotonic()
        result, data = self.model.handle(cmd, payload)
        elapsed = (time.monotonic() - t0) * 1000
        if not need_ack:
            return Ack(ok=True, result=0, seq=seq, elapsed_ms=elapsed)
        if cmd == P.Cmd.HEARTBEAT and result == P.AckResult.OK:
            self._last_hb = time.monotonic()
            self._rtt_ms = elapsed
        if result != P.AckResult.OK:
            self._emit("nack", cmd=cmd, result=result)
            raise McuNack(result, cmd)
        return Ack(ok=True, result=result, data=data, seq=seq, elapsed_ms=elapsed)

    def mcu_time(self, host_time_s: float | None = None) -> int | None:
        return self.model.ticks_at(time.monotonic() if host_time_s is None else host_time_s)

    def send_eject(self, batch: list[EjectItem], *, prepare: EjectPrepare | None = None) -> None:
        if not batch:
            return
        if not self._connected:
            self.eject_dropped_offline += len(batch)
            return
        if prepare is not None:
            batch = prepare(batch)
            if not batch:
                return
        items = [
            (
                self.model.ticks_at(b.t_open),
                max(1, min(0xFFFF, round(b.duration * 1000 * P.TICKS_PER_MS))),
                int(b.nozzle_first),
                int(b.nozzle_last),
            )
            for b in batch
        ]
        for i in range(0, len(items), P.EJECT_MAX_ITEMS):
            self.send(P.Cmd.EJECT, P.pack_eject(items[i : i + P.EJECT_MAX_ITEMS]), need_ack=False)
        self.eject_items_sent += len(items)

    # ---- 状态 ----
    @property
    def status(self) -> McuStatus:
        sp = self.model.status_payload()
        hb_ms = (time.monotonic() - self._last_hb) * 1000 if self._last_hb is not None else None
        return McuStatus(
            connected=self._connected,
            state=sp.state_text if self._connected else "unknown",
            last_heartbeat_ms=hb_ms,
            rtt_ms=self._rtt_ms,
            faults=[
                P.EVENT_TEXT.get(P.EventCode(c), f"0x{c:04X}")
                for c in sp.fault_codes()
                if c in P.EventCode._value2member_map_
            ],
            fault_codes=sp.fault_codes() if self._connected else [],
            queue_len=sp.queue_len,
            pressure=None if sp.pressure == 0xFFFF else sp.pressure,
            counters=sp.counters(),
            reconnects=self._reconnects,
            ack_timeouts=self._ack_timeouts,
            port="mock",
            synced=self._connected,
            sync_jitter_ms=0.0 if self._connected else None,
            boot_id=sp.boot_id,
        )

    def debug_info(self) -> dict[str, Any]:
        with self._lock:
            frames = list(self._frame_log)
        raw = bytes([0]) + self.model.status_payload().pack()
        return {
            "kind": "mock",
            "port": "mock",
            "baudrate": None,
            "profile": self.cfg.system.mcu_profile,
            "status_len": len(raw),
            "status_expect_len": len(raw),
            "status_hex": raw.hex(" ").upper(),
            "sync": {
                "synced": self._connected,
                "samples": 0,
                "jitter_ms": 0.0,
                "offset_ticks": None,
            },
            "link": {
                "reconnects": self._reconnects,
                "ack_timeouts": self._ack_timeouts,
                "eject_items_sent": self.eject_items_sent,
                "eject_dropped_offline": self.eject_dropped_offline,
            },
            "frames": frames,
        }

    # ---- 测试辅助 ----
    def inject_ack_timeouts(self, n: int) -> None:
        with self._lock:
            self.fail_acks_remaining = int(n)

    def inject_nack(self, result: int) -> None:
        with self._lock:
            self.nack_next = int(result)

    def inject_fault(self, code: int, active: bool = True) -> None:
        with self.model.lock:
            if active:
                self.model.faults |= 1 << int(code)
            else:
                self.model.faults &= ~(1 << int(code))
        self._emit("fault", code=int(code), active=active)

    def debug_state(self) -> dict[str, Any]:
        m = self.model
        sp = m.status_payload()
        return {
            "state": P.MCU_STATE_TEXT[m.state],
            "params": dict(m.params),
            "mcu_time": sp.mcu_time_rx,
            "queue_len": len(m.eject_queue),
            "fired": len(m.fired),
            "counters": sp.counters(),
        }


# --------------------------------------------------------------------------------------
# 回环 Mock 下位机（讲帧协议，仅测试用）
# --------------------------------------------------------------------------------------

_ACK_CACHE_SIZE = 64
_SERVER_RECV_CHUNK = 65536
_SERVER_SOCK_TIMEOUT = 0.5
_SERVER_JOIN_S = 2.0


class _ClientConn:
    """一条客户端连接：socket、帧解析器、最近 64 个 (seq → ACK 字节) 幂等缓存。"""

    def __init__(self, sock: socket.socket, addr: tuple[Any, ...], index: int):
        self.sock = sock
        self.addr = addr
        self.index = index
        self.parser = P.FrameParser()
        self.ack_cache: OrderedDict[int, bytes] = OrderedDict()
        self.send_lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.closed = False

    def remember_ack(self, seq: int, ack: bytes) -> None:
        self.ack_cache[seq] = ack
        while len(self.ack_cache) > _ACK_CACHE_SIZE:
            self.ack_cache.popitem(last=False)

    def close(self) -> None:
        self.closed = True
        with contextlib.suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            self.sock.close()


class SocketTransport(Transport):
    """连到 ``MockMcuServer`` 的回环传输（仅测试用）。"""

    def __init__(self, host: str, port: int, connect_timeout: float = 1.0):
        self.name = f"{host}:{port}"
        self._sock = socket.create_connection((host, port), timeout=connect_timeout)
        with contextlib.suppress(OSError):
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._closed = False

    def read(self, timeout: float) -> bytes | None:
        self._sock.settimeout(timeout)
        try:
            data = self._sock.recv(65536)
        except TimeoutError:
            return None
        if not data:
            raise OSError("对端关闭连接")
        return data

    def write(self, data: bytes) -> None:
        self._sock.sendall(data)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            self._sock.close()


class MockMcuServer:
    """讲 docs/04 v0.2 帧协议的回环 Mock 下位机（threading）。

    - 每个连接一个线程：``FrameParser.feed`` → 对每帧：SEQ 在最近 64 个已处理缓存里 → 只重发缓存的 ACK
      （幂等，不重复执行）；否则 ``model.handle`` → ``encode_ack``（HEARTBEAT 的应答即 STATUS 0x81，
      data = StatusPayload）。EJECT 与广播地址（0xFF）不回 ACK。
    - 不主动上报：事件记在 ``model.events`` 里，等主机 READ_EVENTS 来取（``send_event`` 即记一条）。
    - 故障注入（线程安全）：``drop_acks(n)``、``ack_delay_s``、``silent``、``corrupt_next_ack()``、
      ``disconnect_clients()``、``send_event(code, level, detail)``、``heartbeat_result``（≠0 时
      HEARTBEAT 只回 1 字节 result，不带 StatusPayload，用于测心跳看门狗对拒绝应答的容忍）。

    注意：``drop_acks`` **不作用于 HEARTBEAT**（否则后台心跳会不确定地消耗计数，测试无法断言重发次数）；
    心跳丢失请用 ``silent``。``silent`` 期间指令仍被执行，只是不回应。
    """

    def __init__(
        self,
        model: McuModel | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ):
        self.model = model if model is not None else McuModel()
        self.host = host
        self._port_requested = int(port)
        self.port = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._srv_sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._clients: dict[int, _ClientConn] = {}
        self._client_index = 0
        self.received: deque[tuple[int, int, bytes]] = deque(maxlen=1000)
        self.duplicate_frames = 0
        self.accepted_total = 0
        # 故障注入
        self._drop_acks_remaining = 0
        self.ack_delay_s = 0.0
        self.silent = False
        self.heartbeat_result = int(P.AckResult.OK)
        self._corrupt_next_ack = False

    # ---- 生命周期 ----
    def start(self) -> None:
        """绑定端口并启动 accept 线程。``port`` 属性为实际绑定端口。"""
        if self._srv_sock is not None:
            return
        self._stop.clear()
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self._port_requested))
        srv.listen(8)
        srv.settimeout(_SERVER_SOCK_TIMEOUT)
        self._srv_sock = srv
        self.port = srv.getsockname()[1]
        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="mock-mcu-accept", daemon=True
        )
        self._accept_thread.start()
        log.info("Mock 下位机回环服务启动", extra={"host": self.host, "port": self.port})

    def stop(self) -> None:
        """关闭监听、断开所有客户端并 join 全部线程（各 ≤ 2 s）。可重复调用。"""
        self._stop.set()
        srv, self._srv_sock = self._srv_sock, None
        if srv is not None:
            with contextlib.suppress(OSError):
                srv.close()
        clients = self.disconnect_clients()
        threads = [t for t in (self._accept_thread,) if t is not None]
        threads += [c.thread for c in clients if c.thread is not None]
        self._accept_thread = None
        for t in threads:
            t.join(_SERVER_JOIN_S)
            if t.is_alive():
                log.error("Mock 下位机线程未能在时限内退出", extra={"thread_name": t.name})
        if srv is not None:
            log.info("Mock 下位机回环服务已停止", extra={"port": self.port})

    def transport_factory(self) -> TransportFactory:
        """给 ``SerialMcuLink(transport_factory=...)`` 用：每次调用连一条到本服务的回环。"""
        return lambda: SocketTransport(self.host, self.port)

    @property
    def clients(self) -> int:
        """当前连接数。"""
        with self._lock:
            return len(self._clients)

    def recent(self, cmd: int | None = None) -> list[tuple[int, int, bytes]]:
        """``received`` 的线程安全快照，可按指令码过滤。"""
        with self._lock:
            items = list(self.received)
        return items if cmd is None else [r for r in items if r[0] == cmd]

    # ---- 故障注入 ----
    def drop_acks(self, n: int) -> None:
        """接下来 n 个需 ACK 的帧（HEARTBEAT 除外）不回应但仍执行，用于测重发与幂等。"""
        with self._lock:
            self._drop_acks_remaining = int(n)

    def corrupt_next_ack(self) -> None:
        """下一帧 ACK 的 CRC 故意写错（客户端应丢弃并重发）。"""
        with self._lock:
            self._corrupt_next_ack = True

    def disconnect_clients(self) -> list[_ClientConn]:
        """服务器主动断开所有客户端连接；返回被断开的连接对象（供 stop 时 join 线程）。"""
        with self._lock:
            clients = list(self._clients.values())
        for c in clients:
            c.close()
        return clients

    def send_event(self, code: int, level: int, detail: int = 0) -> None:
        """记一条事件，等主机 READ_EVENTS 来取。"""
        self.model.push_event(code, level, detail)

    # ---- 内部 ----

    def _accept_loop(self) -> None:
        srv = self._srv_sock
        while not self._stop.is_set() and srv is not None:
            try:
                sock, addr = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            sock.settimeout(_SERVER_SOCK_TIMEOUT)
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._lock:
                self._client_index += 1
                idx = self._client_index
                client = _ClientConn(sock, addr, idx)
                self._clients[idx] = client
                self.accepted_total += 1
            client.thread = threading.Thread(
                target=self._serve_client,
                args=(client,),
                name=f"mock-mcu-client-{idx}",
                daemon=True,
            )
            client.thread.start()
            log.info("Mock 下位机：客户端接入", extra={"client": idx, "peer": str(addr)})

    def _serve_client(self, c: _ClientConn) -> None:
        try:
            while not self._stop.is_set() and not c.closed:
                try:
                    data = c.sock.recv(_SERVER_RECV_CHUNK)
                except TimeoutError:
                    continue
                except OSError:
                    break
                if not data:
                    break
                for frame in c.parser.feed(data):
                    self._handle_frame(c, frame)
        finally:
            c.close()
            with self._lock:
                self._clients.pop(c.index, None)
            log.info("Mock 下位机：客户端断开", extra={"client": c.index})

    def _handle_frame(self, c: _ClientConn, fr: P.McuFrame) -> None:
        with self._lock:
            self.received.append((fr.cmd, fr.seq, fr.payload))
        if fr.cmd == P.Cmd.EJECT or fr.is_broadcast:
            self.model.handle(fr.cmd, fr.payload)  # 不回 ACK
            return
        ack = c.ack_cache.get(fr.seq)
        if ack is None:
            result, data = self.model.handle(fr.cmd, fr.payload)
            with self._lock:
                hb_result = self.heartbeat_result
            if fr.cmd == P.Cmd.HEARTBEAT and hb_result != P.AckResult.OK:
                result, data = hb_result, b""  # 注入：心跳只回 result 字节
            ack = P.encode_ack(fr, result, data)
            c.remember_ack(fr.seq, ack)
        else:
            with self._lock:
                self.duplicate_frames += 1
        with self._lock:
            if self.silent:
                return
            if self._drop_acks_remaining > 0 and fr.cmd != P.Cmd.HEARTBEAT:
                self._drop_acks_remaining -= 1
                return
            corrupt, self._corrupt_next_ack = self._corrupt_next_ack, False
            delay = self.ack_delay_s
        if delay > 0 and self._stop.wait(delay):
            return
        if corrupt:
            ack = ack[:-2] + bytes([ack[-2] ^ 0xFF, ack[-1]])
        self._send_to(c, ack)

    def _send_to(self, c: _ClientConn, data: bytes) -> bool:
        with c.send_lock:
            try:
                c.sock.sendall(data)
                return True
            except OSError:
                return False
