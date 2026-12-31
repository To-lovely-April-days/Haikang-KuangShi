"""整机主控板链路：主控板一方的 16 字节定长帧（docs/07 v2.0，对应对方的最终协议表 KY_AImain261229）。

总控（``fleet.role = master``）通过 USB 转 RS422 串口接主控板，115200 bps。主控板管振动器（供料）、
继电器（物料灯、软关机、清灰、阀电源、两路备用灯光、振动器电源）和气压开关。

帧格式（主机 → 主控板、主控板 → 主机相同）::

    A5 5A | 站号 00 00 | 命令地址(2) | 命令序号(1) | A1 A2 A3 A4 A5 | CRC(2) | FF FF

- CRC-16/XMODEM（多项式 0x1021，初值 0），算前 12 个字节，高字节在前。
- 命令序号每发一帧加 1（0xFF 之后回到 0x00）；主控板把收到的帧原样发回，读气压时把 A4 改成
  关机开关的状态、A5 改成气压检测结果。

``MainboardLink`` 对上层保持 ``McuLink`` 的接口：``runtime.machine`` 仍然用 ``set_params`` 开关喷阀
气源、给料、清灰、灯光，用 ``power_off`` 通知断电；这里把它们翻译成继电器位和振动器指令。上层
不知道也不需要知道线上是哪种帧。
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from oresorter.config import AppConfig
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
    SerialTransport,
    Transport,
    TransportFactory,
)

log = get_logger(__name__)

# --------------------------------------------------------------------------------------
# 帧
# --------------------------------------------------------------------------------------

FRAME_LEN = 16
HEAD = b"\xa5\x5a"
TAIL = b"\xff\xff"
STATION = b"\x00\x00"
"""站号：只有一块主控板，固定 00 00。"""
CRC_SPAN = 12
"""CRC 算前 12 个字节：帧头 2 + 站号 2 + 命令地址 2 + 命令序号 1 + 数据 5。"""
SEQ_START = 0x41

ADDR_PRESSURE = 0x0001
ADDR_VIBRATOR = 0x0002
ADDR_LIGHT = 0x0003
"""恒流板灯光亮度。主控板一方说明暂不使用（灯光走继电器的物料灯），这里不发。"""
ADDR_RELAY = 0x0004

VIBRATOR_CHANNELS = 12
VIBRATOR_LEVEL_MAX = 100

RELAY_FEEDER = 0x01  # bit0 振动器电源
RELAY_SPARE_LIGHT_2 = 0x02  # bit1 备用灯光 2
RELAY_SPARE_LIGHT_1 = 0x04  # bit2 备用灯光 1
RELAY_VALVE = 0x08  # bit3 阀电源
RELAY_CLEAN = 0x10  # bit4 清灰
RELAY_POWER_OFF = 0x20  # bit5 软关机
RELAY_LIGHT = 0x40  # bit6 物料灯开关

RELAY_BY_PARAM: dict[int, int] = {
    int(P.ParamId.VALVE_SUPPLY_ON): RELAY_VALVE,
    int(P.ParamId.FEEDER_ON): RELAY_FEEDER,
    int(P.ParamId.CLEAN_ON): RELAY_CLEAN,
    int(P.ParamId.LIGHT_ON): RELAY_LIGHT,
}
"""上层的开关量参数号 → 继电器位。"""
RELAY_SAFE_OFF = RELAY_FEEDER | RELAY_CLEAN
"""主控板 1 秒收不到指令会自己关掉的两路；这边判断断线时也把它们记成关，等上层重新下发。"""
VIBRATOR_BY_PARAM: dict[int, int] = {int(pid): i + 1 for i, pid in enumerate(P.FEED_SPEED_IDS)}
"""上层的给料量参数号 → 振动器通道号（1 起）。"""

_ADDR_TEXT = {
    ADDR_PRESSURE: "读气压",
    ADDR_VIBRATOR: "振动器",
    ADDR_LIGHT: "灯光",
    ADDR_RELAY: "继电器",
}
_FRAME_LOG_SIZE = 200
_THREAD_JOIN_S = 2.0


def crc16_xmodem(data: bytes) -> int:
    """CRC-16/XMODEM：多项式 0x1021，初值 0，不反转，不异或。"""
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


@dataclass(frozen=True, slots=True)
class MbFrame:
    """一帧的内容：命令地址、命令序号、5 个数据字节。"""

    addr: int
    seq: int
    data: bytes

    def encode(self) -> bytes:
        return encode_frame(self.addr, self.seq, self.data)


def encode_frame(addr: int, seq: int, data: bytes) -> bytes:
    if len(data) != 5:
        raise P.ProtocolError(f"数据必须是 5 个字节，现在是 {len(data)} 个")
    if not 0 <= addr <= 0xFFFF or not 0 <= seq <= 0xFF:
        raise P.ProtocolError(f"命令地址 {addr} 或命令序号 {seq} 超出范围")
    body = HEAD + STATION + addr.to_bytes(2, "big") + bytes([seq]) + bytes(data)
    return body + crc16_xmodem(body).to_bytes(2, "big") + TAIL


def decode_frame(raw: bytes) -> MbFrame:
    """解一帧（正好 16 字节）；帧头、帧尾、CRC 不对抛 ``ProtocolError``。"""
    if len(raw) != FRAME_LEN:
        raise P.ProtocolError(f"帧长 {len(raw)} 不是 {FRAME_LEN}")
    if raw[:2] != HEAD or raw[-2:] != TAIL:
        raise P.ProtocolError("帧头或帧尾不对")
    if crc16_xmodem(raw[:CRC_SPAN]) != int.from_bytes(raw[12:14], "big"):
        raise P.ProtocolError("CRC 不对")
    return MbFrame(int.from_bytes(raw[4:6], "big"), raw[6], bytes(raw[7:12]))


def relay_data(bits: int, power_off_delay_s: int = 0) -> bytes:
    """继电器指令的数据：A1 = 7 路继电器，A2 = 软关机后延时多少秒断电。"""
    return bytes([bits & 0x7F, power_off_delay_s & 0xFF, 0, 0, 0])


def vibrator_data(channel: int, level: int) -> bytes:
    """振动器指令的数据：A1A2 = 通道号（1 起），A3A4 = 给料量 0~100。"""
    return channel.to_bytes(2, "big") + level.to_bytes(2, "big") + b"\x00"


PRESSURE_DATA = bytes([0, 0, 0, 0, 1])


class MbParser:
    """把串口字节流切成帧。帧是定长的：找到 ``A5 5A`` 就取 16 个字节检查，不对就往后挪一个字节重找。"""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.bad_frames = 0
        self.last_bad = b""

    def feed(self, chunk: bytes) -> list[MbFrame]:
        self._buf += chunk
        out: list[MbFrame] = []
        while True:
            i = self._buf.find(HEAD)
            if i < 0:
                # 留最后一个字节：它可能是下一帧帧头的前一半
                del self._buf[: max(0, len(self._buf) - 1)]
                return out
            if i:
                del self._buf[:i]
            if len(self._buf) < FRAME_LEN:
                return out
            raw = bytes(self._buf[:FRAME_LEN])
            try:
                out.append(decode_frame(raw))
                del self._buf[:FRAME_LEN]
            except P.ProtocolError:
                self.bad_frames += 1
                self.last_bad = raw
                del self._buf[:1]

    def reset(self) -> None:
        self._buf.clear()


# --------------------------------------------------------------------------------------
# 链路
# --------------------------------------------------------------------------------------


@dataclass
class _Job:
    """一次 ``set_params`` / ``power_off``：要发哪几帧，发完（或失败）后叫醒调用方。"""

    items: list[tuple[str, int]]
    done: threading.Event = field(default_factory=threading.Event)
    error: Exception | None = None
    retries: int = 0
    t0: float = field(default_factory=time.monotonic)


class MainboardLink(McuLink):
    """主控板串口链路。

    只有一个线程（``mainboard-io``）碰串口，一问一答：发一帧，等主控板把它发回来，再发下一帧。

    - 每 ``poll_interval``（0.1 s）读一次气压。主控板 1 秒收不到指令会关掉清灰和供料，所以这也是
      保活。
    - 每 ``refresh_interval``（1 s）把继电器和各路给料量重发一遍（摊到各个周期里，一次一两帧）：
      主控板断电重启后设置会丢，重发能在 1 秒左右恢复。
    - 一帧等 ``reply_timeout``（主控板承诺 20 ms 内应答，这里留出 USB 转串口的缓冲时间）；没等到
      就用**新的命令序号**重发，最多 ``retries`` 次。
    - 超过 ``offline_timeout`` 没收到任何正确的应答：判断线，发 ``disconnected`` 事件，并把给料、
      清灰两路记成关——主控板那边 1 秒后也会自己关掉。恢复通讯后发 ``connected`` 事件，这两路
      保持关，由 ``runtime.machine`` 按流程重新下发，不会自己恢复成断线前的样子。
    - 气压是开关量（0 不足 / 1 正常）。连续 ``pressure_low_count`` 次读到不足才报气压不足，连续
      ``pressure_ok_count`` 次读到正常才消除，免得在门槛附近来回跳。
    - 设备上的关机开关在读气压的应答里（A4：0 没按 / 1 按下了）。开关是自复位的，松手就回 0，
      所以不能要求太多次：连续 ``shutdown_key_count``（2）次读到按下就算关机请求（故障码
      ``SHUTDOWN_REQUEST``，由 ``runtime.machine`` 走关机流程），之后一直保持。并且之前必须读到过
      "没按"：万一上电时 A4 就是 1（开关卡住或接线有误），不关机，否则每次上电都会马上又关掉。

    软关机发出去之后不再重发继电器指令（每重发一次主控板可能重新开始计时），只继续读气压。
    """

    auto_push_params = True
    """（重）连上后自己把给料量按配置全量下发；``AppContext`` 看到这个标记就不再重复发。"""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        port: str | None = None,
        baudrate: int | None = None,
        transport_factory: TransportFactory | None = None,
        poll_interval: float = 0.1,
        refresh_interval: float = 1.0,
        reply_timeout: float = 0.06,
        retries: int = 2,
        offline_timeout: float = 0.5,
        backoff_min: float = 0.5,
        backoff_max: float = 5.0,
        pressure_low_count: int = 3,
        pressure_ok_count: int = 10,
        shutdown_key_count: int = 2,
    ):
        super().__init__(cfg)
        self.port = port or cfg.system.mcu_serial_port
        self.baudrate = int(baudrate or cfg.system.mcu_baudrate)
        self._transport_factory: TransportFactory = transport_factory or (
            lambda: SerialTransport(self.port, self.baudrate)
        )
        self.poll_interval = float(poll_interval)
        self.refresh_interval = float(refresh_interval)
        self.reply_timeout = float(reply_timeout)
        self.retries = int(retries)
        self.offline_timeout = float(offline_timeout)
        self.backoff_min = float(backoff_min)
        self.backoff_max = float(backoff_max)
        self.pressure_low_count = int(pressure_low_count)
        self.pressure_ok_count = int(pressure_ok_count)
        self.shutdown_key_count = int(shutdown_key_count)

        self._lock = threading.RLock()  # 保护下面的状态；串口本身只有 IO 线程碰
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._tr: Transport | None = None
        self._parser = MbParser()
        self._seq = SEQ_START - 1
        self._jobs: deque[_Job] = deque()

        # 想让主控板处于的状态
        self._relay = 0
        self._power_off_delay = 0
        self._power_off_sent = False
        self._levels: dict[int, int] = {}

        # 实际情况
        self._online = False
        self._last_rx: float | None = None
        self._rtt_ms: float | None = None
        self._pressure_low = False
        self._pressure_raw: int | None = None
        self._low_run = 0
        self._ok_run = 0
        self._key_raw: int | None = None
        self._key_armed = False
        self._key_run = 0
        self._shutdown_request = False
        self._next_refresh = 0.0
        self._refresh_todo: deque[tuple[str, int]] = deque()
        self._refresh_burst = False
        self._refresh_per_cycle = 1
        self._backoff = self.backoff_min

        # 计数
        self._reconnects = 0
        self._ever_online = False
        self._timeouts = 0
        self._strays = 0
        self._echo_mismatch = 0
        self._tx = 0
        self._rx = 0
        self._ignored_params = 0
        self._frame_log: deque[dict[str, Any]] = deque(maxlen=_FRAME_LOG_SIZE)

    # ---- 生命周期 ----
    def connect(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._io_loop, name="mainboard-io", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        tr = self._tr
        if tr is not None:
            with contextlib.suppress(OSError):
                tr.close()
        th = self._thread
        if th is not None and th is not threading.current_thread():
            th.join(_THREAD_JOIN_S)
        self._thread = None
        self._fail_jobs(McuDisconnected("主控板链路已关闭"))
        with self._lock:
            self._online = False

    @property
    def connected(self) -> bool:
        return self._online

    def supports(self, cmd: int) -> bool:
        return int(cmd) in (int(P.Cmd.SET_PARAM), int(P.Cmd.POWER_OFF))

    # ---- 上层接口 ----
    def send(
        self, cmd: int, payload: bytes = b"", *, need_ack: bool = True, timeout: float | None = None
    ) -> Ack:
        """按 v0.2 的指令码进来的请求：写参数和关机通知翻译成主控板的帧，其余指令主控板没有，直接算成功。"""
        if int(cmd) == P.Cmd.SET_PARAM:
            return self.set_params(P.unpack_set_param(payload))
        if int(cmd) == P.Cmd.POWER_OFF:
            return self.power_off(payload[0] if payload else 0)
        return Ack(ok=True, result=0)

    def send_eject(self, batch: list[EjectItem], *, prepare: EjectPrepare | None = None) -> None:
        """主控板不管喷阀：什么都不发。"""

    def set_params(self, params: dict[int, int]) -> Ack:
        """开关量翻译成继电器位，给料量翻译成振动器指令；主控板没有的参数（如气压门槛）忽略。

        主控板不在线时抛 ``McuDisconnected``，什么都不记——重连后由上层重新下发。
        """
        if not params:
            return Ack(ok=True, result=0)
        relay_set = relay_clear = 0
        levels: dict[int, int] = {}
        ignored = 0
        for pid, val in params.items():
            pid, val = int(pid), int(val)
            if pid in RELAY_BY_PARAM:
                if val:
                    relay_set |= RELAY_BY_PARAM[pid]
                else:
                    relay_clear |= RELAY_BY_PARAM[pid]
            elif pid in VIBRATOR_BY_PARAM:
                ch = VIBRATOR_BY_PARAM[pid]
                if ch > VIBRATOR_CHANNELS or not 0 <= val <= VIBRATOR_LEVEL_MAX:
                    raise McuNack(
                        int(P.AckResult.OUT_OF_RANGE),
                        int(P.Cmd.SET_PARAM),
                        f"振动器第 {ch} 路 = {val}：主控板只有 {VIBRATOR_CHANNELS} 路，"
                        f"给料量 0~{VIBRATOR_LEVEL_MAX}",
                    )
                levels[ch] = val
            else:
                ignored += 1
        items: list[tuple[str, int]] = []
        with self._lock:
            self._ignored_params += ignored
            if not self._online:
                raise McuDisconnected("主控板不在线")
            if relay_set or relay_clear:
                self._relay = (self._relay | relay_set) & ~relay_clear & 0x7F
                items.append(("relay", 0))
            for ch, val in sorted(levels.items()):
                self._levels[ch] = val
                items.append(("vib", ch))
        return self._run_job(items)

    def power_off(self, delay_s: int) -> Ack:
        """软关机：吸合软关机继电器，主控板等 ``delay_s`` 秒后切断整机电源。"""
        lo, hi = P.POWER_OFF_DELAY_RANGE
        if not lo <= int(delay_s) <= hi:
            raise P.ProtocolError(f"delay_s = {delay_s} 超出范围 {lo}~{hi}")
        with self._lock:
            if not self._online:
                raise McuDisconnected("主控板不在线")
            self._relay |= RELAY_POWER_OFF
            self._power_off_delay = int(delay_s)
        return self._run_job([("relay", 0)])

    def _run_job(self, items: list[tuple[str, int]]) -> Ack:
        if not items:
            return Ack(ok=True, result=0)
        job = _Job(items)
        with self._lock:
            self._jobs.append(job)
        self._wake.set()
        # 每帧最多 (1 + retries) 次、每次 reply_timeout，再加上正在进行的那一轮
        budget = len(items) * (1 + self.retries) * self.reply_timeout + 1.0
        if not job.done.wait(budget):
            with self._lock:
                if job in self._jobs:
                    self._jobs.remove(job)
            raise McuTimeout("主控板没有在规定时间内执行")
        if job.error is not None:
            raise job.error
        return Ack(
            ok=True,
            result=0,
            elapsed_ms=(time.monotonic() - job.t0) * 1000,
            retries=job.retries,
        )

    def _fail_jobs(self, exc: Exception) -> None:
        with self._lock:
            jobs, self._jobs = list(self._jobs), deque()
        for j in jobs:
            j.error = exc
            j.done.set()

    # ---- IO 线程 ----
    def _io_loop(self) -> None:
        last_err = ""
        while not self._stop.is_set():
            try:
                tr = self._transport_factory()
            except Exception as exc:
                if str(exc) != last_err:  # 没接主控板时每几秒试一次，同样的原因只记一条
                    last_err = str(exc)
                    log.warning("主控板串口打不开", extra={"port": self.port, "err": last_err})
                self._fail_jobs(McuDisconnected(f"主控板串口打不开: {exc}"))
                if self._stop.wait(self._backoff):
                    return
                self._backoff = min(self.backoff_max, self._backoff * 2)
                continue
            last_err = ""
            self._tr = tr
            self._parser.reset()
            self._backoff = self.backoff_min
            try:
                self._serve(tr)
            except OSError as exc:
                if not self._stop.is_set():
                    log.warning("主控板串口出错", extra={"port": self.port, "err": str(exc)})
                self._go_offline(f"串口出错: {exc}")
            finally:
                self._tr = None
                with contextlib.suppress(OSError):
                    tr.close()
            if self._stop.wait(self.backoff_min):
                return

    def _serve(self, tr: Transport) -> None:
        """一个串口连接上的循环：先做排队的请求，到点了重发全部设置，然后读一次气压。"""
        while not self._stop.is_set():
            t_cycle = time.monotonic()
            self._check_silence()
            self._do_jobs(tr)
            if self._online:
                self._refresh(tr)
            self._read_pressure(tr)
            self._check_silence()
            if not self._jobs:
                self._wake.wait(max(0.0, self.poll_interval - (time.monotonic() - t_cycle)))
            self._wake.clear()

    def _do_jobs(self, tr: Transport) -> None:
        while not self._stop.is_set():
            with self._lock:
                if not self._jobs:
                    return
                job = self._jobs.popleft()
                online = self._online
            if not online:
                job.error = McuDisconnected("主控板不在线")
                job.done.set()
                continue
            try:
                for kind, key in job.items:
                    job.retries += self._send_item(tr, kind, key)
            except (McuTimeout, OSError) as exc:
                job.error = exc if isinstance(exc, McuTimeout) else McuDisconnected(str(exc))
                job.done.set()
                if isinstance(exc, OSError):
                    raise
                continue
            job.done.set()

    def _send_item(self, tr: Transport, kind: str, key: int, *, log_it: bool = True) -> int:
        """发一帧设置（内容取此刻想要的状态），返回重发了几次；始终没应答抛 ``McuTimeout``。"""
        with self._lock:
            if kind == "relay":
                addr = ADDR_RELAY
                data = relay_data(self._relay, self._power_off_delay)
                is_power_off = bool(self._relay & RELAY_POWER_OFF)
            else:
                addr = ADDR_VIBRATOR
                data = vibrator_data(key, self._levels.get(key, 0))
                is_power_off = False
        reply, tries = self._transact(tr, addr, data, log_it=log_it)
        if reply is None:
            raise McuTimeout(f"主控板没有应答（命令地址 {addr:04X}）")
        if reply.data != data:
            self._echo_mismatch += 1
            log.warning(
                "主控板发回的内容和发出去的不一样",
                extra={"addr": f"{addr:04X}", "sent": data.hex(), "got": reply.data.hex()},
            )
        if is_power_off:
            self._power_off_sent = True
        return tries

    def _refresh(self, tr: Transport) -> None:
        """重发继电器和各路给料量：每 ``refresh_interval`` 轮一遍，摊到各个轮询周期里发。

        刚连上时一口气全发。平时每个周期只发一两帧——十来帧挤在一起发会把这一周期的读气压推迟
        零点几秒，自复位的关机开关按得短就可能读不到。某一帧没应答就算了，下一遍再发。
        """
        if not self._refresh_todo:
            if not self._refresh_burst and time.monotonic() < self._next_refresh:
                return
            self._next_refresh = time.monotonic() + self.refresh_interval
            with self._lock:
                items: list[tuple[str, int]] = [("relay", 0)]
                items += [("vib", ch) for ch in sorted(self._levels)]
            self._refresh_todo.extend(items)
            cycles = max(1.0, self.refresh_interval / self.poll_interval)
            self._refresh_per_cycle = max(1, math.ceil(len(items) / cycles))
        n = len(self._refresh_todo) if self._refresh_burst else self._refresh_per_cycle
        self._refresh_burst = False
        for _ in range(n):
            if not self._refresh_todo or self._stop.is_set() or self._jobs:
                return  # 有人在等自己的请求：先做请求，没发完的下个周期接着发
            kind, key = self._refresh_todo.popleft()
            if kind == "relay" and self._power_off_sent:
                continue  # 软关机已经发出：不再发继电器帧，免得主控板重新计时
            try:
                self._send_item(tr, kind, key, log_it=False)
            except McuTimeout:
                return

    def _read_pressure(self, tr: Transport) -> None:
        reply, _ = self._transact(tr, ADDR_PRESSURE, PRESSURE_DATA, tries=1, log_it=False)
        if reply is None:
            return
        raw = reply.data[4]
        key = reply.data[3]
        if raw != self._pressure_raw or key != self._key_raw:
            self._log_frame("rx", reply.encode())  # 只在结果变了的时候记一条
        changed = False
        key_fired = False
        with self._lock:
            self._key_raw = key
            if key == 0:
                self._key_armed = True
                self._key_run = 0
            elif self._key_armed and not self._shutdown_request:
                self._key_run += 1
                if self._key_run >= self.shutdown_key_count:
                    self._shutdown_request = key_fired = True
            self._pressure_raw = raw
            if raw == 0:
                self._low_run += 1
                self._ok_run = 0
                if not self._pressure_low and self._low_run >= self.pressure_low_count:
                    self._pressure_low = changed = True
            else:
                self._ok_run += 1
                self._low_run = 0
                if self._pressure_low and self._ok_run >= self.pressure_ok_count:
                    self._pressure_low = False
                    changed = True
            low = self._pressure_low
        if changed:
            self._emit("fault", code=int(P.EventCode.LOW_PRESSURE), active=low)
        if key_fired:
            log.info("设备上的关机开关按下了", extra={"port": self.port})
            self._emit("status", shutdown_request=True)

    def _transact(
        self,
        tr: Transport,
        addr: int,
        data: bytes,
        *,
        tries: int | None = None,
        log_it: bool = True,
    ) -> tuple[MbFrame | None, int]:
        """发一帧并等它被发回来。返回（应答帧或 None，重发次数）。

        ``log_it = False``：不记进调试页的收发记录（周期性的重发和气压轮询太密，会把有用的帧挤掉）。
        """
        total = (1 + self.retries) if tries is None else tries
        for attempt in range(total):
            self._seq = (self._seq + 1) & 0xFF
            seq = self._seq
            raw = encode_frame(addr, seq, data)
            t0 = time.monotonic()
            tr.write(raw)
            self._tx += 1
            if log_it:
                self._log_frame("tx", raw)
            deadline = t0 + self.reply_timeout
            while True:
                left = deadline - time.monotonic()
                if left <= 0 or self._stop.is_set():
                    break
                chunk = tr.read(left)
                if not chunk:
                    continue
                for fr in self._parser.feed(chunk):
                    if log_it:
                        self._log_frame("rx", fr.encode())
                    if fr.addr == addr and fr.seq == seq:
                        self._on_reply(t0)
                        return fr, attempt
                    self._strays += 1  # 上一帧迟到的应答，或者不是给这一帧的
            self._timeouts += 1
        return None, total - 1

    def _on_reply(self, t0: float) -> None:
        now = time.monotonic()
        came_online = False
        with self._lock:
            self._rx += 1
            self._last_rx = now
            self._rtt_ms = (now - t0) * 1000
            if not self._online:
                self._online = came_online = True
                if self._ever_online:
                    self._reconnects += 1
                self._ever_online = True
                self._low_run = self._ok_run = 0
                # 给料量按配置全量下发；继电器照现在记着的发（给料、清灰在断线时已经记成关）
                speeds = list(self.cfg.feed.speeds)[:VIBRATOR_CHANNELS]
                self._levels = {i + 1: int(v) for i, v in enumerate(speeds)}
                self._refresh_todo.clear()
                self._refresh_burst = True
        if came_online:
            log.info("主控板已连上", extra={"port": self.port})
            self._emit("connected", port=self.port)

    def _check_silence(self) -> None:
        with self._lock:
            silent = (
                self._online
                and self._last_rx is not None
                and time.monotonic() - self._last_rx > self.offline_timeout
            )
        if silent:
            self._go_offline("主控板没有应答")

    def _go_offline(self, reason: str) -> None:
        with self._lock:
            was = self._online
            self._online = False
            self._relay &= ~RELAY_SAFE_OFF
            self._pressure_low = False
            self._pressure_raw = None
            self._key_raw = None
            self._low_run = self._ok_run = self._key_run = 0
        self._fail_jobs(McuDisconnected(reason))
        if was:
            log.warning("和主控板的通讯中断", extra={"port": self.port, "reason": reason})
            self._emit("disconnected", reason=reason)

    def _log_frame(self, direction: str, raw: bytes) -> None:
        addr = int.from_bytes(raw[4:6], "big")
        self._frame_log.append(
            {
                "t": round(time.time(), 3),
                "dir": direction,
                "cmd": _ADDR_TEXT.get(addr, f"{addr:04X}"),
                "seq": raw[6],
                "hex": raw.hex(" ").upper(),
            }
        )

    # ---- 状态 ----
    @property
    def status(self) -> McuStatus:
        now = time.monotonic()
        with self._lock:
            online = self._online
            low = online and self._pressure_low
            codes: list[int] = []
            if low:
                codes.append(int(P.EventCode.LOW_PRESSURE))
            if online and self._shutdown_request:
                codes.append(int(P.EventCode.SHUTDOWN_REQUEST))
            return McuStatus(
                connected=online,
                state="online" if online else "unknown",
                last_heartbeat_ms=(
                    (now - self._last_rx) * 1000 if (online and self._last_rx) else None
                ),
                rtt_ms=self._rtt_ms,
                faults=[P.EVENT_TEXT[P.EventCode(c)] for c in codes],
                fault_codes=codes,
                pressure=None,  # 主控板只给"够 / 不够"，没有数值
                reconnects=self._reconnects,
                ack_timeouts=self._timeouts,
                port=self.port,
                synced=False,
            )

    def debug_info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "kind": "mainboard",
                "port": self.port,
                "baudrate": self.baudrate,
                "profile": self.cfg.system.mcu_profile,
                "relay": f"{self._relay:07b}",
                "power_off_sent": self._power_off_sent,
                "levels": dict(sorted(self._levels.items())),
                "pressure_raw": self._pressure_raw,
                "pressure_low": self._pressure_low,
                "shutdown_key_raw": self._key_raw,
                "shutdown_key_armed": self._key_armed,
                "shutdown_request": self._shutdown_request,
                "last_bad_frame_hex": self._parser.last_bad.hex(" ").upper(),
                "link": {
                    "reconnects": self._reconnects,
                    "tx": self._tx,
                    "rx": self._rx,
                    "timeouts": self._timeouts,
                    "stray_frames": self._strays,
                    "bad_frames": self._parser.bad_frames,
                    "echo_mismatch": self._echo_mismatch,
                    "ignored_params": self._ignored_params,
                },
                "frames": list(self._frame_log),
            }


# --------------------------------------------------------------------------------------
# 模拟主控板（测试和没有硬件时联调用）
# --------------------------------------------------------------------------------------


class SimMainboard(Transport):
    """按 docs/07 行事的模拟主控板，同时就是给 ``MainboardLink`` 用的传输层。

    用法：``MainboardLink(cfg, transport_factory=lambda: board)``。收到正确的帧就原样发回（读气压时
    把 A5 改成结果）；1 秒收不到指令关掉清灰和振动器电源；``reboot()`` 模拟断电重启（全部归零）。
    """

    WATCHDOG_S = 1.0

    def __init__(self) -> None:
        self.name = "sim-mainboard"
        self.lock = threading.RLock()
        self._parser = MbParser()
        self._out: deque[bytes] = deque()
        self._has_out = threading.Event()
        self.relay = 0
        self.levels: dict[int, int] = {}
        self.power_off_delay: int | None = None
        self.pressure_ok = True
        self.shutdown_key = False
        """设备上的红色关机开关是不是按下了。"""
        self.silent = False
        """为真时收到什么都不回（线断了 / 主控板没电）。"""
        self.drop_replies = 0
        """接下来这么多帧执行但不回。"""
        self.corrupt_replies = 0
        """接下来这么多帧的应答 CRC 是坏的。"""
        self.received: list[MbFrame] = []
        self.watchdog_trips = 0
        self._last_cmd = time.monotonic()
        self.closed = False

    # ---- 主控板自己的行为 ----
    def reboot(self) -> None:
        with self.lock:
            self.relay = 0
            self.levels.clear()
            self.power_off_delay = None
            self._last_cmd = time.monotonic()

    def tick(self) -> None:
        """看门狗：超过 1 秒没收到指令，关清灰和振动器电源。"""
        with self.lock:
            if time.monotonic() - self._last_cmd > self.WATCHDOG_S and self.relay & RELAY_SAFE_OFF:
                self.relay &= ~RELAY_SAFE_OFF
                self.watchdog_trips += 1

    def frames(self, addr: int) -> list[MbFrame]:
        with self.lock:
            return [f for f in self.received if f.addr == addr]

    # ---- Transport ----
    def write(self, data: bytes) -> None:
        if self.closed:
            raise OSError("串口已关闭")
        self.tick()
        with self.lock:
            if self.silent:
                return
            for fr in self._parser.feed(data):
                self._last_cmd = time.monotonic()
                self.received.append(fr)
                reply = fr.data
                if fr.addr == ADDR_PRESSURE:
                    reply = fr.data[:3] + bytes([int(self.shutdown_key), int(self.pressure_ok)])
                elif fr.addr == ADDR_VIBRATOR:
                    ch = int.from_bytes(fr.data[0:2], "big")
                    self.levels[ch] = int.from_bytes(fr.data[2:4], "big")
                elif fr.addr == ADDR_RELAY:
                    self.relay = fr.data[0] & 0x7F
                    if self.relay & RELAY_POWER_OFF:
                        self.power_off_delay = fr.data[1]
                if self.drop_replies > 0:
                    self.drop_replies -= 1
                    continue
                raw = bytearray(encode_frame(fr.addr, fr.seq, reply))
                if self.corrupt_replies > 0:
                    self.corrupt_replies -= 1
                    raw[12] ^= 0xFF
                self._out.append(bytes(raw))
                self._has_out.set()

    def read(self, timeout: float) -> bytes | None:
        if self.closed:
            raise OSError("串口已关闭")
        if not self._has_out.wait(timeout):
            return None
        with self.lock:
            data = b"".join(self._out)
            self._out.clear()
            self._has_out.clear()
        return data or None

    def close(self) -> None:
        """串口关了又开是同一块板子：只清掉没读走的字节，板子的状态不变。"""
        with self.lock:
            self._out.clear()
            self._has_out.clear()
            self._parser.reset()
