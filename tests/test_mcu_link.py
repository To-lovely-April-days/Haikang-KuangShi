"""SerialMcuLink 对 MockMcuServer（回环传输代替真实串口）：连接/心跳/参数下发、ACK 重发幂等、
超时置故障重连、对端断开重连、心跳超时、事件读取、时钟同步与喷阀时刻换算、下位机重启检测、
并发 ACK 匹配、线程不泄漏、回调内 close、close 与连接竞争、心跳被拒绝不断链、不应答时的退避；
以及 SerialTransport 在伪终端上的收发。"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable

import pytest

from oresorter.mcu import protocol as P
from oresorter.mcu.link import (
    EjectItem,
    LinkEvent,
    McuDisconnected,
    McuNack,
    McuTimeout,
    SerialMcuLink,
    SerialTransport,
    Transport,
)
from oresorter.mcu.mock import McuModel, MockMcuServer, SocketTransport
from tests.conftest import make_cfg

FAST = {
    "heartbeat_interval": 0.05,
    "heartbeat_timeout": 0.3,
    "ack_timeout": 0.1,
    "backoff_min": 0.05,
    "backoff_max": 0.2,
}


def wait_for(pred: Callable[[], bool], timeout: float = 2.0, step: float = 0.01) -> bool:
    """轮询直到 ``pred()`` 为真或超时；返回最终结果。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(step)
    return pred()


def wait_threads(baseline: int, timeout: float = 2.0) -> None:
    assert wait_for(
        lambda: threading.active_count() <= baseline, timeout
    ), f"线程泄漏: {[t.name for t in threading.enumerate()]}"
    assert threading.active_count() == baseline


@pytest.fixture
def baseline():
    n = threading.active_count()
    yield n
    wait_threads(n)


@pytest.fixture
def server(baseline):
    srv = MockMcuServer()
    srv.start()
    assert srv.port > 0
    yield srv
    srv.stop()


@pytest.fixture
def make_link(server, tmp_path):
    links: list[SerialMcuLink] = []

    def _make(**over) -> SerialMcuLink:
        kw = {**FAST, **over}
        lk = SerialMcuLink(make_cfg(tmp_path), transport_factory=server.transport_factory(), **kw)
        links.append(lk)
        return lk

    yield _make
    for lk in links:
        lk.close()


@pytest.fixture
def link(make_link, server) -> SerialMcuLink:
    """已连接、且初始参数下发 + RESET_LINK 已完成的链路。"""
    lk = make_link()
    lk.connect()
    assert wait_for(lambda: lk.connected and server.model.reset_link_count >= 1, 2.0)
    return lk


# ---- 连接与心跳 ----


def test_connect_status_heartbeat_and_auto_push(make_link, server):
    lk = make_link()
    t0 = time.monotonic()
    lk.connect()
    assert wait_for(lambda: lk.connected and lk.status.state == "stopped", 1.0)
    assert wait_for(lambda: lk.status.last_heartbeat_ms is not None, 1.0)
    assert time.monotonic() - t0 < 1.0
    st = lk.status
    assert st.connected and st.last_heartbeat_ms is not None and st.last_heartbeat_ms < 500
    assert st.reconnects == 0 and st.ack_timeouts == 0 and st.faults == []
    expected = P.params_from_config(lk.cfg)
    assert wait_for(lambda: all(server.model.params.get(k) == v for k, v in expected.items()))
    assert wait_for(lambda: server.model.reset_link_count >= 1)  # 参数之后隔一个帧间隔才发
    assert wait_for(lambda: lk.status.rtt_ms is not None and lk.status.rtt_ms < 200, 1.0)
    d = st.to_dict()
    assert d["connected"] is True and d["state"] == "stopped"


def test_no_auto_push(make_link, server):
    lk = make_link(auto_push_params=False)
    lk.connect()
    assert wait_for(lambda: lk.connected and lk.status.last_heartbeat_ms is not None, 1.0)
    time.sleep(0.1)
    assert server.model.reset_link_count == 0
    assert server.recent(P.Cmd.SET_PARAM) == []


def test_params_roundtrip_nack_and_state(link: SerialMcuLink, server):
    ack = link.set_params({P.ParamId.MAX_BLOW: 123, P.ParamId.CLEAN_TIME: 7})
    assert ack.ok and ack.retries == 0 and ack.seq > 0
    assert link.get_params([P.ParamId.MAX_BLOW, P.ParamId.CLEAN_TIME]) == {
        P.ParamId.MAX_BLOW: 123,
        P.ParamId.CLEAN_TIME: 7,
    }
    nacks = []
    link.on_event(lambda e: nacks.append(e) if e.kind == "nack" else None)
    with pytest.raises(McuNack) as ei:
        link.set_params({P.ParamId.VALVE_OPEN_TIME: 300})
    assert ei.value.result == P.AckResult.OUT_OF_RANGE == 3
    assert server.model.params[P.ParamId.VALVE_OPEN_TIME] == 255, "整批不生效"
    assert len(nacks) == 1 and nacks[0].data["result"] == 3

    link.run()
    assert server.model.state == P.McuState.RUNNING
    assert wait_for(lambda: link.status.state == "running", 1.0)
    link.pause()
    assert server.model.state == P.McuState.PAUSED
    link.stop()
    assert server.model.state == P.McuState.STOPPED


def test_send_eject_splits_frames(link: SerialMcuLink, server):
    link.run()
    assert wait_for(lambda: link.status.synced, 1.0)
    now = time.monotonic()
    link.send_eject([EjectItem(now + 0.5 + i * 0.001, 0.01, 1, 2) for i in range(250)])
    assert wait_for(lambda: server.model.eject_rx == 250, 1.0)
    ejects = server.recent(P.Cmd.EJECT)
    assert len(ejects) == 3
    assert [len(P.unpack_eject(p)) for _, _, p in ejects] == [100, 100, 50]
    assert len({seq for _, seq, _ in ejects}) == 3
    assert link.eject_frames_sent == 3 and link.eject_items_sent == 250
    link.send_eject([])
    assert link.eject_frames_sent == 3


def test_eject_offline_is_counted(make_link):
    lk = make_link()
    lk.send_eject([EjectItem(time.monotonic(), 0.01, 1, 1)] * 5)
    assert lk.eject_dropped_offline == 5
    with pytest.raises(McuDisconnected):
        lk.run()


# ---- ACK 重发 / 幂等 / 超时 ----


def test_drop_acks_retransmits_same_seq_and_executes_once(link: SerialMcuLink, server):
    server.drop_acks(2)
    ack = link.clean_now()
    assert ack.ok and ack.retries == 2
    cleans = server.recent(P.Cmd.CLEAN_NOW)
    assert len(cleans) == 3, "同一指令被收到三次"
    assert len({seq for _, seq, _ in cleans}) == 1, "三次都是同一 SEQ"
    assert server.model.clean_count == 1, "下位机按 SEQ 幂等，只执行一次"
    assert server.duplicate_frames == 2
    assert link.status.ack_timeouts == 0 and link.connected


def test_corrupt_ack_is_discarded_and_retransmitted(link: SerialMcuLink, server):
    server.corrupt_next_ack()
    ack = link.run()
    assert ack.ok and ack.retries == 1
    assert server.model.state == P.McuState.RUNNING
    assert link.debug_counters()["crc_errors"] >= 1


def test_valve_test_without_waiting_ack_ignores_bad_reply(link: SerialMcuLink, server):
    """轮吹用的"不等应答"：应答坏了一帧不停顿、不重发（阀只吹一次），也不算迟到的应答。"""
    n0 = len(server.model.valve_tests)
    server.corrupt_next_ack()
    t0 = time.monotonic()
    ack = link.valve_test_single(3, 5, wait_ack=False)
    assert ack.ok and time.monotonic() - t0 < link.ack_timeout
    link.valve_test_single(4, 5, wait_ack=False)
    assert wait_for(lambda: len(server.model.valve_tests) == n0 + 2)
    assert wait_for(lambda: link.debug_counters()["crc_errors"] >= 1)
    time.sleep(link.ack_timeout * 1.5)
    assert len(server.model.valve_tests) == n0 + 2, "没有重发"
    assert link.debug_counters()["late_acks"] == 0 and link.connected
    assert link.debug_info()["last_bad_frame_hex"].startswith("AA 55 02")


def test_ack_delay_beyond_timeout_retries(link: SerialMcuLink, server):
    server.ack_delay_s = 0.15
    ack = link.clean_now()
    assert ack.ok and ack.retries >= 1 and server.model.clean_count == 1
    server.ack_delay_s = 0.0


def test_ack_timeout_sets_fault_and_reconnects(link: SerialMcuLink, server):
    events: list[LinkEvent] = []
    link.on_event(events.append)
    before = link.status.reconnects
    server.drop_acks(10)
    t0 = time.monotonic()
    with pytest.raises(McuTimeout):
        link.run()
    assert 0.3 < time.monotonic() - t0 < 1.0, "初发 + 3 次重发各等 0.1 s"
    assert link.status.ack_timeouts >= 1
    assert any(e.kind == "fault" and e.data["code"] == "MCU_ACK_TIMEOUT" for e in events)
    # 自动重连并恢复（重连期间参数下发还会吃掉剩余的丢 ACK 计数）
    assert wait_for(lambda: link.connected and server.model.reset_link_count >= 2, 3.0)
    assert link.status.reconnects > before
    assert link.run().ok
    kinds = [e.kind for e in events if e.kind in ("connected", "disconnected")]
    assert kinds[0] == "disconnected" and "connected" in kinds


# ---- 断线 / 心跳超时 ----


def test_server_disconnect_triggers_reconnect_and_repush(link: SerialMcuLink, server):
    events: list[str] = []
    link.on_event(lambda e: events.append(e.kind))
    r0 = link.status.reconnects
    c0 = server.model.reset_link_count
    server.disconnect_clients()
    assert wait_for(lambda: "connected" in events, 2.0)
    kinds = [k for k in events if k in ("connected", "disconnected")]
    assert kinds[:2] == ["disconnected", "connected"]
    assert wait_for(lambda: server.model.reset_link_count == c0 + 1, 2.0)
    assert link.status.reconnects == r0 + 1
    assert wait_for(lambda: link.status.last_heartbeat_ms is not None, 1.0)
    assert server.clients == 1


def test_heartbeat_timeout_faults_then_recovers(make_link, server):
    lk = make_link(backoff_min=0.3, backoff_max=0.3)
    lk.connect()
    assert wait_for(lambda: lk.connected and server.model.reset_link_count >= 1, 2.0)
    events: list[LinkEvent] = []
    lk.on_event(events.append)
    server.silent = True
    t0 = time.monotonic()
    assert wait_for(
        lambda: any(e.kind == "fault" and "HEARTBEAT" in str(e.data.get("code")) for e in events),
        1.0,
    )
    assert time.monotonic() - t0 <= 1.0
    assert wait_for(lambda: not lk.connected, 0.5)
    assert "心跳超时" in lk.status.faults and lk.status.state == "unknown"
    assert lk.status.last_heartbeat_ms is None
    # connected 标志在锁内翻转，disconnected 事件在锁外回调时才发出：等事件到达而不是立刻断言
    assert wait_for(lambda: any(e.kind == "disconnected" for e in events), 1.0)
    server.silent = False
    assert wait_for(
        lambda: lk.connected
        and lk.status.state == "stopped"
        and lk.status.last_heartbeat_ms is not None
        and lk.status.last_heartbeat_ms < 500,
        3.0,
    )
    assert "心跳超时" not in lk.status.faults
    assert lk.debug_counters()["heartbeat_timeouts"] >= 1


def test_connects_when_server_comes_up_later(baseline, tmp_path):
    import socket

    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    lk = SerialMcuLink(
        make_cfg(tmp_path), transport_factory=lambda: SocketTransport("127.0.0.1", port), **FAST
    )
    try:
        lk.connect()
        time.sleep(0.3)
        assert not lk.connected and lk.status.state == "unknown"
        with pytest.raises(McuDisconnected):
            lk.run()
        srv = MockMcuServer(port=port)
        srv.start()
        try:
            assert wait_for(lambda: lk.connected and srv.model.reset_link_count >= 1, 2.0)
            assert lk.status.reconnects == 0, "首次连上不计重连"
        finally:
            lk.close()
            srv.stop()
    finally:
        lk.close()


# ---- 上报 ----


def test_event_level2_becomes_fault(link: SerialMcuLink, server):
    events: list[LinkEvent] = []
    link.on_event(events.append)
    server.send_event(P.EventCode.LOW_PRESSURE, 2, 0)
    assert wait_for(lambda: any(e.kind == "event" for e in events), 1.0)
    ev = next(e for e in events if e.kind == "event")
    assert ev.data == {"code": 1, "level": 2, "detail": 0, "text": "气压低"}
    assert "气压低" in link.status.faults
    server.send_event(P.EventCode.VALVE_OVERCURRENT, 1, 17)
    assert wait_for(lambda: sum(e.kind == "event" for e in events) == 2, 1.0)
    assert "喷阀驱动过流/短路" not in link.status.faults, "level 1 只是警告"
    assert link.status.faults == ["气压低"]


def test_counters_in_status_and_periodic_event(link: SerialMcuLink, server):
    counters: list[LinkEvent] = []
    link.on_event(lambda e: counters.append(e) if e.kind == "counters" else None)
    link.run()
    assert wait_for(lambda: link.status.synced, 1.0)
    link.send_eject([EjectItem(time.monotonic() + 0.05, 0.01, 1, 1)])
    assert wait_for(lambda: link.status.counters.get("eject_done") == 1, 1.0)
    st = link.status
    assert st.counters["eject_rx"] == 1 and st.counters["eject_late"] == 0
    assert wait_for(lambda: bool(counters) and counters[-1].data["eject_rx"] == 1, 1.5)


# ---- 时钟同步 ----


def test_clock_sync_and_eject_timing(make_link, server):
    """下位机时钟与主机差一个任意偏移：同步后，主机时刻换算过去的误差应在 2 ms 以内。"""
    server.model.clock_offset = 0x7FFF_0000
    lk = make_link()
    lk.connect()
    assert wait_for(lambda: lk.status.synced, 2.0)
    st = lk.status
    assert st.sync_jitter_ms is not None and st.boot_id == server.model.boot_id
    now = time.monotonic()
    got = lk.mcu_time(now)
    assert got is not None and abs(P.ticks_diff(got, server.model.ticks_at(now))) <= 20
    lk.run()
    t_open = time.monotonic() + 0.08
    lk.send_eject([EjectItem(t_open, 0.0123, 5, 9)])
    assert wait_for(lambda: len(server.model.fired) == 1, 1.0)
    f_open, f_dur, nf, nl = server.model.fired[0]
    assert (f_dur, nf, nl) == (123, 5, 9)
    assert abs(P.ticks_diff(f_open, server.model.ticks_at(t_open))) <= 20
    info = lk.debug_info()
    assert info["sync"]["synced"] and info["sync"]["samples"] >= 3 and info["kind"] == "serial"
    assert [f["cmd"] for f in info["frames"] if f["dir"] == "tx"][-2:] == ["RUN", "EJECT"]
    assert any(f["cmd"] == "RUN_ACK" and f["dir"] == "rx" for f in info["frames"])


def test_eject_dropped_until_synced(make_link, server):
    lk = make_link(heartbeat_interval=0.2)  # 拉长心跳间隔，制造"已连上但样本不够"的窗口
    lk.connect()
    assert wait_for(lambda: lk.connected, 2.0)
    assert not lk.status.synced and lk.mcu_time() is None
    lk.send_eject([EjectItem(time.monotonic() + 0.1, 0.01, 1, 1)] * 3)
    assert lk.eject_dropped_nosync == 3 and lk.eject_frames_sent == 0
    assert wait_for(lambda: lk.status.synced, 2.0)


def test_mcu_reboot_resets_sync(link: SerialMcuLink, server):
    events: list[LinkEvent] = []
    link.on_event(events.append)
    assert wait_for(lambda: link.status.synced, 1.0)
    boot = link.status.boot_id
    time.sleep(0.4)  # 让下位机时钟走远一点：重启靠"时钟差跳变超过 200 ms"识别
    server.model.reboot()
    assert wait_for(lambda: any(e.kind == "reboot" for e in events), 1.0)
    assert link.debug_counters()["boot_changes"] == 1
    assert wait_for(lambda: link.status.synced and link.status.boot_id != boot, 1.0)
    now = time.monotonic()
    assert abs(P.ticks_diff(link.mcu_time(now), server.model.ticks_at(now))) <= 20


# ---- 并发 / 关闭 ----


def test_concurrent_get_params_matches_acks(link: SerialMcuLink, server):
    link.set_params({P.ParamId.MAX_BLOW: 321, P.ParamId.VALVE_HOLD: 9})
    errors: list[BaseException] = []
    results: list[dict[int, int]] = []
    lock = threading.Lock()

    def worker() -> None:
        try:
            for _ in range(20):
                vals = link.get_params([P.ParamId.MAX_BLOW, P.ParamId.VALVE_HOLD])
                with lock:
                    results.append(vals)
        except BaseException as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, name=f"t{i}", daemon=True) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not errors
    assert len(results) == 200
    assert all(r == {P.ParamId.MAX_BLOW: 321, P.ParamId.VALVE_HOLD: 9} for r in results)
    assert link.status.ack_timeouts == 0 and link.debug_counters()["late_acks"] == 0


def test_close_is_idempotent_and_joins_threads(make_link, server):
    n0 = threading.active_count()
    lk = make_link()
    lk.connect()
    assert wait_for(lambda: lk.connected and server.model.reset_link_count >= 1, 2.0)
    link_threads = [t.name for t in threading.enumerate() if t.name.startswith("mcu-")]
    assert sorted(link_threads) == ["mcu-conn", "mcu-heartbeat", "mcu-reader"]
    # 服务端为这条连接开了 1 个处理线程（按线程名判断，不依赖精确总数）
    assert any(t.name.startswith("mock-mcu-client-") for t in threading.enumerate())
    assert threading.active_count() >= n0 + 4
    events: list[str] = []
    lk.on_event(lambda e: events.append(e.kind))
    t0 = time.monotonic()
    lk.close()
    assert time.monotonic() - t0 < 2.0
    assert not [t for t in threading.enumerate() if t.name.startswith("mcu-")], "close 后已 join"
    assert wait_for(lambda: threading.active_count() == n0, 2.0), "服务端连接线程随断开退出"
    assert events == ["disconnected"]
    assert not lk.connected
    with pytest.raises(McuDisconnected):
        lk.run()
    lk.send_eject([EjectItem(time.monotonic(), 0.01, 1, 1)])
    assert lk.eject_dropped_offline == 1
    lk.close()
    assert events == ["disconnected"], "重复 close 不再发事件"
    # 关闭后可再次 connect
    lk.connect()
    assert wait_for(lambda: lk.connected, 2.0)
    lk.close()
    assert not [t for t in threading.enumerate() if t.name.startswith("mcu-")]
    assert wait_for(lambda: threading.active_count() == n0, 2.0)


def test_close_wakes_pending_waiter(link: SerialMcuLink, server):
    server.drop_acks(10)
    result: list[BaseException] = []

    def call() -> None:
        try:
            link.run()
        except BaseException as exc:
            result.append(exc)

    t = threading.Thread(target=call, daemon=True)
    t.start()
    time.sleep(0.15)  # 处于等待 ACK 中
    link.close()
    t.join(2.0)
    assert not t.is_alive()
    assert len(result) == 1 and isinstance(result[0], McuDisconnected)


def test_close_inside_event_callback_does_not_join_self(make_link, server):
    """在事件回调（运行于链路自己的线程）里调 close()：不抛 RuntimeError，其余线程 join 完，当前线程随后退出。"""
    lk = make_link()
    lk.connect()
    assert wait_for(lambda: lk.connected and server.model.reset_link_count >= 1, 2.0)
    kinds: list[str] = []
    errors: list[BaseException] = []
    threads_in_cb: list[str] = []

    def cb(e: LinkEvent) -> None:
        kinds.append(e.kind)
        if e.kind == "event":
            threads_in_cb.append(threading.current_thread().name)
            try:
                lk.close()
            except BaseException as exc:
                errors.append(exc)

    lk.on_event(cb)
    server.send_event(P.EventCode.LOW_PRESSURE, 2, 0)
    assert wait_for(lambda: "disconnected" in kinds, 2.0)
    assert threads_in_cb == ["mcu-heartbeat"], "事件由心跳线程读取（READ_EVENTS）后回调"
    assert errors == []
    assert not lk.connected
    assert wait_for(
        lambda: not [t for t in threading.enumerate() if t.name.startswith("mcu-")], 2.0
    ), "读线程在回调返回后自行退出"
    with pytest.raises(McuDisconnected):
        lk.run()
    # 关闭后仍可重新 connect，旧线程不会复活抢连接
    lk.connect()
    assert wait_for(lambda: lk.connected and lk.status.state == "stopped", 2.0)
    assert sorted(t.name for t in threading.enumerate() if t.name.startswith("mcu-")) == [
        "mcu-conn",
        "mcu-heartbeat",
        "mcu-reader",
    ]
    lk.close()


def test_close_racing_with_connect_leaves_no_socket(server, tmp_path):
    """close() 与连接线程竞争：连接线程已拿到打开的传输、但在 close() 开始之后才装配，
    close 之后不能残留打开的传输（连接线程必须在锁内看到 stop 并把它关掉）。"""
    gate = threading.Event()
    inner = server.transport_factory()

    def slow_open() -> Transport:
        tr = inner()
        gate.wait(2.0)  # 持有已打开的传输，等 close() 开始后再返回装配
        return tr

    lk = SerialMcuLink(make_cfg(tmp_path), transport_factory=slow_open, **FAST)
    try:
        lk.connect()
        assert wait_for(lambda: server.accepted_total >= 1, 2.0), "连接线程已拿到传输，卡在 gate"
        assert not lk.connected

        def release_gate_late() -> None:
            time.sleep(0.05)
            gate.set()

        threading.Thread(target=release_gate_late, daemon=True).start()
        lk.close()
        assert not lk.connected
        assert not [t for t in threading.enumerate() if t.name.startswith("mcu-")]
        assert wait_for(lambda: server.clients == 0, 2.0), "对端看到连接被关闭，没有泄漏"
    finally:
        gate.set()
        lk.close()


# ---- _request 收尾判定 / 心跳 NACK / 退避 ----


def test_retransmit_send_failure_raises_disconnected_not_nack(tmp_path, baseline):
    """重发时写出失败、等待者又没被 _drop_conn 标记（竞争窗口）→ 必须抛 McuDisconnected，
    不能用等待者初值 result=-1 误报成 McuNack / 伪造 nack 事件。"""
    from oresorter.mcu.link import _Conn

    lk = SerialMcuLink(make_cfg(tmp_path), port="/nonexistent", ack_timeout=0.05, ack_retries=3)
    events: list[LinkEvent] = []
    lk.on_event(events.append)

    class FakeTransport(Transport):
        n = 0

        def read(self, timeout: float) -> bytes | None:
            return None

        def write(self, data: bytes) -> None:
            self.n += 1
            if self.n == 1:
                # 模拟另一线程在首发后立刻 _drop_conn：句柄换掉、等待者表清空但未标记 disconnected
                lk._conn = None
                lk._waiters.clear()
                return
            raise OSError(32, "Broken pipe")

        def close(self) -> None:
            pass

    lk._conn = _Conn(FakeTransport())
    lk._online = True
    with pytest.raises(McuDisconnected):
        lk.run()
    assert not [e for e in events if e.kind == "nack"], "不得伪造 nack 事件"
    assert lk.status.ack_timeouts == 0
    assert lk._waiters == {}


def test_send_offline_raises_and_leaves_no_waiter(tmp_path, baseline):
    """未连接时 send 抛 McuDisconnected 且不留下等待者（连接句柄检查与登记在同一临界区）。"""
    lk = SerialMcuLink(make_cfg(tmp_path), port="/nonexistent", **FAST)
    with pytest.raises(McuDisconnected):
        lk.send(P.Cmd.RUN)
    assert lk._waiters == {}


def test_heartbeat_nack_keeps_link_alive(link: SerialMcuLink, server):
    """下位机对 HEARTBEAT 只回 1 字节 NACK（如 DEVICE_FAULT）：对端活着，看门狗刷新，不判心跳超时。"""
    events: list[LinkEvent] = []
    link.on_event(events.append)
    r0 = link.status.reconnects
    server.heartbeat_result = int(P.AckResult.DEVICE_FAULT)
    time.sleep(FAST["heartbeat_timeout"] * 2.5)  # 远超 heartbeat_timeout
    assert link.connected and link.status.reconnects == r0
    assert not any(e.kind == "fault" for e in events), "没有 MCU_HEARTBEAT_TIMEOUT"
    assert not any(e.kind == "disconnected" for e in events)
    st = link.status
    assert st.last_heartbeat_ms is not None and st.last_heartbeat_ms < 500
    assert "心跳被拒绝: 设备故障" in st.faults
    assert link.debug_counters()["heartbeat_nack_result"] == 5
    # 恢复正常应答后故障文字消失，状态快照继续更新
    server.heartbeat_result = 0
    assert wait_for(lambda: "心跳被拒绝: 设备故障" not in link.status.faults, 1.0)
    assert link.status.state == "stopped" and link.connected
    link.run()
    assert wait_for(lambda: link.status.state == "running", 1.0)


def test_unresponsive_mcu_backs_off_quietly(make_link, server):
    """串口能打开但下位机不应答（没上电 / 没接线）：不算"连上"，不发 connected / fault 事件刷屏，
    重开间隔翻倍退避；开始应答后正常连上。稳定连接断开后退避重置为 backoff_min。"""
    server.silent = True
    lk = make_link(backoff_min=0.05, backoff_max=1.0)
    events: list[LinkEvent] = []
    lk.on_event(events.append)
    lk.connect()
    # 每次打开后等满 heartbeat_timeout 没有 STATUS → 关闭，退避 0.05 → 0.1 → 0.2 → 0.4
    assert wait_for(lambda: lk.debug_counters()["backoff_s"] >= 0.4, 5.0), lk.debug_counters()
    assert not lk.connected and lk.status.state == "unknown" and not lk.status.connected
    assert not events, f"下位机从未应答，不应有事件: {[e.kind for e in events]}"
    with pytest.raises(McuDisconnected):
        lk.run()
    assert 3 <= server.accepted_total <= 8, f"重开次数应被退避压住: {server.accepted_total}"
    # 恢复应答 → 连上并完成参数下发（最多等一个 backoff_max）
    server.silent = False
    assert wait_for(lambda: lk.connected and server.model.reset_link_count >= 1, 3.0)
    assert [e.kind for e in events if e.kind in ("connected", "fault")] == ["connected"]
    assert lk.status.reconnects == 0, "第一次真正连上不计重连"
    # 存活 ≥ 2×heartbeat_timeout（0.6 s）后被对端断开 → 稳定连接，退避重置为 backoff_min
    time.sleep(FAST["heartbeat_timeout"] * 2 + 0.15)
    server.disconnect_clients()
    assert wait_for(lambda: lk.status.reconnects == 1 and lk.connected, 2.0)
    assert lk.debug_counters()["backoff_s"] == pytest.approx(0.05)


# ---- 真实串口传输（伪终端）----


def _pty_baud() -> int:
    import termios

    return 921600 if hasattr(termios, "B921600") else 115200


def test_serial_transport_on_pty():
    master, slave = os.openpty()
    try:
        tr = SerialTransport(os.ttyname(slave), _pty_baud())
        try:
            assert tr.read(0.05) is None, "没有数据：超时返回 None"
            os.write(master, b"\xaa\x55\x00\r\n\x11\x13\xff")
            got = b""
            while len(got) < 8:
                chunk = tr.read(0.5)
                assert chunk is not None
                got += chunk
            assert got == b"\xaa\x55\x00\r\n\x11\x13\xff", "原始模式：不转换回车换行、不吃流控字符"
            tr.write(b"\x00\x0a\x0d\x80" * 100)
            back = b""
            while len(back) < 400:
                back += os.read(master, 4096)
            assert back == b"\x00\x0a\x0d\x80" * 100
            # 另一线程关闭能叫醒阻塞中的读
            err: list[BaseException] = []

            def reader() -> None:
                try:
                    tr.read(5.0)
                except OSError as exc:
                    err.append(exc)

            t = threading.Thread(target=reader)
            t.start()
            time.sleep(0.05)
            t0 = time.monotonic()
            tr.close()
            t.join(1.0)
            assert not t.is_alive() and err and time.monotonic() - t0 < 0.5
            tr.close()  # 可重复
            with pytest.raises(OSError):
                tr.write(b"x")
        finally:
            tr.close()
    finally:
        os.close(master)
        os.close(slave)


def test_serial_transport_errors(tmp_path):
    with pytest.raises(OSError):
        SerialTransport(str(tmp_path / "no-such-port"), 921600)
    master, slave = os.openpty()
    try:
        with pytest.raises(OSError, match="不支持波特率"):
            SerialTransport(os.ttyname(slave), 12345)
    finally:
        os.close(master)
        os.close(slave)


def test_link_over_pty_end_to_end(tmp_path, baseline):
    """整条链路走真实的串口传输（伪终端）：另一头用 McuModel 手工应答。"""
    master, slave = os.openpty()
    model = McuModel(clock_offset=5_000_000)
    stop = threading.Event()

    def mcu_side() -> None:
        import select

        parser = P.FrameParser()
        while not stop.is_set():
            ready, _, _ = select.select([master], [], [], 0.05)
            if not ready:
                continue
            try:
                data = os.read(master, 4096)
            except OSError:
                return
            for fr in parser.feed(data):
                result, payload = model.handle(fr.cmd, fr.payload)
                if fr.cmd != P.Cmd.EJECT:
                    os.write(master, P.encode_ack(fr, result, payload))

    t = threading.Thread(target=mcu_side, name="pty-mcu")
    t.start()
    lk = SerialMcuLink(make_cfg(tmp_path), port=os.ttyname(slave), baudrate=_pty_baud(), **FAST)
    try:
        lk.connect()
        assert wait_for(lambda: lk.connected and lk.status.synced, 3.0)
        assert model.reset_link_count >= 1
        lk.run()
        t_open = time.monotonic() + 0.08
        lk.send_eject([EjectItem(t_open, 0.006, 1, 4)])
        assert wait_for(lambda: len(model.fired) == 1, 1.0)
        assert model.fired[0][1:] == (60, 1, 4)
        assert abs(P.ticks_diff(model.fired[0][0], model.ticks_at(t_open))) <= 30
        assert lk.status.port == os.ttyname(slave)
    finally:
        lk.close()
        stop.set()
        t.join(2.0)
        os.close(master)
        os.close(slave)


# ---- 下位机只实现了三条指令（mcu_profile = basic）----


def _basic_cfg(tmp_path):
    cfg = make_cfg(tmp_path)
    data = cfg.model_dump(mode="json")
    data["system"]["mcu_profile"] = "basic"
    return type(cfg).model_validate(data)


def test_basic_profile_only_sends_three_commands(server, tmp_path):
    """固件只写了心跳、喷阀、单阀检测：其余指令主机不发，流程照常走，不报链路故障。"""
    lk = SerialMcuLink(_basic_cfg(tmp_path), transport_factory=server.transport_factory(), **FAST)
    events: list[LinkEvent] = []
    lk.on_event(events.append)
    try:
        lk.connect()
        assert wait_for(lambda: lk.connected and lk.status.synced, 2.0)
        assert lk.supports(P.Cmd.EJECT) and not lk.supports(P.Cmd.RUN)
        # 运行 / 停止 / 参数 / 复位 / 读事件：都"成功"，但没有发出去
        assert lk.run().ok and lk.stop().ok and lk.push_all_params().ok and lk.valve_reset().ok
        assert lk.get_params([P.ParamId.MAX_BLOW]) == {} and lk.read_events() == []
        server.send_event(P.EventCode.LOW_PRESSURE, 2, 0)  # 有事件也不去读
        time.sleep(0.3)
        lk.valve_test_single(7, duration_ms=12)
        server.model.state = P.McuState.RUNNING  # 这种固件没有运行 / 停止状态，收到就吹
        lk.send_eject([EjectItem(time.monotonic() + 0.05, 0.01, 2, 3)])
        assert wait_for(lambda: len(server.model.fired) == 2, 1.0)
        seen = {cmd for cmd, _, _ in server.recent()}
        assert seen == {P.Cmd.HEARTBEAT, P.Cmd.VALVE_TEST_SINGLE, P.Cmd.EJECT}, seen
        assert server.model.reset_link_count == 0
        assert not [e for e in events if e.kind in ("fault", "nack", "event")]
        info = lk.debug_info()
        assert info["profile"] == "basic" and info["link"]["skipped_unsupported"] >= 4
        assert info["status_len"] == info["status_expect_len"] == 42
        assert len(info["status_hex"].split()) == 42
    finally:
        lk.close()


def test_short_status_from_minimal_firmware(tmp_path, baseline):
    """固件的状态应答只带对时需要的字段（result + 11 字节）：照样连上、对上时。"""
    master, slave = os.openpty()
    model = McuModel(clock_offset=777_000)
    stop = threading.Event()

    def mcu_side() -> None:
        import select

        parser = P.FrameParser()
        while not stop.is_set():
            ready, _, _ = select.select([master], [], [], 0.05)
            if not ready:
                continue
            try:
                data = os.read(master, 4096)
            except OSError:
                return
            for fr in parser.feed(data):
                result, payload = model.handle(fr.cmd, fr.payload)
                if fr.cmd == P.Cmd.HEARTBEAT:
                    os.write(master, P.encode_ack(fr, result, payload[: P.STATUS_MIN_LEN]))
                elif fr.cmd == P.Cmd.VALVE_TEST_SINGLE:
                    os.write(master, P.encode_ack(fr, result))

    t = threading.Thread(target=mcu_side, name="pty-mcu-min")
    t.start()
    lk = SerialMcuLink(_basic_cfg(tmp_path), port=os.ttyname(slave), baudrate=_pty_baud(), **FAST)
    try:
        lk.connect()
        assert wait_for(lambda: lk.connected and lk.status.synced, 3.0)
        st = lk.status
        assert st.state == "stopped" and st.pressure is None and st.faults == []
        assert st.counters["eject_rx"] == 0
        now = time.monotonic()
        assert abs(P.ticks_diff(lk.mcu_time(now), model.ticks_at(now))) <= 30
        info = lk.debug_info()
        assert info["status_len"] == 12 and info["status_expect_len"] == 42
        lk.valve_test_single(4)
        assert model.valve_tests[-1] == ("single", (4, 200))
    finally:
        lk.close()
        stop.set()
        t.join(2.0)
        os.close(master)
        os.close(slave)


def test_boot_id_counting_up_is_not_a_reboot(link: SerialMcuLink, server):
    """现场阀板把 boot_id 做成了每帧加 1 的计数：时钟是连续的，不能每次心跳都当成重启而对不上时。"""
    events: list[LinkEvent] = []
    link.on_event(events.append)
    assert wait_for(lambda: link.status.synced, 1.0)
    stop = threading.Event()

    def bump() -> None:
        while not stop.wait(0.02):
            with server.model.lock:
                server.model.boot_id = server.model.boot_id % 0xFFFF + 1

    t = threading.Thread(target=bump)
    t.start()
    try:
        time.sleep(0.5)
        assert link.status.synced, "时钟连续就保持同步"
        assert wait_for(lambda: link.debug_counters()["boot_id_drift"] >= 3, 1.0)
        assert link.debug_counters()["boot_changes"] == 0
        assert not [e for e in events if e.kind == "reboot"]
        now = time.monotonic()
        assert abs(P.ticks_diff(link.mcu_time(now), server.model.ticks_at(now))) <= 20
    finally:
        stop.set()
        t.join(1.0)


@pytest.mark.parametrize("gated", [True, False])
def test_bus_gating_keeps_frames_apart(tmp_path, baseline, gated):
    """下位机处理一帧期间收到的字节会被它丢掉（简单固件的常见写法）。

    主机等上一帧的应答回来再发下一帧时，下位机一个字节都不丢；不等（对照组）就会丢帧、靠重发补。
    """
    import select

    master, slave = os.openpty()
    model = McuModel()
    stop = threading.Event()
    tests_rx: list[int] = []
    dropped = [0]

    def mcu_side() -> None:
        while not stop.is_set():
            ready, _, _ = select.select([master], [], [], 0.05)
            if not ready:
                continue
            try:
                data = os.read(master, 4096)
            except OSError:
                return
            frames = P.FrameParser().feed(data)
            time.sleep(0.003)  # 处理这一帧要 3 ms，期间到的数据全部丢掉
            while select.select([master], [], [], 0)[0]:
                dropped[0] += len(os.read(master, 4096))
            dropped[0] += len(frames[1:])  # 一次只认一帧
            for fr in frames[:1]:
                result, payload = model.handle(fr.cmd, fr.payload)
                if fr.cmd == P.Cmd.HEARTBEAT:
                    os.write(master, P.encode_ack(fr, result, payload))
                elif fr.cmd == P.Cmd.VALVE_TEST_SINGLE:
                    tests_rx.append(fr.seq)
                    os.write(master, P.encode_ack(fr, result))

    t = threading.Thread(target=mcu_side, name="pty-mcu-naive")
    t.start()
    # 应答等待放宽到 1 s：测的是"等应答回来再发"，不让机器忙时的调度延迟影响结论
    opts = dict(FAST, heartbeat_interval=0.004, heartbeat_timeout=2.0, ack_timeout=1.0)
    opts.update(bus_reply_wait=1.0) if gated else opts.update(bus_reply_wait=0.0, frame_gap=0.0)
    lk = SerialMcuLink(_basic_cfg(tmp_path), port=os.ttyname(slave), baudrate=_pty_baud(), **opts)
    try:
        lk.connect()
        assert wait_for(lambda: lk.connected, 3.0)
        dropped[0] = 0
        n = 60 if gated else 300
        for i in range(n):
            try:
                lk.valve_test_single(1 + i % 8)
            except (McuTimeout, McuDisconnected):
                assert not gated  # 对照组：连重发也被丢光了
                break
            if dropped[0] and not gated:
                break
        if gated:
            assert dropped[0] == 0 and len(tests_rx) == n
            assert lk.debug_counters()["bus_wait_expired"] == 0
        else:
            assert dropped[0] > 0
    finally:
        lk.close()
        stop.set()
        t.join(2.0)
        os.close(master)
        os.close(slave)
