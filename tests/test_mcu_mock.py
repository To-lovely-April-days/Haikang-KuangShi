"""进程内 Mock 下位机：状态迁移、参数越界、喷阀队列、故障注入。"""

from __future__ import annotations

import time

import pytest

from oresorter.mcu import EjectItem, McuDisconnected, McuNack, McuTimeout, build_mcu_link
from oresorter.mcu import protocol as P
from oresorter.mcu.mock import MockMcuLink
from tests.conftest import make_cfg


@pytest.fixture
def link(tmp_path) -> MockMcuLink:
    cfg = make_cfg(tmp_path)
    lk = build_mcu_link(cfg)
    assert isinstance(lk, MockMcuLink)
    lk.connect()
    return lk


def _item(dt: float, dur: float = 0.01, first: int = 1, last: int = 1) -> EjectItem:
    """``dt`` 秒之后开阀的条目。"""
    return EjectItem(
        t_open=time.monotonic() + dt, duration=dur, nozzle_first=first, nozzle_last=last
    )


def test_disconnected_raises(tmp_path):
    lk = MockMcuLink(make_cfg(tmp_path))
    with pytest.raises(McuDisconnected):
        lk.run()
    lk.send_eject([_item(0.1)])  # 不抛，计数
    assert lk.eject_dropped_offline == 1


def test_push_all_params_and_get(link: MockMcuLink):
    ack = link.push_all_params()
    assert ack.ok
    vals = link.get_params([P.ParamId.VALVE_OPEN_TIME, P.ParamId.MAX_BLOW, P.ParamId.FEED_SPEED_9])
    assert vals == {
        P.ParamId.VALVE_OPEN_TIME: 255,
        P.ParamId.MAX_BLOW: 2000,  # valve.max_blow 200 ms → 0.1 ms 单位
        P.ParamId.FEED_SPEED_9: 50,
    }


def test_set_param_out_of_range_nack(link: MockMcuLink):
    with pytest.raises(McuNack) as ei:
        link.set_params({P.ParamId.VALVE_OPEN_TIME: 300})
    assert ei.value.result == P.AckResult.OUT_OF_RANGE
    assert link.model.params[P.ParamId.VALVE_OPEN_TIME] == 0, "整批不生效"


def test_state_transitions_and_clock(link: MockMcuLink):
    link.run()
    assert link.status.state == "running"
    t1 = link.model.mcu_time()
    time.sleep(0.05)
    dt = P.ticks_diff(link.model.mcu_time(), t1)
    assert 400 <= dt <= 1500, "下位机时钟单位 0.1 ms"
    link.pause()
    assert link.status.state == "paused"
    link.stop()
    assert link.status.state == "stopped"
    # 时钟有偏移、接近回绕时换算仍然正确
    link.model.clock_offset = 0xFFFFFFF0
    now = time.monotonic()
    assert P.ticks_diff(link.model.ticks_at(now + 0.01), link.model.ticks_at(now)) == 100


def test_heartbeat_status(link: MockMcuLink):
    sp = link.heartbeat(host_time=4242)
    assert sp.host_time_echo == 4242 and sp.boot_id == link.model.boot_id
    assert abs(P.ticks_diff(link.model.mcu_time(), sp.mcu_time_rx)) < 500
    st = link.status
    assert st.last_heartbeat_ms is not None and st.rtt_ms is not None
    assert st.synced and st.port == "mock" and st.boot_id == sp.boot_id


def test_eject_rules(link: MockMcuLink):
    """docs/04 v0.2 §6.2 的七种情况。"""
    link.push_all_params()
    # 不在运行状态：丢弃
    link.send_eject([_item(0.05)])
    assert link.status.counters["eject_dropped"] == 1
    link.run()
    assert link.status.counters == dict.fromkeys(
        ("eject_rx", "eject_done", "eject_partial", "eject_late", "eject_dropped"), 0
    ), "RUN 时计数清零"
    link.send_eject(
        [
            _item(0.05, 0.01, 3, 5),  # 正常排队
            _item(-0.5, 0.01),  # 关阀时刻已过 → 迟到
            _item(-0.005, 0.05, 7, 7),  # 开阀时刻已过、关阀未到 → 立即开阀
            _item(3.0),  # 超过 2 s → 丢弃
            _item(0.05, 0.3),  # 时长超过 max_blow(200 ms) → 丢弃
            _item(0.05, 0.01, 60, 65),  # 喷嘴越界 → 丢弃
            _item(0.05, 0.01, 5, 3),  # 结束 < 起始 → 丢弃
        ]
    )
    c = link.status.counters
    assert c["eject_rx"] == 7 and c["eject_late"] == 1 and c["eject_partial"] == 1
    assert c["eject_dropped"] == 4 and c["eject_done"] == 0
    assert link.status.queue_len == 1
    # 部分执行的那条：立即开阀，只吹剩下的时间
    (partial,) = link.model.fired
    assert partial[2:] == (7, 7) and 300 <= partial[1] <= 460
    time.sleep(0.09)
    st = link.status
    assert st.counters["eject_done"] == 1 and st.queue_len == 0
    assert link.model.fired[-1][1:] == (100, 3, 5)
    # 暂停 / 停止清空队列
    link.send_eject([_item(0.5)])
    assert link.status.queue_len == 1
    link.pause()
    assert link.status.queue_len == 0


def test_eject_queue_overflow_event(link: MockMcuLink):
    link.model.queue_capacity = 2
    link.run()
    link.send_eject([_item(0.5), _item(0.5), _item(0.5)])
    st = link.status
    assert st.queue_len == 2 and st.counters["eject_dropped"] == 1
    evs = link.read_events()
    assert [(e.code, e.level) for e in evs] == [(P.EventCode.EJECT_QUEUE_OVERFLOW, 1)]
    assert link.read_events() == [], "取走后清空"


def test_events_buffer_and_reboot(link: MockMcuLink):
    for i in range(20):
        link.model.push_event(0x0001, 2, i)
    assert link.heartbeat().events_pending == 16, "缓存 16 条，满了丢最旧的"
    assert [e.detail for e in link.read_events()] == list(range(4, 20))
    assert "气压低" in link.status.faults
    boot = link.model.boot_id
    link.run()
    link.model.reboot()
    st = link.status
    assert st.boot_id != boot and st.state == "stopped" and st.faults == []
    assert link.model.mcu_time() < 1000


def test_watchdog_stops_valves():
    from oresorter.mcu.mock import McuModel

    m = McuModel(watchdog_s=0.05)
    assert m.handle(P.Cmd.RUN, b"")[0] == P.AckResult.OK
    time.sleep(0.1)
    _, data = m.handle(P.Cmd.HEARTBEAT, P.pack_heartbeat(1))
    sp = P.StatusPayload.unpack(data)
    assert sp.state == P.McuState.FAULT and P.EventCode.HEARTBEAT_LOST_STOPPED in sp.fault_codes()
    assert m.handle(P.Cmd.RUN, b"")[0] == P.AckResult.BAD_STATE
    assert m.handle(P.Cmd.STOP, b"")[0] == P.AckResult.OK
    assert m.handle(P.Cmd.RUN, b"")[0] == P.AckResult.OK


def test_eject_splits_over_100(link: MockMcuLink):
    link.run()
    link.send_eject([_item(0.5 + i * 0.001) for i in range(250)])
    ejects = [c for c, _ in link.sent_log if c == P.Cmd.EJECT]
    assert len(ejects) == 3
    assert link.status.counters["eject_rx"] == 250 and link.eject_items_sent == 250


def test_valve_test_rules(link: MockMcuLink):
    link.valve_test_single(10)
    assert link.model.valve_tests[-1] == ("single", (10, 200)), "缺省时长 valve.test_blow = 20 ms"
    link.valve_test_single(11, duration_ms=3.5)
    assert link.model.valve_tests[-1] == ("single", (11, 35))
    with pytest.raises(McuNack):
        link.valve_test_single(0)
    with pytest.raises(McuNack):
        link.valve_test_single(1, duration_ms=5000)  # 超过下位机的 max_blow
    link.run()
    with pytest.raises(McuNack) as ei:
        link.valve_test_single(10)
    assert ei.value.result == P.AckResult.BAD_STATE
    link.stop()
    link.valve_test_cycle(1, 64, 200)
    assert link.status.state == "valve_test"
    assert link.model.valve_tests[-1] == ("cycle", (1, 64, 200, 200))
    link.valve_test_stop()
    assert link.status.state == "stopped"


def test_fault_injection(link: MockMcuLink):
    link.inject_ack_timeouts(2)
    with pytest.raises(McuTimeout):
        link.run()
    with pytest.raises(McuTimeout):
        link.run()
    assert link.run().ok
    link.inject_nack(P.AckResult.DEVICE_FAULT)
    with pytest.raises(McuNack):
        link.stop()
    events = []
    link.on_event(events.append)
    link.set_offline(True)
    assert not link.connected
    link.set_offline(False)
    assert [e.kind for e in events] == ["disconnected", "connected"]
    link.inject_fault(P.EventCode.LOW_PRESSURE)
    assert "气压低" in link.status.faults


def test_debug_info_frames(link: MockMcuLink):
    link.heartbeat()
    link.run()
    link.send_eject([_item(0.1, 0.006, 1, 4)])
    info = link.debug_info()
    assert info["kind"] == "mock" and info["sync"]["synced"]
    assert [f["cmd"] for f in info["frames"]] == ["RUN", "EJECT"], "心跳不进帧记录"
    ej = info["frames"][-1]
    assert (
        ej["len"] == 11 and ej["hex"].startswith("01 ") and ej["hex"].endswith("3C 00 01 00 04 00")
    )
