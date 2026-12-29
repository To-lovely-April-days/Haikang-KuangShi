"""协议负载层打包/解包往返（帧层测试在 test_protocol.py）。"""

from __future__ import annotations

import pytest

from oresorter.mcu import protocol as P
from tests.conftest import make_cfg


def test_set_param_roundtrip():
    params = {P.ParamId.VALVE_OPEN_TIME: 255, P.ParamId.MAX_BLOW: -5, P.ParamId.FEED_SPEED_3: 77}
    b = P.pack_set_param(params)
    assert b[0] == 3 and len(b) == 1 + 6 * 3
    assert P.unpack_set_param(b) == {int(k): v for k, v in params.items()}


def test_get_param_roundtrip():
    ids = [P.ParamId.CLEAN_TIME, P.ParamId.NOZZLE_COUNT]
    assert P.unpack_get_param(P.pack_get_param(ids)) == [int(i) for i in ids]
    vals = {1: 10, 2: -3}
    assert P.unpack_param_values(P.pack_param_values(vals)) == vals


def test_eject_roundtrip_and_limits():
    items = [(123456, 60, 1, 64), (2**32 - 1, 65535, 700, 768)]
    assert P.unpack_eject(P.pack_eject(items)) == items
    with pytest.raises(P.ProtocolError):
        P.pack_eject([])
    with pytest.raises(P.ProtocolError):
        P.pack_eject([(1, 1, 1, 1)] * 101)
    with pytest.raises(P.ProtocolError):
        P.unpack_eject(b"\x02" + b"\x00" * 9)


def test_status_roundtrip_and_size():
    sp = P.StatusPayload(
        state=1,
        boot_id=0xBEEF,
        mcu_time_rx=123456,
        host_time_echo=5,
        faults=0b101,
        queue_len=7,
        pressure=0xFFFF,
        events_pending=2,
        eject_rx=10,
        eject_done=6,
        eject_partial=2,
        eject_late=1,
        eject_dropped=1,
    )
    raw = sp.pack()
    assert len(raw) == 41  # 连同前面的 result 字节，STATUS 负载共 42 字节
    sp2 = P.StatusPayload.unpack(raw)
    assert sp2 == sp and sp2.state_text == "running" and sp2.fault_codes() == [0, 2]
    assert sp2.counters() == {
        "eject_rx": 10,
        "eject_done": 6,
        "eject_partial": 2,
        "eject_late": 1,
        "eject_dropped": 1,
    }
    with pytest.raises(P.ProtocolError):
        P.StatusPayload.unpack(raw[:-1])


def test_events_roundtrip():
    evs = [
        P.EventPayload(code=P.EventCode.LOW_PRESSURE, level=2, detail=3, mcu_time=1000),
        P.EventPayload(code=0x7777, level=0),
    ]
    raw = P.pack_events(evs)
    assert raw[0] == 2 and len(raw) == 1 + 11 * 2
    assert P.unpack_events(raw) == evs
    assert evs[0].text == "气压低" and evs[1].text == "未知事件 0x7777"
    assert P.unpack_events(P.pack_events([])) == []
    with pytest.raises(P.ProtocolError):
        P.unpack_events(raw[:-1])
    with pytest.raises(P.ProtocolError):
        P.unpack_events(b"")


def test_ticks_diff_wraps():
    assert P.ticks_diff(5, 0xFFFFFFFE) == 7 and P.ticks_diff(0xFFFFFFFE, 5) == -7
    assert P.ticks_diff(100, 100) == 0


def test_doc_example_frames():
    """协议说明文档里的事例帧（逐字节）。"""

    def hexs(b: bytes) -> str:
        return " ".join(f"{x:02X}" for x in b)

    assert P.checksum16(b"123456789") == 0x01DD
    one = P.encode(P.Cmd.EJECT, P.pack_eject([(123456, 60, 1, 4)]), seq=0x0012)
    assert hexs(one) == "AA 55 02 12 00 01 40 0B 00 01 40 E2 01 00 3C 00 01 00 04 00 C5 01"
    two = P.encode(
        P.Cmd.EJECT, P.pack_eject([(123456, 60, 1, 4), (123700, 250, 20, 22)]), seq=0x0013
    )
    assert hexs(two).endswith("34 E3 01 00 FA 00 14 00 16 00 0D 04")
    hb = P.encode(P.Cmd.HEARTBEAT, P.pack_heartbeat(100000), seq=0x0010)
    assert hexs(hb) == "AA 55 02 10 00 01 01 04 00 A0 86 01 00 3F 01"
    run = P.encode(P.Cmd.RUN, seq=0x0011)
    assert hexs(run) == "AA 55 02 11 00 01 10 00 00 24 00"
    (req,) = P.decode(run)
    assert hexs(P.encode_ack(req, 0)) == "AA 55 02 11 00 01 90 01 00 00 A5 00"
    single = P.encode(P.Cmd.VALVE_TEST_SINGLE, P.pack_valve_test_single(3, 200), seq=0x0014)
    assert hexs(single) == "AA 55 02 14 00 01 30 04 00 03 00 C8 00 16 01"
    assert P.pack_valve_test_single(3, 200) == bytes.fromhex("0300c800")
    assert P.pack_valve_test_cycle(1, 64, 100, 200) == bytes.fromhex("01004000 6400 c800")


def test_params_from_config_covers_sections(tmp_path):
    cfg = make_cfg(tmp_path)
    p = P.params_from_config(cfg)
    assert p[P.ParamId.VALVE_OPEN_TIME] == 255 and p[P.ParamId.CLEAN_ENABLE] == 0
    assert all(p[pid] == 50 for pid in P.FEED_SPEED_IDS[:9])
    assert P.ParamId.FEED_SPEED_10 not in p  # 第 10~12 路只有主控板有，阀板不发
    assert p[P.ParamId.NOZZLE_COUNT] == 64
    assert set(P.params_for_section(cfg, "valve")) == set(P.SECTION_PARAM_IDS["valve"])
    assert P.check_param_range(p) == []
    assert P.check_param_range({P.ParamId.VALVE_REBLOW: 51}) == [
        (P.ParamId.VALVE_REBLOW, 51, (0, 50))
    ]


def test_status_lenient_accepts_short_payload():
    """下位机只实现了对时需要的前几个字段：能解析，缺的按 0，气压按"无传感器"。"""
    full = P.StatusPayload(state=1, boot_id=7, mcu_time_rx=1000, host_time_echo=900, faults=4)
    raw = full.pack()
    assert P.StatusPayload.unpack_lenient(raw) == full
    short = P.StatusPayload.unpack_lenient(raw[: P.STATUS_MIN_LEN])
    assert (short.state, short.boot_id, short.mcu_time_rx, short.host_time_echo) == (
        1,
        7,
        1000,
        900,
    )
    assert short.faults == 0 and short.pressure == 0xFFFF and short.counters()["eject_rx"] == 0
    mid = P.StatusPayload.unpack_lenient(raw[:15])  # 带上了 faults
    assert mid.faults == 4 and mid.pressure == 0xFFFF
    with pytest.raises(P.ProtocolError):
        P.StatusPayload.unpack_lenient(raw[: P.STATUS_MIN_LEN - 1])


def test_frames_captured_from_real_valve_board():
    """2026-12-12 现场抓到的阀板心跳应答：校验是 VER~PAYLOAD 之和（不含帧头）。"""
    rx = bytes.fromhex(
        "AA 55 02 01 00 01 81 2A 00 00 01 38 02 9A 42 2C 01 CF BA 05 3D 00 00 00 00 00 00 FF FF"
        " 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 BC 05"
    )
    assert sum(rx[2:-2]) & 0xFFFF == 0x05BC and sum(rx[:-2]) & 0xFFFF != 0x05BC
    (fr,) = P.decode(rx)
    assert fr.cmd == P.Report.STATUS and fr.seq == 1 and len(fr.payload) == 42
    sp = P.StatusPayload.unpack(fr.payload[1:])
    assert fr.payload[0] == 0 and sp.state == P.McuState.RUNNING and sp.pressure == 0xFFFF
    assert sp.mcu_time_rx == 19677850 and sp.host_time_echo == 0x3D05BACF
    # 我们当时发出去的心跳（旧算法，把帧头也加进去了）在新规则下校验不过
    old_tx = bytes.fromhex("AA 55 02 01 00 01 01 04 00 CF BA 05 3D D3 02")
    assert P.decode(old_tx) == []
    assert P.encode(P.Cmd.HEARTBEAT, P.pack_heartbeat(0x3D05BACF), seq=1)[-2:] == bytes.fromhex(
        "D4 01"
    )
