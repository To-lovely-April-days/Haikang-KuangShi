"""整机主控板链路（docs/07 v2.0，主控板一方的 16 字节定长帧）。

帧的编解码和校验值、字节流切帧；``MainboardLink`` 对模拟主控板：连上后的全量下发、开关量和给料量
的翻译、软关机、气压去抖、应答丢失时重发、断线和恢复、主控板重启后恢复设置；以及总控的整机流程
接在这条链路上能走通。
"""

from __future__ import annotations

import threading
import time
from itertools import pairwise
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from oresorter.api.app import create_app
from oresorter.config import AppConfig, load
from oresorter.mcu import MainboardLink, SerialMcuLink, build_mcu_link
from oresorter.mcu import mainboard as MB
from oresorter.mcu import protocol as P
from oresorter.mcu.link import LinkEvent, McuDisconnected, McuNack
from tests.conftest import CONFIG_DIR, make_cfg
from tests.test_mcu_link import wait_for, wait_threads
from tests.test_service import build_ctx, svc_cfg, wait_until

API = "/api/v1"
FAST = {
    "poll_interval": 0.02,
    "refresh_interval": 0.2,
    "reply_timeout": 0.03,
    "offline_timeout": 0.2,
    "backoff_min": 0.02,
    "backoff_max": 0.1,
}
EXAMPLE = "A5 5A 00 00 00 01 41 01 02 03 04 05 CC AC FF FF"
"""主控板一方给的示例帧。"""


def hexs(b: bytes) -> str:
    return b.hex(" ").upper()


@pytest.fixture
def baseline():
    n = threading.active_count()
    yield n
    wait_threads(n)


def mb_cfg(tmp_path: Path, **over) -> AppConfig:
    return make_cfg(tmp_path, **{"system.mcu_profile": "mainboard", **over})


class Bench:
    """一条链路 + 一块模拟主控板 + 收到的事件。"""

    def __init__(self, cfg: AppConfig, **kw):
        self.board = MB.SimMainboard()
        self.link = MainboardLink(cfg, transport_factory=lambda: self.board, **{**FAST, **kw})
        self.events: list[LinkEvent] = []
        self.link.on_event(self.events.append)

    def kinds(self) -> list[str]:
        return [e.kind for e in self.events]

    def online(self) -> None:
        self.link.connect()
        assert wait_for(lambda: self.link.connected)

    def relay_frames(self) -> list[int]:
        return [f.data[0] for f in self.board.frames(MB.ADDR_RELAY)]


@pytest.fixture
def bench(tmp_path: Path, baseline):
    b = Bench(mb_cfg(tmp_path))
    yield b
    b.link.close()


# --------------------------------------------------------------------------------------
# 帧
# --------------------------------------------------------------------------------------


def test_example_frame_from_the_board_side():
    raw = bytes.fromhex(EXAMPLE)
    assert MB.crc16_xmodem(raw[:12]) == 0xCCAC  # 前 12 个字节，高字节在前
    assert MB.crc16_xmodem(b"123456789") == 0x31C3  # CRC-16/XMODEM 的标准检验值
    fr = MB.decode_frame(raw)
    assert (fr.addr, fr.seq, fr.data) == (MB.ADDR_PRESSURE, 0x41, bytes([1, 2, 3, 4, 5]))
    assert hexs(MB.encode_frame(MB.ADDR_PRESSURE, 0x41, bytes([1, 2, 3, 4, 5]))) == EXAMPLE


def test_layout_matches_the_final_table():
    """对方的最终协议表（KY_AImain261229）：帧头、站号、命令地址、命令序号、数据、CRC、帧尾。"""
    raw = MB.encode_frame(MB.ADDR_RELAY, 0x41, MB.relay_data(0x7F, 20))
    assert len(raw) == 16
    assert raw[0:2] == b"\xa5\x5a" and raw[2:4] == b"\x00\x00" == MB.STATION
    assert raw[4:6] == b"\x00\x04" and raw[6] == 0x41
    assert raw[7:12] == bytes([0x7F, 20, 0, 0, 0]) and raw[14:16] == b"\xff\xff"
    assert (MB.ADDR_PRESSURE, MB.ADDR_VIBRATOR, MB.ADDR_LIGHT, MB.ADDR_RELAY) == (1, 2, 3, 4)
    # bit6 物料灯  bit5 软关机  bit4 清灰  bit3 阀电源  bit2 备用灯光1  bit1 备用灯光2  bit0 振动器电源
    assert [1 << b for b in (6, 5, 4, 3, 2, 1, 0)] == [
        MB.RELAY_LIGHT,
        MB.RELAY_POWER_OFF,
        MB.RELAY_CLEAN,
        MB.RELAY_VALVE,
        MB.RELAY_SPARE_LIGHT_1,
        MB.RELAY_SPARE_LIGHT_2,
        MB.RELAY_FEEDER,
    ]
    assert bytes([0, 0, 0, 0, 1]) == MB.PRESSURE_DATA
    assert MB.vibrator_data(0x0C, 0x64) == bytes([0, 0x0C, 0, 0x64, 0])
    assert (MB.VIBRATOR_CHANNELS, MB.VIBRATOR_LEVEL_MAX) == (12, 100)


def test_frames_match_doc():
    """docs/07 §8 的示例帧。"""
    assert hexs(MB.encode_frame(MB.ADDR_PRESSURE, 0x41, MB.PRESSURE_DATA)) == (
        "A5 5A 00 00 00 01 41 00 00 00 00 01 5E 85 FF FF"
    )
    assert hexs(MB.encode_frame(MB.ADDR_PRESSURE, 0x41, bytes(5))) == (
        "A5 5A 00 00 00 01 41 00 00 00 00 00 4E A4 FF FF"
    )
    assert hexs(MB.encode_frame(MB.ADDR_PRESSURE, 0x41, bytes([0, 0, 0, 1, 1]))) == (
        "A5 5A 00 00 00 01 41 00 00 00 01 01 6D B4 FF FF"  # 关机开关按下，气压正常
    )
    assert hexs(MB.encode_frame(MB.ADDR_VIBRATOR, 0x42, MB.vibrator_data(3, 50))) == (
        "A5 5A 00 00 00 02 42 00 03 00 32 00 A0 ED FF FF"
    )
    on = MB.RELAY_LIGHT | MB.RELAY_VALVE | MB.RELAY_FEEDER
    assert hexs(MB.encode_frame(MB.ADDR_RELAY, 0x43, MB.relay_data(on))) == (
        "A5 5A 00 00 00 04 43 49 00 00 00 00 05 57 FF FF"
    )
    off = MB.RELAY_LIGHT | MB.RELAY_VALVE | MB.RELAY_POWER_OFF
    assert hexs(MB.encode_frame(MB.ADDR_RELAY, 0x44, MB.relay_data(off, 20))) == (
        "A5 5A 00 00 00 04 44 68 14 00 00 00 BE A5 FF FF"
    )


def test_bad_frames_are_rejected():
    raw = bytearray.fromhex(EXAMPLE)
    for i, why in ((0, "帧头"), (15, "帧尾"), (9, "CRC"), (12, "CRC")):
        bad = bytearray(raw)
        bad[i] ^= 0x01
        with pytest.raises(P.ProtocolError, match=why):
            MB.decode_frame(bytes(bad))
    with pytest.raises(P.ProtocolError):
        MB.decode_frame(bytes(raw[:15]))
    with pytest.raises(P.ProtocolError):
        MB.encode_frame(1, 0, b"\x00" * 4)
    with pytest.raises(P.ProtocolError):
        MB.encode_frame(1, 256, b"\x00" * 5)


def test_parser_cuts_frames_out_of_a_byte_stream():
    a = MB.encode_frame(MB.ADDR_RELAY, 1, MB.relay_data(0x49))
    b = MB.encode_frame(MB.ADDR_VIBRATOR, 2, bytes([0xA5, 0x5A, 0xFF, 0xFF, 0]))  # 数据里有帧头帧尾
    bad = bytearray(a)
    bad[8] ^= 0xFF
    stream = b"\x00\xa5\x13" + a + bytes(bad) + b"\xff\xff\xa5" + b
    p = MB.MbParser()
    got = []
    for i in range(0, len(stream), 5):  # 一次只来 5 个字节
        got += p.feed(stream[i : i + 5])
    assert [(f.addr, f.seq) for f in got] == [(MB.ADDR_RELAY, 1), (MB.ADDR_VIBRATOR, 2)]
    assert got[1].data == bytes([0xA5, 0x5A, 0xFF, 0xFF, 0])
    assert p.bad_frames >= 1 and p.last_bad == bytes(bad)


# --------------------------------------------------------------------------------------
# 链路
# --------------------------------------------------------------------------------------


def test_build_picks_mainboard_link_for_serial(tmp_path: Path):
    cfg = mb_cfg(tmp_path, **{"system.mcu_kind": "serial", "system.mcu_baudrate": 115200})
    link = build_mcu_link(cfg)
    assert isinstance(link, MainboardLink) and link.baudrate == 115200
    assert isinstance(
        build_mcu_link(make_cfg(tmp_path, **{"system.mcu_kind": "serial"})), SerialMcuLink
    )
    assert link.supports(P.Cmd.SET_PARAM) and link.supports(P.Cmd.POWER_OFF)
    assert not link.supports(P.Cmd.EJECT) and not link.supports(P.Cmd.VALVE_TEST_CYCLE)
    with pytest.raises(ValueError, match="12 路"):
        mb_cfg(tmp_path, **{"system.feeder_count": 13, "feed.speeds": [50] * 13})
    cfg12 = mb_cfg(tmp_path, **{"system.feeder_count": 12, "feed.speeds": [40] * 12})
    assert len(P.params_from_config(cfg12)) == 13  # 12 路给料量 + 气压门槛
    # 阀板（docs/04）只定义了 9 路：路数配得再多也只发前 9 路
    full = make_cfg(tmp_path, **{"system.feeder_count": 12, "feed.speeds": [40] * 12})
    assert P.ParamId.FEED_SPEED_10 not in P.params_from_config(full)


def test_connect_polls_pressure_and_pushes_everything(bench: Bench):
    bench.online()
    board, link = bench.board, bench.link
    assert bench.kinds()[0] == "connected"
    # 连上后给料量按配置全量下发（默认 9 路、各 50），继电器全关
    assert wait_for(lambda: board.levels == dict.fromkeys(range(1, 10), 50))
    assert wait_for(lambda: bench.relay_frames()[:1] == [0])
    assert all(f.data == MB.PRESSURE_DATA for f in board.frames(MB.ADDR_PRESSURE))
    # 命令序号每帧加 1，从 0x41 起，到 0xFF 回 0x00
    assert wait_for(lambda: len(board.received) > 300, timeout=10)
    seqs = [f.seq for f in board.received]
    assert seqs[0] == 0x41
    assert all((b - a) & 0xFF == 1 for a, b in pairwise(seqs))
    st = link.status
    assert st.connected and st.fault_codes == [] and st.pressure is None and st.rtt_ms is not None
    info = link.debug_info()
    assert info["kind"] == "mainboard" and info["link"]["timeouts"] == 0
    # 调试页的收发记录：周期性的重发和气压轮询不记，气压结果只在变化时记一条
    assert [f["cmd"] for f in info["frames"]] == ["读气压"]
    assert (
        info["frames"][0]["hex"].startswith("A5 5A 00 00 00 01")
        and info["frames"][0]["dir"] == "rx"
    )
    link.set_params({P.ParamId.LIGHT_ON: 1})
    tail = link.debug_info()["frames"][-2:]
    assert [(f["dir"], f["cmd"]) for f in tail] == [("tx", "继电器"), ("rx", "继电器")]
    assert tail[0]["hex"] == tail[1]["hex"] and tail[0]["hex"].startswith("A5 5A 00 00 00 04")


def test_outputs_become_relay_bits_and_levels(bench: Bench):
    bench.online()
    board, link = bench.board, bench.link
    ack = link.set_params(
        {P.ParamId.VALVE_SUPPLY_ON: 1, P.ParamId.LIGHT_ON: 1, P.ParamId.PRESSURE_LOW: 4500}
    )
    assert ack.ok and board.relay == MB.RELAY_VALVE | MB.RELAY_LIGHT
    link.set_params({P.ParamId.FEEDER_ON: 1})
    assert board.relay == MB.RELAY_VALVE | MB.RELAY_LIGHT | MB.RELAY_FEEDER
    link.set_params({P.ParamId.CLEAN_ON: 1, P.ParamId.FEEDER_ON: 0})
    assert board.relay == MB.RELAY_VALVE | MB.RELAY_LIGHT | MB.RELAY_CLEAN
    link.set_params({P.ParamId.CLEAN_ON: 0})
    assert board.relay == MB.RELAY_VALVE | MB.RELAY_LIGHT
    # 继电器帧的 A2~A5 平时都是 0
    assert all(f.data[1:] == bytes(4) for f in board.frames(MB.ADDR_RELAY))

    link.set_params({P.ParamId.FEED_SPEED_1: 0, P.ParamId.FEED_SPEED_12: 100})
    assert board.levels[1] == 0 and board.levels[12] == 100
    # 通过 v0.2 的指令码进来也一样
    link.send(P.Cmd.SET_PARAM, P.pack_set_param({P.ParamId.FEED_SPEED_2: 7}))
    assert board.levels[2] == 7
    assert link.send(P.Cmd.RUN).ok and link.send(P.Cmd.VALVE_RESET).ok  # 主控板没有的指令
    link.send_eject([])

    with pytest.raises(McuNack) as e:
        link.set_params({P.ParamId.FEED_SPEED_3: 101})
    assert e.value.result == P.AckResult.OUT_OF_RANGE and board.levels[3] == 50
    assert link.debug_info()["link"]["ignored_params"] == 1  # 气压门槛：主控板只有开关量


def test_power_off_sets_the_relay_once(bench: Bench):
    bench.online()
    board, link = bench.board, bench.link
    link.set_params({P.ParamId.VALVE_SUPPLY_ON: 1, P.ParamId.LIGHT_ON: 1})
    for bad in (9, 61):
        with pytest.raises(P.ProtocolError):
            link.power_off(bad)
    assert board.power_off_delay is None
    assert link.power_off(20).ok
    assert board.power_off_delay == 20
    assert board.relay == MB.RELAY_VALVE | MB.RELAY_LIGHT | MB.RELAY_POWER_OFF
    last = board.frames(MB.ADDR_RELAY)[-1]
    assert last.data == bytes([0x68, 20, 0, 0, 0])
    # 之后不再重发继电器指令（免得主控板重新计时），气压照常读
    n_relay, n_all = len(board.frames(MB.ADDR_RELAY)), len(board.received)
    time.sleep(FAST["refresh_interval"] * 3)
    assert len(board.frames(MB.ADDR_RELAY)) == n_relay and len(board.received) > n_all


def test_pressure_is_debounced(tmp_path: Path, baseline):
    bench = Bench(mb_cfg(tmp_path), pressure_low_count=3, pressure_ok_count=6)
    try:
        bench.online()
        board, link = bench.board, bench.link
        low = int(P.EventCode.LOW_PRESSURE)
        assert link.status.fault_codes == []
        n = len(board.frames(MB.ADDR_PRESSURE))
        board.pressure_ok = False
        assert wait_for(lambda: link.status.fault_codes == [low])
        assert len(board.frames(MB.ADDR_PRESSURE)) - n >= 3
        assert link.status.faults == ["气压低"]
        n = len(board.frames(MB.ADDR_PRESSURE))
        board.pressure_ok = True
        assert wait_for(lambda: link.status.fault_codes == [])
        assert len(board.frames(MB.ADDR_PRESSURE)) - n >= 6
        faults = [(e.data["code"], e.data["active"]) for e in bench.events if e.kind == "fault"]
        assert faults == [(low, True), (low, False)]
    finally:
        bench.link.close()


def test_single_low_reading_does_not_trip(tmp_path: Path, baseline):
    bench = Bench(mb_cfg(tmp_path), pressure_low_count=3)
    try:
        bench.online()
        board, link = bench.board, bench.link
        orig = board.write
        flip = {"n": 0}

        def write(data: bytes) -> None:
            fr = MB.decode_frame(data)
            if fr.addr == MB.ADDR_PRESSURE:
                flip["n"] += 1
                board.pressure_ok = flip["n"] % 3 != 0  # 每三次里有一次读到不足
            orig(data)

        board.write = write  # type: ignore[method-assign]
        assert wait_for(lambda: flip["n"] > 30)
        assert link.status.fault_codes == [] and "fault" not in bench.kinds()
    finally:
        bench.link.close()


def test_shutdown_switch_is_reported_once_it_has_been_seen_released(tmp_path: Path, baseline):
    req = int(P.EventCode.SHUTDOWN_REQUEST)
    # 一连上开关就在按下的位置：不算关机请求（否则每次上电都会马上又关机）
    bench = Bench(mb_cfg(tmp_path))
    try:
        bench.board.shutdown_key = True
        bench.online()
        board, link = bench.board, bench.link
        n = len(board.frames(MB.ADDR_PRESSURE))
        assert wait_for(lambda: len(board.frames(MB.ADDR_PRESSURE)) >= n + 10)
        assert link.status.fault_codes == []
        info = link.debug_info()
        assert info["shutdown_key_raw"] == 1 and not info["shutdown_key_armed"]
        # 松开过之后再按下：连续读到 2 次才算（开关是自复位的，按不了多久），之后一直保持
        board.shutdown_key = False
        assert wait_for(lambda: link.debug_info()["shutdown_key_armed"])
        n = len(board.frames(MB.ADDR_PRESSURE))
        board.shutdown_key = True
        assert wait_for(lambda: link.status.fault_codes == [req])
        assert len(board.frames(MB.ADDR_PRESSURE)) - n >= 2
        assert link.status.faults == ["关机键已按下"]
        board.shutdown_key = False
        time.sleep(0.2)
        assert link.status.fault_codes == [req]
        # 气压不足和关机请求可以同时报
        board.pressure_ok = False
        assert wait_for(lambda: link.status.fault_codes == [int(P.EventCode.LOW_PRESSURE), req])
    finally:
        bench.link.close()


def test_one_stray_pressed_reading_is_not_a_shutdown(tmp_path: Path, baseline):
    bench = Bench(mb_cfg(tmp_path))
    try:
        bench.online()
        board, link = bench.board, bench.link
        orig = board.write
        seen = {"n": 0}

        def write(data: bytes) -> None:
            if MB.decode_frame(data).addr == MB.ADDR_PRESSURE:
                seen["n"] += 1
                board.shutdown_key = seen["n"] % 4 == 0  # 每四次里单独有一次读到按下
            orig(data)

        board.write = write  # type: ignore[method-assign]
        assert wait_for(lambda: seen["n"] > 40)
        assert link.status.fault_codes == []
    finally:
        bench.link.close()


def test_refresh_is_spread_out_so_pressure_polling_stays_even(tmp_path: Path, baseline):
    """重发设置不能把读气压挤得忽快忽慢：相邻两次读气压之间最多夹两帧别的。"""
    cfg = mb_cfg(tmp_path, **{"system.feeder_count": 12, "feed.speeds": [40] * 12})
    bench = Bench(cfg, poll_interval=0.02, refresh_interval=0.2)
    try:
        bench.online()
        board = bench.board
        assert wait_for(lambda: len(board.frames(MB.ADDR_RELAY)) >= 4, timeout=5)
        addrs = [f.addr for f in board.received]
        first = addrs.index(MB.ADDR_RELAY)  # 刚连上那一口气全发的不算
        tail = addrs[first + 13 :]
        gap = worst = 0
        for a in tail:
            gap = 0 if a == MB.ADDR_PRESSURE else gap + 1
            worst = max(worst, gap)
        assert worst <= 2
        # 一遍之内每一路都发到了
        assert board.levels == dict.fromkeys(range(1, 13), 40)
        vib = [int.from_bytes(f.data[:2], "big") for f in board.frames(MB.ADDR_VIBRATOR)]
        assert set(vib[-12:]) == set(range(1, 13))
    finally:
        bench.link.close()


def test_lost_or_broken_reply_is_resent_with_a_new_seq(bench: Bench):
    bench.online()
    board, link = bench.board, bench.link
    time.sleep(0.05)
    board.drop_replies = 1
    ack = link.set_params({P.ParamId.VALVE_SUPPLY_ON: 1})
    assert ack.ok and board.relay == MB.RELAY_VALVE
    board.corrupt_replies = 1
    ack = link.set_params({P.ParamId.LIGHT_ON: 1})
    assert ack.ok and board.relay == MB.RELAY_VALVE | MB.RELAY_LIGHT
    info = link.debug_info()
    assert info["link"]["timeouts"] >= 2 and info["link"]["bad_frames"] >= 1
    assert info["last_bad_frame_hex"].startswith("A5 5A")
    seqs = [f.seq for f in board.received]
    assert len(set(seqs[-50:])) == len(seqs[-50:])  # 重发用的是新序号
    assert link.connected and "disconnected" not in bench.kinds()


def test_silence_means_offline_and_feeder_stays_off_after_recovery(bench: Bench):
    bench.online()
    board, link = bench.board, bench.link
    on = {P.ParamId.VALVE_SUPPLY_ON: 1, P.ParamId.LIGHT_ON: 1}
    link.set_params({**on, P.ParamId.FEEDER_ON: 1, P.ParamId.CLEAN_ON: 1})
    assert board.relay == MB.RELAY_VALVE | MB.RELAY_LIGHT | MB.RELAY_FEEDER | MB.RELAY_CLEAN

    board.silent = True
    assert wait_for(lambda: not link.connected)
    assert wait_for(lambda: "disconnected" in bench.kinds())
    assert link.status.connected is False and link.status.fault_codes == []
    with pytest.raises(McuDisconnected):
        link.set_params({P.ParamId.FEEDER_ON: 1})
    with pytest.raises(McuDisconnected):
        link.power_off(20)

    board.relay &= ~MB.RELAY_SAFE_OFF  # 主控板 1 秒收不到指令，自己关了清灰和供料
    n = len(board.frames(MB.ADDR_RELAY))
    board.silent = False
    assert wait_for(lambda: link.connected)
    assert bench.kinds().count("connected") == 2 and link.status.reconnects == 1
    assert wait_for(lambda: len(board.frames(MB.ADDR_RELAY)) >= n + 3)
    # 恢复后重发的继电器指令里，阀电源和物料灯照旧，供料和清灰保持关
    assert set(bench.relay_frames()[n:]) == {MB.RELAY_VALVE | MB.RELAY_LIGHT}
    assert board.relay == MB.RELAY_VALVE | MB.RELAY_LIGHT


def test_settings_come_back_after_the_board_reboots(bench: Bench):
    bench.online()
    board, link = bench.board, bench.link
    want = MB.RELAY_VALVE | MB.RELAY_LIGHT | MB.RELAY_FEEDER
    link.set_params(
        {
            P.ParamId.VALVE_SUPPLY_ON: 1,
            P.ParamId.LIGHT_ON: 1,
            P.ParamId.FEEDER_ON: 1,
            P.ParamId.FEED_SPEED_4: 80,
        }
    )
    board.reboot()  # 主控板断电又上电：全部归零，但通讯没断
    assert board.relay == 0 and board.levels == {}
    assert wait_for(lambda: board.relay == want and board.levels.get(4) == 80)
    assert board.levels[1] == 50 and link.connected
    assert "disconnected" not in bench.kinds()


def test_polling_keeps_the_board_watchdog_quiet(tmp_path: Path, baseline):
    """用默认的节拍跑 1.5 秒：主控板的 1 秒看门狗不能动作。"""
    board = MB.SimMainboard()
    link = MainboardLink(mb_cfg(tmp_path), transport_factory=lambda: board)
    try:
        link.connect()
        assert wait_for(lambda: link.connected)
        link.set_params({P.ParamId.FEEDER_ON: 1, P.ParamId.CLEAN_ON: 1})
        time.sleep(1.5)
        board.tick()
        assert board.watchdog_trips == 0
        assert board.relay == MB.RELAY_FEEDER | MB.RELAY_CLEAN
        polls = len(board.frames(MB.ADDR_PRESSURE))
        assert 10 <= polls <= 20  # 每 0.1 秒读一次气压
    finally:
        link.close()


def test_port_that_cannot_open_is_retried(tmp_path: Path, baseline):
    board = MB.SimMainboard()
    fails = {"n": 3}

    def factory():
        if fails["n"] > 0:
            fails["n"] -= 1
            raise OSError("没有这个串口")
        return board

    link = MainboardLink(mb_cfg(tmp_path), transport_factory=factory, **FAST)
    try:
        link.connect()
        assert not link.connected
        with pytest.raises(McuDisconnected):
            link.set_params({P.ParamId.LIGHT_ON: 1})
        assert wait_for(lambda: link.connected, timeout=5)
        assert fails["n"] == 0
    finally:
        link.close()
    assert not link.connected
    link.close()  # 再关一次不出错


# --------------------------------------------------------------------------------------
# 总控的整机流程接在这条链路上
# --------------------------------------------------------------------------------------


@pytest.fixture
def master(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    board = MB.SimMainboard()

    def build(cfg: AppConfig):
        return MainboardLink(
            cfg,
            transport_factory=lambda: board,
            **{**FAST, "poll_interval": 0.05, "offline_timeout": 0.4},
        )

    monkeypatch.setattr("oresorter.runtime.context.build_mcu_link", build)
    over = {
        "fleet.role": "master",
        "system.mcu_profile": "mainboard",
        "machine.clean_gap_s": 0.0,
        "machine.selftest_on_boot": False,
        "machine.power_off_wait_s": 0.0,
        "clean.time": 0,
        "clean.count": 2,
    }
    ctx = build_ctx(svc_cfg(tmp_path / "master", **over))
    with TestClient(create_app(ctx)) as tc:
        wait_until(lambda: tc.get(f"{API}/machine").json()["mainboard"]["connected"])
        yield tc, board, ctx


def test_machine_drives_the_real_frames(master):
    tc, board, _ctx = master
    base = MB.RELAY_VALVE | MB.RELAY_LIGHT
    # 连上后：喷阀气源开、物料灯亮、给料和清灰关；给料量按配置
    wait_until(lambda: board.relay == base)
    assert board.levels == dict.fromkeys(range(1, 10), 50)
    doc = tc.get(f"{API}/machine").json()
    assert doc["mainboard"] == {"connected": True, "pressure_low": False, "pressure_kpa": None}
    assert not any(f["key"].startswith("mainboard") for f in doc["faults"])

    r = tc.post(f"{API}/machine/outputs", json={"feeder": True})
    assert r.status_code == 200 and r.json()["mcu_ack"] is True
    assert board.relay == base | MB.RELAY_FEEDER
    assert tc.put(f"{API}/params/feed", json={"speeds": [30] * 9}).status_code == 200
    wait_until(lambda: board.levels == dict.fromkeys(range(1, 10), 30))
    assert board.relay == base | MB.RELAY_FEEDER  # 保存设置不会把手动打开的给料关掉
    assert tc.post(f"{API}/machine/outputs", json={"feeder": False}).status_code == 200

    # 清灰：clean.count = 2，清灰继电器开、关各两次
    n = len(board.frames(MB.ADDR_RELAY))
    assert tc.post(f"{API}/machine/clean").status_code == 200
    wait_until(lambda: (tc.get(f"{API}/machine").json()["last"] or {}).get("action") == "clean")
    bits = [bool(f.data[0] & MB.RELAY_CLEAN) for f in board.frames(MB.ADDR_RELAY)[n:]]
    edges = [b for i, b in enumerate(bits) if i == 0 or bits[i - 1] != b]
    assert edges in ([True, False, True, False], [False, True, False, True, False])

    # 气压不足：不能运行
    board.pressure_ok = False
    wait_until(lambda: tc.get(f"{API}/machine").json()["blocked_by"] == "气压不足")
    doc = tc.get(f"{API}/machine").json()
    assert doc["mainboard"]["pressure_low"] and not doc["can_start"]
    board.pressure_ok = True
    wait_until(lambda: tc.get(f"{API}/machine").json()["can_start"])


def test_machine_recovers_with_feeder_off(master):
    tc, board, _ctx = master
    base = MB.RELAY_VALVE | MB.RELAY_LIGHT
    wait_until(lambda: board.relay == base)
    assert tc.post(f"{API}/machine/outputs", json={"feeder": True}).status_code == 200
    board.silent = True
    wait_until(lambda: not tc.get(f"{API}/machine").json()["mainboard"]["connected"])
    wait_until(
        lambda: any(
            f["key"] == "mainboard:OFFLINE" for f in tc.get(f"{API}/machine").json()["faults"]
        )
    )
    board.relay &= ~MB.RELAY_SAFE_OFF
    n = len(board.frames(MB.ADDR_RELAY))
    board.silent = False
    wait_until(lambda: tc.get(f"{API}/machine").json()["mainboard"]["connected"])
    wait_until(lambda: len(board.frames(MB.ADDR_RELAY)) >= n + 3)
    assert {f.data[0] for f in board.frames(MB.ADDR_RELAY)[n:]} == {base}
    assert tc.get(f"{API}/machine").json()["outputs"]["feeder"] is False


def test_machine_shuts_down_on_the_red_switch(master):
    tc, board, _ctx = master
    base = MB.RELAY_VALVE | MB.RELAY_LIGHT
    wait_until(lambda: board.relay == base)
    board.shutdown_key = True  # 设备上的红色开关
    wait_until(lambda: board.power_off_delay is not None, timeout=20)
    assert board.power_off_delay == 20 and board.relay == base | MB.RELAY_POWER_OFF
    last = tc.get(f"{API}/machine").json()["last"]
    assert last["action"] == "shutdown" and last["message"] == "设备上的关机键"


def test_machine_shutdown_sends_soft_power_off(master):
    tc, board, _ctx = master
    base = MB.RELAY_VALVE | MB.RELAY_LIGHT
    wait_until(lambda: board.relay == base)
    assert tc.post(f"{API}/machine/shutdown").status_code == 200
    wait_until(lambda: board.power_off_delay is not None, timeout=20)
    assert board.power_off_delay == 20 and board.relay == base | MB.RELAY_POWER_OFF


def test_shipped_master_config_reports_a_missing_board(tmp_path: Path, caplog):
    """现场用的 config/master.yaml：没接主控板就要显示不在线，不能连到内置的模拟主控板上。"""
    cfg = load(CONFIG_DIR / "master.yaml")
    assert (cfg.system.mcu_kind, cfg.system.mcu_profile) == ("serial", "mainboard")
    assert cfg.system.mcu_baudrate == 115200
    cfg.system.data_dir = tmp_path / "data"
    cfg.system.mcu_serial_port = str(tmp_path / "ttyUSB0")  # 这个串口不存在
    cfg.machine.selftest_on_boot = False
    ctx = build_ctx(cfg)
    assert isinstance(ctx.mcu, MainboardLink)
    with TestClient(create_app(ctx)) as tc:
        wait_until(lambda: tc.get(f"{API}/machine").json()["faults"])
        time.sleep(1.2)  # 期间重试过几次
        doc = tc.get(f"{API}/machine").json()
    assert doc["mainboard"] == {"connected": False, "pressure_low": False, "pressure_kpa": None}
    assert [f["key"] for f in doc["faults"]] == ["mainboard:OFFLINE"] and doc["need_confirm"]
    assert sum("主控板串口打不开" in r.getMessage() for r in caplog.records) == 1
