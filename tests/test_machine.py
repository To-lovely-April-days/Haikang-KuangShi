"""整机流程（总控 + 主控板，docs/03 §15、docs/07）与按层操作（docs/03 §14）。

搭法同 test_fleet：同一进程里一台总控 + 两个分选盒子，总控的 HTTP 请求按主机名转给对应盒子；
总控的主控板用程序内置的模拟下位机（``mcu_profile = "mainboard"``）。
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from oresorter.api.app import create_app
from oresorter.mcu import protocol as P
from oresorter.mcu.mock import MockMcuLink
from tests.test_fleet import Fleet
from tests.test_service import (  # noqa: F401 —— trained_model_dir 是 fixture
    build_ctx,
    svc_cfg,
    trained_model_dir,
    wait_until,
)

API = "/api/v1"


class Rig(Fleet):
    """总控的查询线程会和测试同时访问盒子，所以测试直接访问盒子时也要拿同一把锁。"""

    def box(self, name: str, method: str, path: str, **kw):
        with self.locks[name]:
            return self.boxes[name].request(method, API + path, **kw)

    @property
    def machine(self):
        return self.master.ctx.machine  # type: ignore[union-attr]

    @property
    def board(self):
        """模拟主控板的内部状态。"""
        mcu = self.master.ctx.mcu  # type: ignore[union-attr]
        assert isinstance(mcu, MockMcuLink)
        return mcu

    def state(self) -> dict:
        return self.master.get(f"{API}/machine").json()  # type: ignore[union-attr]

    def wait_state(self, state: str, timeout: float = 20.0) -> dict:
        wait_until(lambda: self.state()["state"] == state, timeout=timeout, step=0.05)
        return self.state()

    def wait_last(self, action: str, timeout: float = 30.0) -> dict:
        def done() -> bool:
            last = self.state()["last"]
            return bool(last and last["action"] == action)

        wait_until(done, timeout=timeout, step=0.05)
        return self.state()["last"]

    def param(self, pid: int) -> int:
        return self.board.model.params[pid]


@pytest.fixture
def rig(tmp_path: Path, trained_model_dir: Path):  # noqa: F811
    """总控（连模拟主控板）+ box1（模型 1 已部署，能运行）+ box2（没有模型，不能运行）。"""
    f = Rig()
    stack = []
    try:
        for name, deployed in (("box1", True), ("box2", False)):
            ctx = build_ctx(
                svc_cfg(tmp_path / name),
                trained_model_dir if deployed else None,
                deployed=deployed,
            )
            tc = TestClient(create_app(ctx))
            tc.__enter__()
            stack.append(tc)
            tc.ctx = ctx  # type: ignore[attr-defined]
            f.boxes[name] = tc
            f.locks[name] = threading.Lock()
        over = {
            "fleet.role": "master",
            "system.mcu_profile": "mainboard",
            "machine.feed_on_wait_s": 0.2,
            "machine.feed_off_wait_s": 0.2,
            "machine.clean_gap_s": 0.0,
            "machine.selftest_interval_ms": 20,
            "machine.selftest_wait_boxes_s": 0.0,
            "machine.box_shutdown_timeout_s": 5.0,
            "machine.power_off_wait_s": 0.0,
            "clean.time": 0,
            "clean.count": 2,
        }
        mctx = build_ctx(svc_cfg(tmp_path / "master", **over))
        mctx.fleet.transport = f.transport
        f.master = TestClient(create_app(mctx))
        f.master.__enter__()
        stack.append(f.master)
        f.master.ctx = mctx  # type: ignore[attr-defined]
        yield f
    finally:
        for tc in reversed(stack):
            tc.__exit__(None, None, None)


def roster(f: Rig, *, with_offline: bool = False) -> TestClient:
    m = f.master
    assert m is not None
    boxes = [(1, "box1", "upper"), (2, "box2", "upper")]
    if with_offline:
        boxes.append((9, "box9", "lower"))
    for i, host, layer in boxes:
        r = m.put(f"{API}/fleet/boxes/{i}", json={"host": host, "layer": layer})
        assert r.status_code == 200, r.text
    # 等总控查到这些盒子的状态（故障表靠它）
    want = {i for i, _h, _l in boxes}
    wait_until(
        lambda: {d["id"] for d in f.machine._boxes if d["configured"]} >= want
        and f.machine._boxes_known,
        timeout=15.0,
    )
    return m


def err(r) -> dict:
    return r.json()["error"]


# --------------------------------------------------------------------------------------
# 程序内部表示主控板输出用的指令和参数（模拟主控板按它应答；线上的帧见 test_mainboard）
# --------------------------------------------------------------------------------------


def hexs(b: bytes) -> str:
    return b.hex(" ").upper()


def test_mainboard_frames_match_doc():
    assert hexs(P.encode(P.Cmd.SET_PARAM, P.pack_set_param({P.ParamId.FEEDER_ON: 1}), seq=1)) == (
        "AA 55 02 01 00 01 20 07 00 01 32 00 01 00 00 00 5F 00"
    )
    assert hexs(P.encode(P.Cmd.SET_PARAM, P.pack_set_param({P.ParamId.CLEAN_ON: 1}), seq=3)) == (
        "AA 55 02 03 00 01 20 07 00 01 33 00 01 00 00 00 62 00"
    )
    assert hexs(P.encode(P.Cmd.POWER_OFF, P.pack_power_off(20), seq=4)) == (
        "AA 55 02 04 00 01 13 01 00 14 2F 00"
    )
    for bad in (9, 61, True, 20.0):
        with pytest.raises(P.ProtocolError):
            P.pack_power_off(bad)  # type: ignore[arg-type]
    st = P.StatusPayload(boot_id=0x5A01, host_time_echo=0x1234, faults=1 << 17)
    assert st.fault_codes() == [int(P.EventCode.SHUTDOWN_REQUEST)]
    assert hexs(P.encode(0x81, bytes([0]) + st.pack(), seq=2)).endswith("51 03")


def test_mainboard_profile_sends_only_its_commands(rig: Rig):
    mcu = rig.board
    assert mcu.supports(P.Cmd.HEARTBEAT) and mcu.supports(P.Cmd.SET_PARAM)
    assert mcu.supports(P.Cmd.POWER_OFF)
    assert not mcu.supports(P.Cmd.RUN) and not mcu.supports(P.Cmd.EJECT)
    # 配置里来的只有流量和气压门槛；供料、清灰这些是流程状态，不能跟着"保存设置"发出去
    params = P.params_from_config(rig.master.ctx.cfg)
    assert set(params) == {*P.FEED_SPEED_IDS[:9], P.ParamId.PRESSURE_LOW}  # 配置里是 9 路
    # 开机：喷阀开、给料关、清灰关、灯亮
    wait_until(lambda: rig.param(P.ParamId.VALVE_SUPPLY_ON) == 1)
    assert rig.param(P.ParamId.FEEDER_ON) == 0 and rig.param(P.ParamId.CLEAN_ON) == 0
    assert rig.param(P.ParamId.LIGHT_ON) == 1
    out = rig.state()["outputs"]
    assert out == {"valve": True, "feeder": False, "clean": False, "light": True}


def test_machine_needs_master(rig: Rig):
    assert rig.box("box1", "GET", "/machine").json() == {"enabled": False}
    for path in ("/machine/start", "/machine/stop", "/machine/clean", "/machine/shutdown"):
        assert rig.box("box1", "POST", path).status_code == 409
    assert rig.box("box1", "GET", "/machine/faults").status_code == 409
    assert rig.box("box1", "GET", "/fleet/layers/upper/params").status_code == 409


# --------------------------------------------------------------------------------------
# 运行 / 停止
# --------------------------------------------------------------------------------------


def test_run_then_stop_in_order(rig: Rig):
    m = roster(rig, with_offline=True)
    wait_until(lambda: rig.state()["need_confirm"])  # 故障表每 0.2 秒刷新一次
    doc = rig.state()
    assert doc["state"] == "idle" and doc["can_start"]
    assert [f["key"] for f in doc["faults"]] == ["box9:OFFLINE"]

    # 有盒子掉线：不带确认 → 409，把故障带回来给界面弹窗
    r = m.post(f"{API}/machine/start")
    assert r.status_code == 409 and err(r)["detail"]["reasons"] == ["NEED_CONFIRM"]
    assert err(r)["detail"]["faults"][0]["text"] == "盒子不在线"
    assert rig.state()["state"] == "idle"

    r = m.post(f"{API}/machine/start", json={"force": True})
    assert r.status_code == 200 and r.json() == {"accepted": True, "state": "starting"}
    # 启动途中不能再点运行
    assert m.post(f"{API}/machine/start", json={"force": True}).status_code == 409
    doc = rig.wait_state("running")
    assert rig.param(P.ParamId.FEEDER_ON) == 1 and doc["outputs"]["feeder"]
    assert rig.box("box1", "GET", "/state").json()["run_state"] == "running"
    last = doc["last"]
    assert last["action"] == "start" and last["ok"]
    assert sorted(b["id"] for b in last["failed_boxes"]) == [2, 9]  # 没模型的、连不上的
    assert doc["run"]["elapsed_s"] is not None and doc["phase"] is None

    assert m.post(f"{API}/machine/stop").json()["accepted"]
    doc = rig.wait_state("idle")
    assert rig.param(P.ParamId.FEEDER_ON) == 0 and not doc["outputs"]["feeder"]
    assert rig.box("box1", "GET", "/state").json()["run_state"] == "stopped"
    assert doc["last"]["action"] == "stop" and not doc["last"]["auto"]

    # 供料是在盒子跑起来之后才开的、在盒子停下之前就关了
    feeds = [
        P.unpack_set_param(p)[P.ParamId.FEEDER_ON]
        for c, p in rig.board.sent_log
        if c == P.Cmd.SET_PARAM and P.ParamId.FEEDER_ON in P.unpack_set_param(p)
    ]
    assert feeds[-2:] == [1, 0]


def test_start_fails_when_no_box_can_run(rig: Rig):
    m = rig.master
    assert m.put(f"{API}/fleet/boxes/2", json={"host": "box2", "layer": "upper"}).status_code == 200
    wait_until(lambda: any(d["id"] == 2 and d["online"] for d in rig.machine._boxes), timeout=15)
    assert m.post(f"{API}/machine/start").status_code == 200
    last = rig.wait_last("start")
    assert not last["ok"] and last["failed_boxes"][0]["id"] == 2
    assert rig.state()["state"] == "idle" and rig.param(P.ParamId.FEEDER_ON) == 0


def test_pressure_low_blocks_and_stops(rig: Rig):
    m = roster(rig)
    rig.board.inject_fault(P.EventCode.LOW_PRESSURE)
    wait_until(lambda: not rig.state()["can_start"])
    doc = rig.state()
    assert doc["blocked_by"] == "气压不足" and doc["mainboard"]["pressure_low"]
    assert not doc["need_confirm"]
    for body in ({}, {"force": True}):  # 气压不足不能靠"确认"绕过去
        r = m.post(f"{API}/machine/start", json=body)
        assert r.status_code == 409 and err(r)["detail"]["reasons"] == ["BLOCKED"]
    assert m.post(f"{API}/machine/outputs", json={"feeder": True}).status_code == 409

    rig.board.inject_fault(P.EventCode.LOW_PRESSURE, active=False)
    wait_until(lambda: rig.state()["can_start"])
    assert m.post(f"{API}/machine/start").status_code == 200
    rig.wait_state("running")

    rig.board.inject_fault(P.EventCode.LOW_PRESSURE)  # 运行中气压不足：自动按停止的顺序停下
    doc = rig.wait_state("idle")
    assert doc["last"]["action"] == "stop" and doc["last"]["auto"]
    assert doc["last"]["message"] == "气压不足"
    assert rig.param(P.ParamId.FEEDER_ON) == 0
    assert rig.box("box1", "GET", "/state").json()["run_state"] == "stopped"

    faults = m.get(f"{API}/machine/faults").json()
    assert faults["active"] == 1 and faults["items"][0]["text"] == "气压不足"
    assert faults["items"][0]["until"] is None
    rig.board.inject_fault(P.EventCode.LOW_PRESSURE, active=False)
    wait_until(lambda: m.get(f"{API}/machine/faults").json()["active"] == 0)
    items = m.get(f"{API}/machine/faults").json()["items"]
    assert len(items) == 2 and all(i["until"] for i in items)  # 两次气压不足都留在历史里
    assert m.get(f"{API}/machine/faults", params={"active": True}).json()["items"] == []


def test_run_without_mainboard_after_confirming(rig: Rig):
    m = roster(rig)
    rig.board.set_offline(True)
    wait_until(lambda: rig.state()["need_confirm"])
    doc = rig.state()
    assert not doc["mainboard"]["connected"] and doc["can_start"]
    r = m.post(f"{API}/machine/start")
    assert r.status_code == 409 and err(r)["detail"]["reasons"] == ["NEED_CONFIRM"]
    assert [f["key"] for f in err(r)["detail"]["faults"]] == ["mainboard:OFFLINE"]

    # 确认后：盒子照常分选，不开供料，也不会因为主控板不在线又自己停下
    assert m.post(f"{API}/machine/start", json={"force": True}).status_code == 200
    doc = rig.wait_state("running")
    assert doc["last"]["ok"] and doc["last"]["message"] == "主控板不在线，总控没有打开供料"
    assert doc["outputs"]["feeder"] is False
    rig.machine._next_clean = 0.0  # 自动清灰到点：清不了，不为它停分选
    time.sleep(1.0)
    assert rig.state()["state"] == "running" and rig.state()["last"]["action"] == "start"
    assert rig.box("box1", "GET", "/state").json()["run_state"] == "running"
    r = m.post(f"{API}/machine/outputs", json={"feeder": True})
    assert r.status_code != 200 and err(r)["code"] == "DEVICE_OFFLINE"

    # 主控板接上了：供料不会自己打开，要人来开；之后再断线就照常停下
    rig.board.set_offline(False)
    wait_until(lambda: rig.param(P.ParamId.VALVE_SUPPLY_ON) == 1)
    time.sleep(0.5)
    assert rig.state()["state"] == "running" and rig.param(P.ParamId.FEEDER_ON) == 0
    assert m.post(f"{API}/machine/outputs", json={"feeder": True}).status_code == 200
    rig.board.set_offline(True)
    doc = rig.wait_state("idle")
    assert doc["last"]["action"] == "stop" and doc["last"]["message"] == "和主控板的通讯中断"


# --------------------------------------------------------------------------------------
# 清灰
# --------------------------------------------------------------------------------------


def clean_log(rig: Rig) -> list[int]:
    return [
        P.unpack_set_param(p)[P.ParamId.CLEAN_ON]
        for c, p in rig.board.sent_log
        if c == P.Cmd.SET_PARAM and P.ParamId.CLEAN_ON in P.unpack_set_param(p)
    ]


def test_clean_when_idle_and_when_running(rig: Rig):
    m = roster(rig)
    wait_until(lambda: rig.param(P.ParamId.LIGHT_ON) == 1)
    before = len(clean_log(rig))
    assert m.post(f"{API}/machine/clean").status_code == 200
    rig.wait_last("clean")
    assert clean_log(rig)[before:] == [1, 0, 1, 0]  # clean.count = 2：开、关各两次
    assert rig.state()["state"] == "idle"

    assert m.post(f"{API}/machine/start").status_code == 200
    rig.wait_state("running")
    before = len(clean_log(rig))
    assert m.post(f"{API}/machine/clean").status_code == 200
    last = rig.wait_last("clean")
    assert last["ok"] and clean_log(rig)[before:] == [1, 0, 1, 0]
    doc = rig.wait_state("running")  # 清完自己恢复
    assert rig.param(P.ParamId.FEEDER_ON) == 1
    assert rig.box("box1", "GET", "/state").json()["run_state"] == "running"
    assert doc["clean"]["next_in_s"] is None  # 没启用自动清灰

    # 启用自动清灰：到点自己清一次，清完重新计时
    assert m.put(f"{API}/params/clean", json={"enabled": True, "period": 20}).status_code == 200
    assert m.post(f"{API}/machine/stop").status_code == 200
    rig.wait_state("idle")
    assert m.post(f"{API}/machine/start").status_code == 200
    doc = rig.wait_state("running")
    assert 1100 < doc["clean"]["next_in_s"] <= 1200
    before = len(clean_log(rig))
    rig.machine._next_clean = rig.machine._clock()  # 把时间拨到该清灰的时候
    wait_until(lambda: len(clean_log(rig)) >= before + 4, timeout=20)
    doc = rig.wait_state("running")
    assert doc["clean"]["next_in_s"] > 1100
    # 中途停止：计时归零
    assert m.post(f"{API}/machine/stop").status_code == 200
    assert rig.wait_state("idle")["clean"]["next_in_s"] is None


# --------------------------------------------------------------------------------------
# 开机自检、关机
# --------------------------------------------------------------------------------------


def test_selftest_blows_every_hole_once_then_cleans(rig: Rig):
    roster(rig, with_offline=True)
    b1 = rig.boxes["box1"].ctx.mcu.model  # type: ignore[attr-defined]
    holes = rig.boxes["box1"].ctx.cfg.total_nozzles  # type: ignore[attr-defined]
    before_clean = len(clean_log(rig))
    rig.machine._cmds.put(("selftest", {}))
    last = rig.wait_last("selftest", timeout=60)
    blown = [args[0] for kind, args in b1.valve_tests if kind == "single"]
    assert blown == list(range(1, holes + 1))  # 每个孔各一次，按顺序
    assert [b["id"] for b in last["failed_boxes"]] == [9]  # 连不上的跳过
    assert clean_log(rig)[before_clean:] == [1, 0]  # 最后清灰一次
    assert rig.state()["state"] == "idle"
    items = rig.master.get(f"{API}/machine/faults").json()["items"]
    assert any(i["key"] == "box9:SELFTEST" and "9 号盒子" in i["source"] for i in items)


def test_selftest_stops_boxes_that_started_by_themselves(rig: Rig):
    """盒子开机后会自己开始分选（auto_run_on_boot）：自检要先让它停下，不能因为它在分选就跳过。"""
    roster(rig)
    ctx = rig.boxes["box1"].ctx  # type: ignore[attr-defined]
    holes = ctx.cfg.total_nozzles
    assert rig.box("box1", "POST", "/run/start").status_code == 200
    ctx._auto_run_deadline = time.monotonic() + 60  # 自动分选的重试窗口还没过
    rig.machine._cmds.put(("selftest", {}))
    last = rig.wait_last("selftest", timeout=60)
    assert last["failed_boxes"] == []
    blown = [args[0] for kind, args in ctx.mcu.model.valve_tests if kind == "single"]
    assert blown == list(range(1, holes + 1))
    # 测完停着等总控点"运行"，自己不再开始
    assert ctx._auto_run_deadline is None
    assert rig.box("box1", "GET", "/state").json()["run_state"] == "stopped"


def test_shutdown_from_power_key(rig: Rig):
    roster(rig)
    seen: list[str] = []
    orig = rig.transport

    def transport(method, url, **kw):
        if url.endswith("/system/shutdown"):
            seen.append(url)
            host = url.split("//")[1].split(":")[0]
            out = orig(method, url, **kw)
            rig.boxes.pop(host, None)  # 这个盒子关机了：之后连不上
            return out
        return orig(method, url, **kw)

    rig.master.ctx.fleet.transport = transport  # type: ignore[union-attr]
    rig.board.inject_fault(P.EventCode.SHUTDOWN_REQUEST)  # 设备上的关机键
    last = rig.wait_last("shutdown", timeout=60)
    assert len(seen) == 2 and last["failed_boxes"] == []
    assert rig.board.model.power_off_delay == 20
    doc = rig.state()
    assert doc["state"] == "shutdown" and not doc["can_start"]
    assert rig.master.post(f"{API}/machine/start").status_code == 409
    # 关机途中盒子不在线不算故障
    assert all(not f["key"].startswith("box") for f in doc["faults"])


def test_shutdown_without_mainboard_skips_wait_and_records_stuck_box(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    """主控板不在线就没有断电这一步，不白等；没关掉的盒子记进故障记录，下次开机还能看到。"""
    roster(rig)
    mp = rig.master.ctx.cfg.machine  # type: ignore[union-attr]
    monkeypatch.setattr(mp, "power_off_wait_s", 100.0)
    monkeypatch.setattr(type(rig.board), "connected", property(lambda _self: False))
    t0 = time.monotonic()
    rig.machine._cmds.put(("shutdown", {}))
    last = rig.wait_last("shutdown", timeout=40)  # 测试里的盒子不会真关机
    assert time.monotonic() - t0 < 40
    assert [b["id"] for b in last["failed_boxes"]] == [1, 2]
    items = rig.master.get(f"{API}/machine/faults").json()["items"]
    assert {"box1:SHUTDOWN", "box2:SHUTDOWN"} <= {i["key"] for i in items}


# --------------------------------------------------------------------------------------
# 手动输出、按层改参数、按层看分数、测某个盒子的阀
# --------------------------------------------------------------------------------------


def test_manual_outputs(rig: Rig):
    m = rig.master
    r = m.post(f"{API}/machine/outputs", json={"feeder": True, "valve": False})
    assert r.status_code == 200 and r.json()["mcu_ack"] is True
    assert r.json()["outputs"]["feeder"] and not r.json()["outputs"]["valve"]
    assert rig.param(P.ParamId.FEEDER_ON) == 1 and rig.param(P.ParamId.VALVE_SUPPLY_ON) == 0
    for bad in ({"clean": True}, {"feeder": 1}, {}):
        assert m.post(f"{API}/machine/outputs", json=bad).status_code == 400
    # 保存别的设置不会把手动打开的给料关掉
    assert m.put(f"{API}/params/feed", json={"speeds": [30] * 9}).status_code == 200
    assert rig.param(P.ParamId.FEEDER_ON) == 1 and rig.param(P.ParamId.FEED_SPEED_1) == 30
    assert m.put(f"{API}/params/machine", json={"pressure_low": 4500}).status_code == 200
    assert rig.param(P.ParamId.PRESSURE_LOW) == 4500
    assert m.put(f"{API}/params/machine", json={"feed_on_wait_s": 99}).status_code == 400


def test_layer_params(rig: Rig):
    m = roster(rig, with_offline=True)
    doc = m.get(f"{API}/fleet/layers/upper/params").json()
    assert doc["source_box"] == 1 and doc["differs"] == {"valve": [], "blow": []}
    assert "delay" in doc["valve"] and "min_confidence" in doc["limits"]["blow"]
    assert doc["classes"]  # box1 调用了方案：列出有样本的类别

    r = m.put(f"{API}/fleet/layers/upper/params/blow", json={"min_confidence": 77})
    assert r.status_code == 200, r.text
    assert (r.json()["ok"], r.json()["failed"]) == (2, 0)
    assert r.json()["applied"]["min_confidence"] == 77
    for name in ("box1", "box2"):
        assert rig.box(name, "GET", "/params").json()["blow"]["min_confidence"] == 77
    delay = doc["valve"]["delay"] + 3
    r = m.put(f"{API}/fleet/layers/upper/params/valve", json={"delay": delay})
    assert r.status_code == 200 and r.json()["applied"]["delay"] == delay

    # 某个盒子被单独改过：能看出来
    assert rig.box("box2", "PUT", "/params/blow", json={"min_confidence": 60}).status_code == 200
    assert m.get(f"{API}/fleet/layers/upper/params").json()["differs"]["blow"] == [2]

    r = m.put(f"{API}/fleet/layers/upper/params/blow", json={"min_confidence": 999})
    assert r.status_code == 400 and err(r)["code"] == "PARAM_OUT_OF_RANGE"
    assert "1 号盒子" in err(r)["message"]
    assert m.put(f"{API}/fleet/layers/upper/params/clean", json={"time": 1}).status_code == 404
    assert m.put(f"{API}/fleet/layers/upper/params/blow", json={}).status_code == 400
    assert m.get(f"{API}/fleet/layers/lower/params").status_code == 503  # 下层只有连不上的 9 号
    assert m.get(f"{API}/fleet/layers/middle/params").status_code == 400


def test_layer_scores_and_box_valve(rig: Rig):
    m = roster(rig)
    doc = m.get(f"{API}/fleet/layers/upper/scores").json()
    assert not doc["available"] and doc["total"] == 0 and len(doc["hist"]) == 256

    assert m.post(f"{API}/machine/start").status_code == 200
    rig.wait_state("running")
    wait_until(lambda: m.get(f"{API}/fleet/layers/upper/scores").json()["total"] > 0, timeout=30)
    doc = m.get(f"{API}/fleet/layers/upper/scores").json()
    assert doc["available"] and doc["boxes"] == [1] and sum(doc["hist"]) == doc["total"]
    # 运行中不让测阀：盒子的拒绝原样带回来
    r = m.post(f"{API}/fleet/boxes/1/valve/single", json={"hole": 3})
    assert r.status_code == 409 and "1 号盒子" in err(r)["message"]
    assert m.post(f"{API}/machine/stop").status_code == 200
    rig.wait_state("idle")

    model = rig.boxes["box1"].ctx.mcu.model  # type: ignore[attr-defined]
    r = m.post(f"{API}/fleet/boxes/1/valve/single", json={"hole": 3})
    assert r.status_code == 200, r.text
    assert any(kind == "single" and args[0] == 3 for kind, args in model.valve_tests)
    r = m.post(f"{API}/fleet/boxes/1/valve/single", json={"hole": 9999})
    assert r.status_code == 400 and err(r)["code"] == "PARAM_OUT_OF_RANGE"
    job = m.post(f"{API}/fleet/boxes/1/valve/cycle", json={"from": 1, "to": 4, "interval_ms": 50})
    assert job.status_code == 200 and job.json()["job_id"]
    assert m.post(f"{API}/fleet/boxes/1/valve/stop").json() == {"stopped": True}
    assert m.post(f"{API}/fleet/boxes/1/valve/open").status_code == 404
    assert m.post(f"{API}/fleet/boxes/7/valve/reset").status_code == 409  # 没填地址
