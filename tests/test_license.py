"""分期锁机（docs/03 §16）：授权码、授权时钟、输错次数、工程师密码、总控带着盒子一起锁。"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pytest

from oresorter.api.errors import ApiError
from oresorter.runtime import license as L
from tests.test_machine import API, Rig, err, rig, roster  # noqa: F401 —— rig 是 fixture
from tests.test_service import trained_model_dir, wait_until  # noqa: F401

MACHINE = "482719365501"


def ts(d: date, hour: int = 12) -> float:
    return datetime(d.year, d.month, d.day, hour).timestamp()


class Clock:
    """假的系统时间和开机计时，两个可以分开拨。"""

    def __init__(self, day: date):
        self.wall_t = ts(day)
        self.mono_t = 1000.0

    def wall(self) -> float:
        return self.wall_t

    def mono(self) -> float:
        return self.mono_t

    def pass_days(self, n: float, *, wall: bool = True) -> None:
        self.mono_t += n * 86400
        if wall:
            self.wall_t += n * 86400


def make(tmp_path: Path, clock: Clock) -> L.LicenseService:
    return L.LicenseService(tmp_path, machine=MACHINE, wall=clock.wall, mono=clock.mono)


def test_code_roundtrip_and_rejects():
    d = date(2026, 12, 29)
    code = L.encode_code(MACHINE, issue=d, days=30)
    assert len(code) == 16 and code.isdigit()
    info = L.decode_code(MACHINE, code)
    assert info is not None and not info.permanent
    assert L.date_of(info.expires_day) == date(2027, 1, 28)
    # 带空格、横线照样认
    assert (
        L.decode_code("4827 1936 5501", f"{code[:4]} {code[4:8]}-{code[8:12]} {code[12:]}") == info
    )
    assert L.decode_code("482719365502", code) is None  # 别的机器
    for i in range(16):  # 任何一位输错都验不过
        wrong = code[:i] + str((int(code[i]) + 1) % 10) + code[i + 1 :]
        assert L.decode_code(MACHINE, wrong) is None
    assert L.decode_code(MACHINE, code[:15]) is None and L.decode_code(MACHINE, "") is None
    perm = L.decode_code(MACHINE, L.encode_code(MACHINE, issue=d, permanent=True))
    assert perm is not None and perm.permanent
    # 同一天给两台机器发的码不一样；同一台不同天数的码也不一样
    assert L.encode_code("000000000001", issue=d, days=30) != code
    assert L.encode_code(MACHINE, issue=d, days=31) != code
    for bad in ({"days": 0}, {"days": 2048}):
        with pytest.raises(ValueError):
            L.encode_code(MACHINE, issue=d, **bad)
    with pytest.raises(ValueError):
        L.encode_code("123", issue=d, days=1)


def test_known_vectors_for_the_tool():
    """发码工具（tools/授权码生成工具.exe 和 .html）里的自检用的就是这两个数，改算法时几边一起改。"""
    assert L.encode_code(MACHINE, issue=date(2026, 12, 29), days=30) == "1292475911159323"
    assert L.encode_code(MACHINE, issue=date(2026, 12, 29), permanent=True) == "0570185213240737"
    tool = (Path(__file__).parent.parent / "tools" / "授权码生成工具.html").read_text("utf-8")
    assert "1292475911159323" in tool and "0570185213240737" in tool
    assert L.SECRET.hex() in tool
    # exe 版（tools/authcode，Go 写的）：密钥和自检用的数也是这一组；算法本身由它自己的 go test 核对
    src = Path(__file__).parent.parent / "tools" / "authcode"
    code = (src / "code.go").read_text("utf-8")
    assert L.SECRET.hex() in code
    assert "1292475911159323" in code and "0570185213240737" in code
    vectors = (src / "code_test.go").read_text("utf-8")
    assert L.encode_code("000000000001", issue=date(2031, 6, 15), days=2047) in vectors
    assert L.encode_code("999999999999", issue=date(2026, 1, 1), days=1) in vectors


def test_lock_extend_and_permanent(tmp_path: Path):
    c = Clock(date(2026, 12, 29))
    lic = make(tmp_path, c)
    st = lic.status()
    assert st["state"] == "off" and not st["locked"] and st["machine_code"] == MACHINE

    st = lic.enter(L.encode_code(MACHINE, issue=date(2026, 12, 29), days=10))  # 出厂加密
    assert st["state"] == "active" and st["expires_on"] == "2027-01-08" and st["days_left"] == 10
    assert not st["remind"]
    c.pass_days(4)
    assert lic.status()["days_left"] == 6 and lic.status()["remind"]  # 默认提前 7 天提醒
    assert lic.set_remind(3)["remind"] is False
    c.pass_days(6)
    assert lic.status()["days_left"] == 0 and not lic.locked  # 到期当天还能用
    c.pass_days(1)
    st = lic.status()
    assert lic.locked and st["state"] == "expired" and st["days_left"] == 0

    old = L.encode_code(MACHINE, issue=date(2026, 12, 20), days=200)  # 发码日期比已用的早
    with pytest.raises(ApiError) as e:
        lic.enter(old)
    assert "以前的" in e.value.message and lic.locked
    stale = L.encode_code(MACHINE, issue=date(2026, 12, 30), days=3)  # 自己已经过期
    with pytest.raises(ApiError) as e:
        lic.enter(stale)
    assert "过期" in e.value.message

    st = lic.enter(L.encode_code(MACHINE, issue=date(2027, 1, 9), days=30))  # 付了一期
    assert not lic.locked and st["expires_on"] == "2027-02-08"
    again = make(tmp_path, c)  # 重启后还在
    assert again.status()["expires_on"] == "2027-02-08" and not again.locked

    st = lic.enter(L.encode_code(MACHINE, issue=date(2027, 1, 20), permanent=True))  # 付清
    assert st["state"] == "permanent" and st["expires_on"] is None and not st["remind"]
    c.pass_days(4000)
    assert not lic.locked


def test_clock_only_goes_forward(tmp_path: Path):
    c = Clock(date(2026, 12, 29))
    lic = make(tmp_path, c)
    lic.enter(L.encode_code(MACHINE, issue=date(2026, 12, 29), days=5))
    # 没有时钟电池：系统时间被拨回一年前，授权时钟不跟着回去，按开机时长接着数
    c.wall_t = ts(date(2025, 12, 1))
    assert lic.status()["today"] == "2026-12-29"
    c.pass_days(6, wall=False)
    assert lic.locked
    lic.tick()
    lic._save()
    c2 = Clock(date(2025, 12, 1))  # 断电重启，系统时间还是错的
    again = make(tmp_path, c2)
    assert again.locked and again.status()["today"] == "2027-01-04"
    # 输入新码时顺便对时：发码日期比授权时钟晚，就拨到发码日期
    st = again.enter(L.encode_code(MACHINE, issue=date(2027, 3, 1), days=30))
    assert st["today"] == "2027-03-01" and st["days_left"] == 30


def test_wrong_codes_lock_out(tmp_path: Path):
    c = Clock(date(2026, 12, 29))
    lic = make(tmp_path, c)
    good = L.encode_code(MACHINE, issue=date(2026, 12, 29), days=30)
    for left in (4, 3, 2, 1):
        with pytest.raises(ApiError) as e:
            lic.enter("1234567812345678")
        assert e.value.status == 400 and e.value.detail["tries_left"] == left
    with pytest.raises(ApiError) as e:
        lic.enter("1234567812345678")
    assert "10 分钟" in e.value.message
    with pytest.raises(ApiError) as e:  # 锁住期间对的码也不收
        lic.enter(good)
    assert e.value.status == 409 and lic.status()["retry_after_s"] > 590
    c.mono_t += 601
    assert lic.enter(good)["state"] == "active"


def test_tampered_file_locks(tmp_path: Path):
    c = Clock(date(2026, 12, 29))
    lic = make(tmp_path, c)
    lic.enter(L.encode_code(MACHINE, issue=date(2026, 12, 29), days=5))
    p = tmp_path / "license.json"
    data = json.loads(p.read_text("utf-8"))
    data["doc"]["expires_day"] += 3650  # 手改到期日期
    p.write_text(json.dumps(data), "utf-8")
    bad = make(tmp_path, c)
    assert bad.locked and bad.status()["tampered"]
    st = bad.enter(L.encode_code(MACHINE, issue=date(2026, 12, 29), days=5))
    assert not bad.locked and not st["tampered"]
    # 从别的机器拷来的授权文件也不认
    other = L.LicenseService(tmp_path, machine="000000000001", wall=c.wall, mono=c.mono)
    assert other.locked


def test_engineer_password(tmp_path: Path):
    auth = L.EngineerAuth(tmp_path)
    assert auth.verify(L.DEFAULT_ENGINEER_PASSWORD) and not auth.verify("000000")
    with pytest.raises(ApiError):
        auth.change("000000", "1234")
    for bad in ("123", "12ab", "1" * 13):
        with pytest.raises(ApiError):
            auth.change(L.DEFAULT_ENGINEER_PASSWORD, bad)
    auth.change(L.DEFAULT_ENGINEER_PASSWORD, "135790")
    assert auth.verify("135790") and not auth.verify(L.DEFAULT_ENGINEER_PASSWORD)
    assert L.DEFAULT_ENGINEER_PASSWORD not in (tmp_path / "engineer.json").read_text("utf-8")
    assert L.EngineerAuth(tmp_path).verify("135790")


def test_api_lock_follows_master(rig: Rig):  # noqa: F811
    m = roster(rig)
    lic = rig.master.ctx.license  # type: ignore[union-attr]
    doc = m.get(f"{API}/license").json()
    assert doc["role"] == "master" and doc["state"] == "off" and len(doc["machine_code"]) == 12
    assert rig.box("box1", "GET", "/license").json() == {"role": "sorter", "locked": False}
    assert rig.box("box1", "POST", "/license/code", json={"code": "1"}).status_code == 409

    r = m.post(f"{API}/license/code", json={"code": "0000 0000 0000 0000"})
    assert r.status_code == 400 and err(r)["detail"]["tries_left"] == 4
    today = date.fromisoformat(doc["today"])
    code = L.encode_code(doc["machine_code"], issue=today, days=2)
    r = m.post(f"{API}/license/code", json={"code": code})
    assert r.status_code == 200 and r.json()["state"] == "active" and r.json()["days_left"] == 2
    assert m.put(f"{API}/license", json={"remind_days": 5}).json()["remind"]
    assert m.put(f"{API}/license", json={"remind_days": 0}).status_code == 400

    # 到期：总控不能运行，各盒子跟着锁
    real = lic._wall
    lic._wall = lambda: real() + 3 * 86400
    wait_until(lambda: rig.state()["locked"])
    r = m.post(f"{API}/machine/start")
    assert r.status_code == 409 and err(r)["detail"]["reasons"] == ["LOCKED"]
    wait_until(lambda: rig.box("box1", "GET", "/state").json()["locked"], timeout=15)
    r = rig.box("box1", "POST", "/run/start")
    assert r.status_code == 409 and "LOCKED" in err(r)["detail"]["reasons"]
    assert rig.box("box1", "GET", "/license").json()["locked"]
    assert m.post(f"{API}/system/lock", json={"locked": False}).status_code == 409  # 总控不认这个

    # 输入续期码：总控解锁，盒子跟着解锁
    code = L.encode_code(
        doc["machine_code"],
        issue=date.fromisoformat(m.get(f"{API}/license").json()["today"]),
        days=30,
    )
    assert m.post(f"{API}/license/code", json={"code": code}).json()["state"] == "active"
    wait_until(lambda: not rig.box("box1", "GET", "/state").json()["locked"], timeout=15)
    assert m.post(f"{API}/machine/start").status_code == 200
    rig.wait_state("running")
    assert m.post(f"{API}/machine/stop").status_code == 200
    rig.wait_state("idle")


def test_api_engineer_login(rig: Rig):  # noqa: F811
    m = rig.master
    assert m.post(f"{API}/engineer/login", json={"password": "888888"}).json() == {"ok": True}
    r = m.post(f"{API}/engineer/login", json={"password": "1"})
    assert r.status_code == 403 and err(r)["code"] == "FORBIDDEN"
    assert m.post(f"{API}/engineer/password", json={"old": "1", "new": "2468"}).status_code == 403
    assert (
        m.post(f"{API}/engineer/password", json={"old": "888888", "new": "2468"}).status_code == 200
    )
    assert m.post(f"{API}/engineer/login", json={"password": "2468"}).status_code == 200
    assert m.post(f"{API}/engineer/login", json={"password": "888888"}).status_code == 403
