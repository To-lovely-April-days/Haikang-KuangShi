"""分期锁机（docs/01 §3.1.2、docs/03 §16）：离线授权码、到期锁机、工程师密码。

- **机器码**：12 位数字，取自本机硬件序列号，每台不同。
- **授权码**：16 位数字，由发码工具（``tools/授权码生成工具.exe``，源码 ``tools/authcode/``；
  备用的网页版 ``tools/授权码生成工具.html``）按机器码算出，只对这一台有效。
  里面带着发码日期和有效天数（或"永久"），外加校验。输入后到期日期 = 发码日期 + 天数。
- **不联网、不怕改时间**：程序自己记一个"授权时钟"，只往前走——系统时间比它早就不理系统时间，
  接着上次记下的往下数；输入授权码时如果发码日期比它晚，就拨到发码日期。
- **不会重复用**：只收发码日期不早于上一个已用授权码的；旧码再输一遍不起作用。
- 授权状态在总控上；总控到期时通知各盒子一起锁（``BoxLock``），盒子不自己验码。

防的是操作工和现场人员：密钥在程序里，拿得到程序文件的人挡不住。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from oresorter.api.errors import ApiError
from oresorter.fsutil import atomic_write_json
from oresorter.log import get_logger

log = get_logger(__name__)

SECRET = bytes.fromhex("c6459c1003f87bf0f41fd0f3e55c25bb069516bd40ee3ff0605e02ae8dda5669")
"""授权码密钥。发码工具里是同一个；换了它，以前发的码全部作废。"""
EPOCH = date(2026, 1, 1)
ISSUE_BITS, DAYS_BITS, MAC_BITS = 13, 11, 28
MAX_ISSUE_DAY = (1 << ISSUE_BITS) - 1
MAX_DAYS = (1 << DAYS_BITS) - 1
CODE_DIGITS = 16
MACHINE_DIGITS = 12
MAX_FAILS = 5
FAIL_LOCK_S = 600.0
SAVE_EVERY_S = 60.0
REMIND_RANGE = (1, 30)
DEFAULT_ENGINEER_PASSWORD = "888888"
PASSWORD_RANGE = (4, 12)
SERIAL_FILES = ("/proc/device-tree/serial-number", "/etc/machine-id")


def day_of(d: date) -> int:
    return (d - EPOCH).days


def date_of(day: int) -> date:
    return EPOCH + timedelta(days=int(day))


def _mac(secret: bytes, machine: str, payload: int) -> int:
    msg = machine.encode("ascii") + payload.to_bytes(4, "big")
    return int.from_bytes(hmac.new(secret, msg, hashlib.sha256).digest()[:4], "big") >> (
        32 - MAC_BITS
    )


def _mask(secret: bytes, machine: str, mac: int) -> int:
    msg = b"mask" + machine.encode("ascii") + mac.to_bytes(4, "big")
    bits = ISSUE_BITS + DAYS_BITS + 1
    return int.from_bytes(hmac.new(secret, msg, hashlib.sha256).digest()[:4], "big") >> (32 - bits)


def normalize_digits(text: str, digits: int) -> str | None:
    """去掉空格和横线；不是恰好 ``digits`` 位数字 → None。"""
    s = "".join(ch for ch in str(text) if ch not in " -\u3000")
    return s if len(s) == digits and s.isdigit() and s.isascii() else None


@dataclass(frozen=True, slots=True)
class CodeInfo:
    issue_day: int
    days: int
    permanent: bool

    @property
    def expires_day(self) -> int:
        """有效期的最后一天（这一天还能用）。"""
        return self.issue_day + self.days


def encode_code(
    machine: str, *, issue: date, days: int = 0, permanent: bool = False, secret: bytes = SECRET
) -> str:
    """生成授权码（发码工具用的是同一套算法；这里主要给测试和对照用）。"""
    m = normalize_digits(machine, MACHINE_DIGITS)
    if m is None:
        raise ValueError("机器码应为 12 位数字")
    issue_day = day_of(issue)
    if not 0 <= issue_day <= MAX_ISSUE_DAY:
        raise ValueError("发码日期超出范围")
    if permanent:
        days = 0
    elif not 1 <= days <= MAX_DAYS:
        raise ValueError(f"有效天数应为 1~{MAX_DAYS}")
    payload = (issue_day << (DAYS_BITS + 1)) | (days << 1) | int(permanent)
    mac = _mac(secret, m, payload)
    value = ((payload ^ _mask(secret, m, mac)) << MAC_BITS) | mac
    return f"{value:0{CODE_DIGITS}d}"


def decode_code(machine: str, code: str, *, secret: bytes = SECRET) -> CodeInfo | None:
    """验一个授权码；不是这台机器的、输错了、乱编的 → None。"""
    m = normalize_digits(machine, MACHINE_DIGITS)
    c = normalize_digits(code, CODE_DIGITS)
    if m is None or c is None:
        return None
    value = int(c)
    if value >> (ISSUE_BITS + DAYS_BITS + 1 + MAC_BITS):
        return None
    mac = value & ((1 << MAC_BITS) - 1)
    payload = (value >> MAC_BITS) ^ _mask(secret, m, mac)
    if not hmac.compare_digest(mac.to_bytes(4, "big"), _mac(secret, m, payload).to_bytes(4, "big")):
        return None
    permanent = bool(payload & 1)
    days = (payload >> 1) & MAX_DAYS
    if permanent != (days == 0):
        return None
    return CodeInfo(issue_day=payload >> (DAYS_BITS + 1), days=days, permanent=permanent)


def read_machine_code(data_dir: Path) -> str:
    """本机机器码：硬件序列号 → 12 位数字。读不到序列号（开发机）时在数据目录里生成一个并记住。"""
    raw = b""
    for f in SERIAL_FILES:
        try:
            raw = Path(f).read_bytes().strip(b"\x00\r\n ")
        except OSError:
            continue
        if raw:
            break
    if not raw:
        p = data_dir / "machine_id"
        try:
            raw = p.read_bytes().strip()
        except OSError:
            raw = secrets.token_hex(16).encode()
            p.write_bytes(raw)
    n = int.from_bytes(hashlib.sha256(b"oresorter-machine:" + raw).digest()[:8], "big")
    return f"{n % 10**MACHINE_DIGITS:0{MACHINE_DIGITS}d}"


def _sign(doc: dict[str, Any], machine: str) -> str:
    body = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    return hmac.new(SECRET, machine.encode() + body, hashlib.sha256).hexdigest()


class LicenseService:
    """授权状态（总控用）。``status()`` 给界面，``enter()`` 输入授权码，``locked`` 给流程判断能不能运行。"""

    FILE = "license.json"

    def __init__(
        self,
        data_dir: Path,
        *,
        machine: str | None = None,
        wall: Callable[[], float] = time.time,
        mono: Callable[[], float] = time.monotonic,
    ):
        self._path = data_dir / self.FILE
        self._wall = wall
        self._mono = mono
        self._lock = threading.RLock()
        self.machine = machine or read_machine_code(data_dir)
        self._doc: dict[str, Any] = {
            "mode": "off",  # off 未加密 / dated 分期中 / permanent 永久
            "expires_day": None,
            "issued_day": -1,
            "remind_days": 7,
            "seen": 0.0,
        }
        self._tampered = False
        self._fails = 0
        self._fail_until = 0.0
        self._last_mono = self._mono()
        self._last_save = self._mono()
        self._load()

    # ---- 存盘 ----
    def _load(self) -> None:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self._doc["seen"] = self._wall()
            return
        except (OSError, ValueError):
            data = None
        doc = data.get("doc") if isinstance(data, dict) else None
        ok = (
            isinstance(doc, dict)
            and set(doc) == set(self._doc)
            and hmac.compare_digest(str(data.get("sig", "")), _sign(doc, self.machine))
        )
        if not ok:
            # 文件被改过或是从别的机器拷来的：按到期处理，输入一个有效的授权码才能恢复
            self._tampered = True
            self._doc["seen"] = self._wall()
            log.warning("授权文件校验不通过，按到期处理")
            return
        self._doc.update(doc)

    def _save(self) -> None:
        doc = dict(self._doc)
        try:
            atomic_write_json(self._path, {"doc": doc, "sig": _sign(doc, self.machine)})
            self._last_save = self._mono()
        except OSError:
            log.exception("写授权文件失败")

    # ---- 授权时钟 ----
    def now(self) -> float:
        """授权时钟（秒）：只往前走。系统时间更晚就跟上系统时间，否则按开机时长往下数。"""
        with self._lock:
            m = self._mono()
            self._doc["seen"] = max(self._doc["seen"] + max(0.0, m - self._last_mono), self._wall())
            self._last_mono = m
            return float(self._doc["seen"])

    def today(self) -> int:
        return day_of(datetime.fromtimestamp(self.now()).date())

    def tick(self) -> None:
        """定时调（每秒几次都行）：推进授权时钟，隔一分钟存一次盘。"""
        with self._lock:
            self.now()
            if self._mono() - self._last_save >= SAVE_EVERY_S and self._doc["mode"] != "off":
                self._save()

    # ---- 状态 ----
    @property
    def locked(self) -> bool:
        with self._lock:
            if self._tampered:
                return True
            return self._doc["mode"] == "dated" and self.today() > int(self._doc["expires_day"])

    def status(self) -> dict[str, Any]:
        with self._lock:
            mode = self._doc["mode"]
            today = self.today()
            exp = self._doc["expires_day"]
            locked = self.locked
            left = None if mode != "dated" else max(0, int(exp) - today)
            remind_days = int(self._doc["remind_days"])
            wait = max(0.0, self._fail_until - self._mono())
            return {
                "machine_code": self.machine,
                "state": (
                    "expired"
                    if locked
                    else {"off": "off", "permanent": "permanent"}.get(mode, "active")
                ),
                "locked": locked,
                "expires_on": None if mode != "dated" else date_of(int(exp)).isoformat(),
                "days_left": left,
                "remind_days": remind_days,
                "remind": mode == "dated"
                and not locked
                and left is not None
                and left <= remind_days,
                "today": date_of(today).isoformat(),
                "retry_after_s": int(wait + 0.999),
                "tampered": self._tampered,
            }

    def set_remind(self, days: int) -> dict[str, Any]:
        lo, hi = REMIND_RANGE
        if isinstance(days, bool) or not isinstance(days, int) or not lo <= days <= hi:
            raise ApiError(
                "PARAM_OUT_OF_RANGE",
                f"提前提醒天数应为 {lo}~{hi}",
                {"field": "remind_days", "input": days, "range": [lo, hi]},
            )
        with self._lock:
            self._doc["remind_days"] = days
            self._save()
        return self.status()

    def enter(self, code: str) -> dict[str, Any]:
        """输入授权码。不对 → 400；连续输错 5 次 → 10 分钟内 409。成功返回新的状态。"""
        with self._lock:
            wait = self._fail_until - self._mono()
            if wait > 0:
                raise ApiError(
                    "CONFLICT",
                    f"输错次数太多，请 {int(wait // 60) + 1} 分钟后再试",
                    {"reasons": ["TOO_MANY_FAILS"], "retry_after_s": int(wait + 0.999)},
                )
            info = decode_code(self.machine, code)
            today = self.today()
            problem = None
            if info is None:
                problem = "授权码不对，请核对后重新输入"
            elif info.issue_day < int(self._doc["issued_day"]):
                problem = "这个授权码是以前的，已经不能用了"
            elif not info.permanent and info.expires_day < today:
                problem = "这个授权码已经过期"
            if problem:
                self._fails += 1
                left = MAX_FAILS - self._fails
                if left <= 0:
                    self._fails = 0
                    self._fail_until = self._mono() + FAIL_LOCK_S
                    problem += "。输错次数太多，10 分钟后才能再输"
                elif info is None:
                    problem += f"（还能试 {left} 次）"
                raise ApiError(
                    "VALIDATION", problem, {"reasons": ["BAD_CODE"], "tries_left": max(0, left)}
                )
            assert info is not None
            self._fails = 0
            self._tampered = False
            self._doc["issued_day"] = info.issue_day
            self._doc["mode"] = "permanent" if info.permanent else "dated"
            self._doc["expires_day"] = None if info.permanent else info.expires_day
            issue_ts = datetime.combine(date_of(info.issue_day), datetime.min.time()).timestamp()
            self._doc["seen"] = max(float(self._doc["seen"]), issue_ts)  # 顺便对时
            self._save()
            log.info(
                "授权码已接受",
                extra={"mode": self._doc["mode"], "expires_day": self._doc["expires_day"]},
            )
            return self.status()


class BoxLock:
    """分选盒子上的"已锁机"标记：总控到期时发来，存盘，断电重启后还在。"""

    FILE = "lock.json"

    def __init__(self, data_dir: Path):
        self._path = data_dir / self.FILE
        self.locked = False
        try:
            self.locked = bool(json.loads(self._path.read_text(encoding="utf-8")).get("locked"))
        except (OSError, ValueError, AttributeError):
            self.locked = False

    def set(self, locked: bool) -> bool:
        if bool(locked) != self.locked:
            self.locked = bool(locked)
            try:
                atomic_write_json(self._path, {"locked": self.locked})
            except OSError:
                log.exception("写锁机标记失败")
        return self.locked


class EngineerAuth:
    """工程师密码：数据目录里只存加盐后的摘要；没设过时是出厂密码。"""

    FILE = "engineer.json"

    def __init__(self, data_dir: Path):
        self._path = data_dir / self.FILE

    @staticmethod
    def _digest(password: str, salt: bytes) -> str:
        return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 20000).hex()

    def verify(self, password: str) -> bool:
        if not isinstance(password, str):
            return False
        try:
            doc = json.loads(self._path.read_text(encoding="utf-8"))
            salt, want = bytes.fromhex(doc["salt"]), str(doc["hash"])
        except (OSError, ValueError, KeyError, TypeError):
            return hmac.compare_digest(password.encode(), DEFAULT_ENGINEER_PASSWORD.encode())
        return hmac.compare_digest(self._digest(password, salt), want)

    def change(self, old: str, new: str) -> None:
        lo, hi = PASSWORD_RANGE
        if not self.verify(old):
            raise ApiError("FORBIDDEN", "原密码不对", {"reasons": ["BAD_PASSWORD"]})
        if (
            not isinstance(new, str)
            or not new.isdigit()
            or not new.isascii()
            or not lo <= len(new) <= hi
        ):
            raise ApiError("VALIDATION", f"新密码应为 {lo}~{hi} 位数字", {"field": "new"})
        salt = os.urandom(16)
        atomic_write_json(self._path, {"salt": salt.hex(), "hash": self._digest(new, salt)})
