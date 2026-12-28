"""分期锁机与工程师密码：/license、/engineer/*、/system/lock（docs/03 §16）。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from oresorter.api.errors import ApiError
from oresorter.api.routes_system import get_ctx
from oresorter.api.schemas import (
    EngineerLoginIn,
    EngineerPasswordIn,
    LicenseCodeIn,
    LicenseOut,
    LicenseSettingsIn,
    OkOut,
    SystemLockIn,
    SystemLockOut,
)

router = APIRouter(tags=["license"])


def _master(request: Request):
    ctx = get_ctx(request)
    if not ctx.fleet.is_master:
        raise ApiError("CONFLICT", "授权在总控上输入，本机不是总控", {"role": "sorter"})
    return ctx


@router.get("/license", response_model=LicenseOut)
def get_license(request: Request) -> dict[str, Any]:
    """授权状态。总控：机器码、到期日期、还剩几天、要不要提醒、是否已锁；分选盒子：只有 ``locked``。"""
    ctx = get_ctx(request)
    if not ctx.fleet.is_master:
        return {"role": "sorter", "locked": ctx.box_lock.locked}
    return {"role": "master", **ctx.license.status()}


@router.post("/license/code", response_model=LicenseOut)
def enter_code(request: Request, body: LicenseCodeIn) -> dict[str, Any]:
    """输入授权码（加密、续期、永久解锁都是它）。不对 → 400；连续输错 5 次 → 10 分钟内 409。"""
    ctx = _master(request)
    out = ctx.license.enter(body.code)
    return {"role": "master", **out}


@router.put("/license", response_model=LicenseOut)
def put_license(request: Request, body: LicenseSettingsIn) -> dict[str, Any]:
    """改提前几天提醒。"""
    ctx = _master(request)
    return {"role": "master", **ctx.license.set_remind(body.remind_days)}


@router.post("/engineer/login", response_model=OkOut)
def engineer_login(request: Request, body: EngineerLoginIn) -> dict[str, Any]:
    """核对工程师密码；不对 → 403。界面进工程师页前调。"""
    if not get_ctx(request).engineer.verify(body.password):
        raise ApiError("FORBIDDEN", "密码不对", {"reasons": ["BAD_PASSWORD"]})
    return {"ok": True}


@router.post("/engineer/password", response_model=OkOut)
def engineer_password(request: Request, body: EngineerPasswordIn) -> dict[str, Any]:
    """修改工程师密码（4~12 位数字）；原密码不对 → 403。"""
    get_ctx(request).engineer.change(body.old, body.new)
    return {"ok": True}


@router.post("/system/lock", response_model=SystemLockOut)
def system_lock(request: Request, body: SystemLockIn) -> dict[str, Any]:
    """总控通知本盒子锁机 / 解锁。锁机后不能开始运行，界面只显示"已到期"。总控自己不认这个接口。"""
    ctx = get_ctx(request)
    if ctx.fleet.is_master:
        raise ApiError("CONFLICT", "总控的锁机由授权码决定", {"role": "master"})
    return {"locked": ctx.box_lock.set(body.locked)}
