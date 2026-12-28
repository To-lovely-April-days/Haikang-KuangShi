"""整机流程：/machine/*（docs/03 §15）。只有总控（``fleet.role = master``）能用，其余返回 409。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Query, Request

from oresorter.api.routes_params import strip_request_id
from oresorter.api.routes_system import get_ctx
from oresorter.api.schemas import (
    MachineAcceptedOut,
    MachineFaultsOut,
    MachineOut,
    MachineOutputsOut,
    MachineStartIn,
    RequestIdBody,
)

router = APIRouter(tags=["machine"])


@router.get("/machine", response_model=MachineOut)
def get_machine(request: Request) -> dict[str, Any]:
    """整机状态：在哪一步、供料 / 喷阀 / 气压、离下次清灰多久、现在有哪些故障。非总控返回 ``enabled=false``。"""
    return get_ctx(request).machine.snapshot()


@router.post("/machine/start", response_model=MachineAcceptedOut)
def machine_start(request: Request, body: MachineStartIn | None = None) -> dict[str, Any]:
    """运行：各盒子开始分选 → 等"开料前等待" → 开供料。立即返回，进度看 ``GET /machine``。

    气压不足等 → 409 ``reasons=["BLOCKED"]``；有通讯故障 → 409 ``reasons=["NEED_CONFIRM"]``，
    操作工确认后带 ``force=true`` 再发。
    """
    return get_ctx(request).machine.request_start(force=bool(body and body.force))


@router.post("/machine/stop", response_model=MachineAcceptedOut)
def machine_stop(request: Request, body: RequestIdBody | None = None) -> dict[str, Any]:
    """停止：关供料 → 等"停料后等待" → 各盒子停止。"""
    return get_ctx(request).machine.request_stop()


@router.post("/machine/clean", response_model=MachineAcceptedOut)
def machine_clean(request: Request, body: RequestIdBody | None = None) -> dict[str, Any]:
    """手动清灰。运行中：停下 → 清灰 → 恢复；已停止：直接清。"""
    return get_ctx(request).machine.request_clean()


@router.post("/machine/shutdown", response_model=MachineAcceptedOut)
def machine_shutdown(request: Request, body: RequestIdBody | None = None) -> dict[str, Any]:
    """整机关机：停下 → 各盒子关机 → 通知主控板断电 → 总控关机。"""
    return get_ctx(request).machine.request_shutdown()


@router.post("/machine/outputs", response_model=MachineOutputsOut)
def machine_outputs(
    request: Request,
    patch: dict[str, Any] = Body(
        ..., description="valve / feeder / light 中的一个或几个，值为布尔"
    ),
) -> dict[str, Any]:
    """手动开关喷阀气源、给料、灯光。不存盘：每次开机喷阀开、给料关、灯亮。"""
    return get_ctx(request).machine.set_outputs(strip_request_id(patch))


@router.get("/machine/faults", response_model=MachineFaultsOut)
def machine_faults(
    request: Request, active: bool = Query(False, description="只要还没恢复的")
) -> dict[str, Any]:
    """故障表：各盒子、主控板的故障汇总，正在发生的在前，最多保留 200 条。"""
    return get_ctx(request).machine.faults(active_only=active)
