"""总控 / 多盒子：/fleet/*（docs/03 §14）。只有 ``fleet.role = master`` 的盒子能用（其余返回 409）。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request

from oresorter.api.routes_system import get_ctx
from oresorter.api.schemas import (
    BoxOut,
    BoxPatchIn,
    BoxStatusOut,
    FleetBatchOut,
    FleetCopyIn,
    FleetDeployIn,
    FleetDeployStartedOut,
    FleetOut,
    FleetRunIn,
    ModelOut,
)

router = APIRouter(tags=["fleet"])


@router.get("/fleet", response_model=FleetOut)
def get_fleet(request: Request) -> dict[str, Any]:
    """本机角色 + 盒子名单（1..max_boxes 全部编号）。分选盒子上 ``boxes`` 为空。"""
    return get_ctx(request).fleet.describe()


@router.put("/fleet/boxes/{box_id}", response_model=BoxOut)
def put_box(box_id: int, request: Request, body: BoxPatchIn) -> dict[str, Any]:
    """改一个盒子的地址 / 端口 / 所在层，立即保存。"""
    patch = body.model_dump(exclude_none=True, exclude={"request_id"})
    return get_ctx(request).fleet.update_box(box_id, patch)


@router.get("/fleet/status", response_model=list[BoxStatusOut])
def fleet_status(
    request: Request, force: bool = Query(False, description="不用 2 秒内的缓存，重新查一遍")
) -> list[dict[str, Any]]:
    """各盒子在线与否、运行状态、正在用的模型（并行查询，单个盒子超时不影响其它）。"""
    return get_ctx(request).fleet.status(force=force)


@router.get("/fleet/boxes/{box_id}/models", response_model=list[ModelOut])
def box_models(box_id: int, request: Request) -> list[dict[str, Any]]:
    """某个盒子上已创建的模型；盒子连不上 → 503。"""
    return get_ctx(request).fleet.box_models(box_id)


@router.post("/fleet/run", response_model=FleetBatchOut)
def fleet_run(request: Request, body: FleetRunIn) -> dict[str, Any]:
    """让一层（或全部 / 指定）盒子一起运行、暂停或停止；逐盒子返回结果。"""
    return get_ctx(request).fleet.run(body.action, layer=body.layer, box_ids=body.box_ids)


@router.post("/fleet/copy", response_model=FleetBatchOut)
def fleet_copy(request: Request, body: FleetCopyIn) -> dict[str, Any]:
    """把来源盒子的吹气设置 / 相机曝光与行频复制到一层（或指定）的其它盒子。"""
    return get_ctx(request).fleet.copy_settings(
        body.source_box, body.items, layer=body.layer, box_ids=body.box_ids
    )


@router.post("/fleet/deploy", response_model=FleetDeployStartedOut)
def fleet_deploy(request: Request, body: FleetDeployIn) -> dict[str, Any]:
    """把某个盒子上训练好的模型部署到一层（后台任务，``type = fleet_deploy``）。"""
    return get_ctx(request).fleet.deploy(
        body.source_box,
        body.model_id,
        layer=body.layer,
        box_ids=body.box_ids,
        target_model_id=body.target_model_id,
    )


@router.get("/fleet/deploy")
def fleet_deploy_progress(request: Request) -> dict[str, Any] | None:
    """最近一次按层部署的逐盒子进度；没做过 → ``null``。"""
    return get_ctx(request).fleet.deploy_progress()
