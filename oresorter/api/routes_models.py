"""模型（方案）与任务：/models/*、/jobs/*（docs/03 §8、§10）。"""

from __future__ import annotations

import contextlib
import os
import tempfile
from typing import Any

from fastapi import APIRouter, Query, Request, status
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from oresorter.api.errors import ApiError
from oresorter.api.routes_system import get_runtime
from oresorter.api.schemas import (
    BackupIn,
    CancelledOut,
    JobIdOut,
    JobOut,
    ModelCheckOut,
    ModelCreateIn,
    ModelDeletedOut,
    ModelImportOut,
    ModelOut,
    ModelPatchIn,
    RequestIdBody,
    TrainIn,
)

router = APIRouter(tags=["models"])


@router.get("/models", response_model=list[ModelOut])
def list_models(request: Request) -> list[dict[str, Any]]:
    """1..``system.max_models`` 全部编号（未创建的 ``created_at`` 为 null）。"""
    return get_runtime(request).list_models()


@router.get("/models/current", response_model=ModelOut | None)
def current_model(request: Request) -> dict[str, Any] | None:
    """当前部署模型；无则 ``null``。"""
    return get_runtime(request).current_model()


@router.post("/models/{model_id}", response_model=ModelOut, status_code=status.HTTP_201_CREATED)
def create_model(
    model_id: int, request: Request, body: ModelCreateIn | None = None
) -> dict[str, Any]:
    """新建模型目录结构；已存在 → 409。"""
    body = body or ModelCreateIn()
    return get_runtime(request).create_model(model_id, body.name, body.description)


@router.patch("/models/{model_id}", response_model=ModelOut)
def patch_model(model_id: int, request: Request, body: ModelPatchIn) -> dict[str, Any]:
    """修改名称 / 说明。"""
    patch = body.model_dump(exclude_none=True, exclude={"request_id"})
    return get_runtime(request).patch_model(model_id, patch)


@router.delete("/models/{model_id}", response_model=ModelDeletedOut)
def delete_model(model_id: int, request: Request) -> dict[str, Any]:
    """删除全部参数与图片；当前部署 / 有任务在用 → 409。"""
    get_runtime(request).delete_model(model_id)
    return {"deleted": True, "id": model_id}


@router.post("/models/{model_id}/backup", response_model=JobIdOut)
def backup_model(model_id: int, request: Request, body: BackupIn) -> dict[str, Any]:
    """备份至另一个编号（整目录复制，后台任务）。"""
    return get_runtime(request).backup_model(model_id, body.target_id, body.overwrite)


@router.post("/models/{model_id}/deploy", response_model=JobIdOut)
def deploy_model(
    model_id: int, request: Request, body: RequestIdBody | None = None
) -> dict[str, Any]:
    """部署（后台任务）；未训练 → 409。"""
    return get_runtime(request).deploy_model(model_id)


@router.get("/models/{model_id}/export", response_class=FileResponse)
def export_model(model_id: int, request: Request) -> FileResponse:
    """导出模型包（zip）：训练结果，不含样本与 TensorRT 引擎；未训练 → 409。"""
    path, _ = get_runtime(request).export_model(model_id)
    return FileResponse(path, media_type="application/zip", filename=path.name)


IMPORT_MAX_BYTES = 2 * 1024 * 1024 * 1024
"""导入请求体上限（2 GB）；超出 → 400。"""


@router.post("/models/{model_id}/import", response_model=ModelImportOut)
async def import_model(
    model_id: int,
    request: Request,
    overwrite: bool = Query(False, description="目标编号已有模型时覆盖（保留它的样本）"),
    deploy: bool = Query(False, description="导入后立即提交部署任务"),
    box: int | None = Query(None, ge=1, description="总控转发时带上来源盒子编号，记入 origin"),
) -> dict[str, Any]:
    """导入模型包：请求体就是 zip 文件本身（``Content-Type: application/zip``）。"""
    runtime = get_runtime(request)
    tmp_dir = runtime.ctx.data_dir / "exports"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".import.", suffix=".zip", dir=str(tmp_dir))
    try:
        total = 0
        with os.fdopen(fd, "wb") as f:
            async for chunk in request.stream():
                total += len(chunk)
                if total > IMPORT_MAX_BYTES:
                    raise ApiError("VALIDATION", "模型包过大", {"max_bytes": IMPORT_MAX_BYTES})
                f.write(chunk)
        if total == 0:
            raise ApiError("VALIDATION", "请求体为空：请把模型包文件作为请求体上传", {})
        origin = {"box": box} if box is not None else None
        return await run_in_threadpool(
            runtime.import_model,
            model_id,
            tmp_name,
            overwrite=overwrite,
            deploy=deploy,
            origin=origin,
        )
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)


@router.get("/models/{model_id}/metrics")
def model_metrics(model_id: int, request: Request) -> dict[str, Any]:
    """``metrics.json`` 全文（混淆矩阵、每类指标、训练曲线）。"""
    return get_runtime(request).model_metrics(model_id)


@router.post(
    "/models/{model_id}/train", response_model=JobIdOut, status_code=status.HTTP_202_ACCEPTED
)
def train_model(model_id: int, request: Request, body: TrainIn | None = None) -> dict[str, Any]:
    """提交训练任务；已有训练 → 409；样本不足 → 400 ``VALIDATION``（``detail.insufficient``）。"""
    body = body or TrainIn()
    return get_runtime(request).train_model(model_id, body.classes)


@router.post(
    "/models/{model_id}/check", response_model=JobIdOut, status_code=status.HTTP_202_ACCEPTED
)
def check_model(model_id: int, request: Request) -> dict[str, Any]:
    """提交样本详细检查（把样本分 5 份轮流训练，每张都由没见过它的模型判一次）。

    已有训练或检查任务 → 409；样本不足 → 400 ``VALIDATION``（``detail.insufficient``）。用时约为一次训练的数倍。
    """
    return get_runtime(request).check_model(model_id)


@router.get("/models/{model_id}/check", response_model=ModelCheckOut)
def model_check(model_id: int, request: Request) -> dict[str, Any]:
    """上一次详细检查的结果：判错的样本（带编号和图片地址）、混淆矩阵、预计用时。"""
    return get_runtime(request).model_check(model_id)


# ---- 任务 ----


@router.get("/jobs", response_model=list[JobOut])
def list_jobs(
    request: Request, active: bool = Query(False, description="只列排队 / 运行中的任务")
) -> list[dict[str, Any]]:
    """任务列表（含最近结束的历史）。"""
    return get_runtime(request).list_jobs(active)


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str, request: Request) -> dict[str, Any]:
    """单个任务；不存在 → 404。"""
    return get_runtime(request).get_job(job_id)


@router.post("/jobs/{job_id}/cancel", response_model=CancelledOut)
def cancel_job(job_id: str, request: Request, body: RequestIdBody | None = None) -> dict[str, Any]:
    """请求取消；不存在 / 已结束 → ``cancelled=false``。"""
    return get_runtime(request).cancel_job(job_id)
