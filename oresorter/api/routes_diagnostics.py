"""设备检测：``/diagnostics/camera`` 接口与内置检测页（docs/03 §13）。

检测页是一个不依赖外网的单文件网页（``oresorter/api/web/check.html``），挂在站点根路径 ``/`` 与 ``/check``：
客户用浏览器打开算力盒地址就能看到相机是否在线，不在线时按页面上的步骤处理。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.responses import HTMLResponse

from oresorter.api.routes_system import get_ctx
from oresorter.api.schemas import CameraDiagOut, RequestIdBody
from oresorter.runtime.context import AppContext
from oresorter.runtime.diagnostics import camera_diagnostics

router = APIRouter(tags=["diagnostics"])

CHECK_PAGE = Path(__file__).parent / "web" / "check.html"


@router.get("/diagnostics/camera", response_model=CameraDiagOut)
def diagnostics_camera(
    request: Request,
    camera_id: int | None = Query(None, description="相机编号；缺省取第一台"),
) -> dict[str, Any]:
    """相机连接五步检测：程序 → 相机软件 → 相机网口 → 相机网络 → 相机连接。"""
    return camera_diagnostics(get_ctx(request), camera_id)


@router.post("/diagnostics/camera/recheck", response_model=CameraDiagOut)
def diagnostics_camera_recheck(
    request: Request,
    camera_id: int | None = Query(None, description="相机编号；缺省取第一台"),
    body: RequestIdBody | None = None,
) -> dict[str, Any]:
    """立即重新检测：跳过缓存，并马上重试打开还没连上的相机。"""
    ctx = get_ctx(request)
    ctx.retry_camera_open(now=True)
    return camera_diagnostics(ctx, camera_id, fresh=True)


def register(app: FastAPI, ctx: AppContext) -> None:
    """把检测页挂到 ``/`` 与 ``/check``（不进 OpenAPI）。"""

    def check_page() -> HTMLResponse:
        return HTMLResponse(
            CHECK_PAGE.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"}
        )

    app.add_api_route("/", check_page, methods=["GET"], include_in_schema=False)
    app.add_api_route("/check", check_page, methods=["GET"], include_in_schema=False)
