"""运行控制：POST /run/start|pause|stop、GET /run/stats、GET /run/density、GET /run/scores（docs/03 §4）。

业务规则（409 原因、MCU 下发、流水线启停）全部在 ``RuntimeService`` 中，这里只做转发。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse, Response

from oresorter.api.routes_system import get_runtime
from oresorter.api.schemas import DensityOut, RequestIdBody, RunOut, ScoresOut, StatsOut

router = APIRouter(tags=["run"])


@router.post("/run/start", response_model=RunOut)
def run_start(request: Request, body: RequestIdBody | None = None) -> dict[str, Any]:
    """开始运行：前置条件不满足 → 409 ``CONFLICT``，``detail.reasons`` 给出原因枚举。"""
    return get_runtime(request).start()


@router.post("/run/pause", response_model=RunOut)
def run_pause(request: Request, body: RequestIdBody | None = None) -> dict[str, Any]:
    """暂停（停吹气，继续分类统计）。"""
    return get_runtime(request).pause()


@router.post("/run/stop", response_model=RunOut)
def run_stop(request: Request, body: RequestIdBody | None = None) -> dict[str, Any]:
    """停止；``fault`` 态下返回 200 ``run_state=fault``；``sampling`` 态下取消采样。"""
    return get_runtime(request).stop()


@router.get("/run/stats", response_model=StatsOut)
def run_stats(request: Request) -> dict[str, Any]:
    """与 ``state.stats`` 同结构，另含 ``since_start`` 累计与各流水线统计。"""
    return get_runtime(request).run_stats()


@router.get("/run/density", response_model=DensityOut)
def run_density(
    request: Request,
    camera_id: int | None = Query(None, description="相机编号；缺省取第一台"),
) -> dict[str, Any]:
    """本次（停止后为最近一次）分选的石头密度：占用率、按占用率分段的各环节耗时。"""
    return get_runtime(request).density(camera_id)


@router.get("/run/density/export", response_class=FileResponse)
def run_density_export(
    request: Request,
    camera_id: int | None = Query(None, description="相机编号；缺省取第一台"),
) -> FileResponse:
    """最近一次分选的记录（zip：每秒一行的 csv、汇总 json、最密的画面）；分选中 → 409。"""
    path = get_runtime(request).export_density(camera_id)
    return FileResponse(path, media_type="application/zip", filename=path.name)


@router.get("/run/scores", response_model=ScoresOut)
def run_scores(
    request: Request,
    camera_id: int | None = Query(None, description="相机编号；缺省取第一台"),
) -> dict[str, Any]:
    """本次（停止后为最近一次）分选里每颗矿石的分数分布，和各分数段留下的小图清单。"""
    return get_runtime(request).scores(camera_id)


@router.get("/run/scores/thumbs/{thumb_id}", response_class=Response)
def run_score_thumb(
    request: Request,
    thumb_id: int,
    camera_id: int | None = Query(None, description="相机编号；缺省取第一台"),
) -> Response:
    """分数记录里的一张矿石小图（JPEG）；编号取自 ``GET /run/scores`` 的 ``thumbs[].id``。"""
    data = get_runtime(request).score_thumb(thumb_id, camera_id)
    # 编号不会重复使用，同一个编号永远是同一张图
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})
