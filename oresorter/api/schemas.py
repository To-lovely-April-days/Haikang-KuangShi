"""请求/响应模型（与 docs/03 一一对应；字段名就是接口字段名）。

约定：

- 请求体只做 **类型与必填** 校验；取值范围来自配置（``ConfigService.limits()``），由
  ``RuntimeService`` / ``ConfigService`` 校验并以 ``PARAM_OUT_OF_RANGE`` 拒绝，这里不写死数值；
- 所有写操作请求体可带 ``request_id``（幂等键，见 ``oresorter.api.idempotency``）；
- 响应模型主要服务于 OpenAPI 文档：路由直接返回 service 的 dict，``extra="allow"`` 让 service
  附带的补充字段（如 ``warnings`` / ``since_start``）原样透出。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RunStateName = Literal["stopped", "running", "paused", "sampling", "fault"]
JobStatusName = Literal["queued", "running", "succeeded", "failed", "cancelled"]
JobTypeName = Literal["capture", "train", "deploy", "valve_test", "backup", "fleet_deploy", "check"]
ParamSection = Literal["valve", "clean", "feed", "outputs", "machine", "blow", "capture"]


class _In(BaseModel):
    """请求体基类：未知字段拒绝（400 VALIDATION），便于发现拼写错误。"""

    model_config = ConfigDict(extra="forbid")


class _Out(BaseModel):
    """响应体基类：允许 service 附加文档未列出的补充字段。"""

    model_config = ConfigDict(extra="allow")


# --------------------------------------------------------------------------------------
# 通用
# --------------------------------------------------------------------------------------


class ErrorDetail(BaseModel):
    code: str
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)


class ErrorBody(BaseModel):
    error: ErrorDetail


class RequestIdBody(_In):
    """所有写操作可带的幂等键（也可放在 ``X-Request-Id`` 头）。"""

    request_id: str | None = Field(None, max_length=128)


class AcceptedOut(_Out):
    accepted: bool = True


# --------------------------------------------------------------------------------------
# 系统
# --------------------------------------------------------------------------------------


class HealthOut(BaseModel):
    ok: bool = True
    version: str


class DiagStepOut(BaseModel):
    key: Literal["program", "sdk", "nic", "network", "camera"]
    title: str
    status: Literal["ok", "fail", "wait"]
    code: str | None = Field(None, description="失败原因代码，页面据此显示处理办法")
    detail: str = ""


class CameraDiagOut(_Out):
    camera_id: int
    name: str
    kind: str
    online: bool
    failed_step: int | None = Field(None, description="没通过的那一步（1~5）；全部通过为 null")
    steps: list[DiagStepOut]
    camera: dict[str, Any]
    autostart: bool | None = Field(
        None, description="开机自启动是否开启；未安装为系统服务时为 null"
    )
    mcu_connected: bool
    version: str
    checked_at: str


class SavedOut(_Out):
    saved: bool = True
    backup_path: str | None = None


class PowerOut(_Out):
    accepted: bool = True
    action: Literal["poweroff", "reboot"] | None = None


class FaultOut(_Out):
    code: str
    since: str
    detail: str = ""


class StateOut(_Out):
    """``GET /state`` 全量快照（docs/03 §3）。"""

    time: str
    uptime_total_s: int
    run_state: RunStateName
    deployed_model_id: int | None
    cameras: list[dict[str, Any]]
    mcu: dict[str, Any]
    faults: list[FaultOut]
    jobs: list[dict[str, Any]]
    stats: dict[str, Any]
    version: str
    pipeline: dict[str, Any] | None = None


class SystemInfoOut(_Out):
    version: str
    hostname: str
    platform: str | None = None
    python: str | None = None
    data_dir: str | None = None
    disk_total_mb: int
    disk_free_mb: int
    cpu_percent: float
    mem_percent: float
    temperatures_c: dict[str, float]
    gpu_percent: float | None
    ips: dict[str, list[str]]
    pid: int | None = None
    preview_max_fps: int | None = None


# --------------------------------------------------------------------------------------
# 运行控制
# --------------------------------------------------------------------------------------


class RunOut(_Out):
    run_state: RunStateName
    mcu_ack: bool | None


class DensityBucketOut(_Out):
    """某一段占用率下的统计；``*_ms`` 为 ``[平均, 最大]``。"""

    from_pct: int
    to_pct: int
    seconds: float
    chunks: int
    stones: int
    wait_ms: list[float]
    segment_ms: list[float]
    classify_ms: list[float]
    over_budget_pct: float
    dropped: int
    eject_late: int


class DensityOut(_Out):
    """``GET /run/density``：石头密度自动记录的汇总。"""

    camera_id: int
    run_no: int
    running: bool
    started_at: str | None
    elapsed_s: float
    occupancy_pct: float
    level: Literal["empty", "low", "mid", "high"]
    occupancy_1min_pct: float
    occupancy_max_pct: float
    budget_ms: float
    dropped: int
    eject_late: int
    recovered: int
    images: int
    failed: bool
    buckets: list[DensityBucketOut]


class ScoreThumbOut(_Out):
    """分数记录里留下的一颗矿石。"""

    id: int
    score: int = Field(description="分数，0~255 的刻度（与 blow.min_confidence 同一把尺子）")
    score_pct: float
    cls: str
    conf: float
    blown: bool


class ScoresOut(_Out):
    """``GET /run/scores``：一次分选里每颗矿石的分数分布。"""

    camera_id: int
    available: bool
    running: bool
    classes: list[str]
    total: int
    blown: int
    excluded: int
    hist: list[int]
    thumbs: list[ScoreThumbOut]
    threshold: int
    would_blow: int


class StatsOut(_Out):
    """``state.stats`` / ``GET /run/stats``：速率为 int，延迟分位数为 float，累计值自本次 start 起。"""

    particles_per_min: int
    blown_per_min: int
    per_class_per_min: dict[str, int]
    chunk_latency_ms_p50: float
    chunk_latency_ms_p99: float
    chunk_latency_ms_max: float
    chunks_total: int
    dropped_chunks: int
    particles_total: int
    blown_total: int
    per_class_total: dict[str, int]
    since: str | None = None
    elapsed_s: float
    since_start: dict[str, Any] | None = None
    pipelines: dict[str, Any] | None = None


# --------------------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------------------


class ParamsOut(_Out):
    valve: dict[str, Any]
    clean: dict[str, Any]
    feed: dict[str, Any]
    outputs: dict[str, Any]
    machine: dict[str, Any] = Field(default_factory=dict)
    blow: dict[str, Any]
    capture: dict[str, Any]
    limits: dict[str, Any]


class ParamsApplyOut(_Out):
    applied: dict[str, Any]
    mcu_ack: bool | None = Field(
        None, description="null=该分组不下发下位机；false=已持久化但未确认"
    )
    warnings: list[str] = Field(default_factory=list)


class ClassesOut(_Out):
    class_names: list[str]
    max_models: int


class ClassesIn(RequestIdBody):
    class_names: list[str] = Field(..., min_length=1)


# --------------------------------------------------------------------------------------
# 相机 / 喷阀检测
# --------------------------------------------------------------------------------------


class CameraOut(_Out):
    id: int
    name: str
    model: str | None = None
    serial: str | None = None
    ip: str | None = None
    connected: bool
    streaming: bool = False
    nozzles: int


class CameraParamsOut(_Out):
    awb_mode: Literal["off", "once", "continuous"]
    exposure_us: float
    preamp_gain: float | None = None
    preamp_gain_options: list[float] = Field(default_factory=list)
    width: int
    offset_x: int
    height: int
    runtime_chunk_lines: int
    start_px: int
    end_px: int
    nozzle_reverse: bool = False
    line_rate_hz: int
    trigger: Literal["internal", "encoder"]
    nozzles: int | None = None
    limits: dict[str, Any] | None = None


class CameraParamsApplyOut(_Out):
    applied: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)


class AppliedOut(_Out):
    applied: bool = True


class NozzleRangeOut(BaseModel):
    nozzle: int
    px_from: int
    px_to: int


class NozzleMapOut(_Out):
    start_px: int
    end_px: int
    nozzles: int
    quotient: int
    remainder: int
    reverse: bool = False
    ranges: list[NozzleRangeOut]


class SnapshotIn(RequestIdBody):
    height: int | None = Field(None, description="采集行数；缺省取相机配置 height")
    max_width: int = Field(2000, description="缩放后最大宽度（像素）")
    overlay: bool = False


class SnapshotOut(_Out):
    image_url: str
    width: int
    height: int
    warnings: list[str] = Field(default_factory=list)
    count: int | None = None


class BackgroundColumnOut(BaseModel):
    learned: bool
    width: int | None = None
    frames: int | None = None
    learned_at: str | None = None


class BackgroundOut(_Out):
    camera_id: int
    bg_mode: str
    bg_color: list[int]
    bg_threshold: float
    ready: bool = Field(description="当前背景模式是否可用（column 模式需已学习）")
    column: BackgroundColumnOut


class BackgroundLearnIn(RequestIdBody):
    frames: int | None = Field(
        None, description="学习用的空皮带帧数；缺省取 capture.bg_learn_frames"
    )
    apply: bool = Field(True, description="学习后把 capture.bg_mode 切到 column")


class BackgroundLearnOut(_Out):
    camera_id: int
    bg_mode: str
    width: int
    frames: int
    learned_at: str | None = None
    seconds: float
    image_url: str
    warnings: list[str] = Field(default_factory=list)


class BackgroundColorIn(RequestIdBody):
    roi: list[int] | None = Field(
        None, description="[x0, y0, x1, y1] 原图像素坐标（左闭右开）；缺省整幅图"
    )
    height: int | None = Field(None, description="采集行数；缺省取相机配置 height")
    apply: bool = Field(True, description="把 capture.bg_mode 切到 color 并写入 bg_color")


class BackgroundColorOut(_Out):
    camera_id: int
    bg_color: list[int]
    applied: bool
    bg_mode: str
    bg_threshold: float
    distance_p99: float
    roi: list[int]
    image_url: str
    width: int
    height: int
    warnings: list[str] = Field(default_factory=list)


class CapturePreviewIn(RequestIdBody):
    camera_id: int
    settings: dict[str, Any] | None = Field(None, description="临时覆盖的采集设置（不持久化）")


class ParticleOut(BaseModel):
    bbox: list[int]
    area_px: int


class CapturePreviewOut(_Out):
    image_url: str
    particles: list[ParticleOut]
    count: int
    width: int | None = None
    height: int | None = None
    warnings: list[str] = Field(default_factory=list)


class ValveTestSingleIn(RequestIdBody):
    hole: int
    duration_ms: float | None = None


class BlowRangeIn(RequestIdBody):
    first: int
    last: int
    duration_ms: float | None = None


class ValveTestCycleIn(RequestIdBody):
    from_: int = Field(..., alias="from")
    to: int
    interval_ms: int = 200
    duration_ms: float | None = None
    once: bool = Field(False, description="从 from 到 to 各吹一次就结束，不循环（总控开机自检用）")

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class JobIdOut(_Out):
    job_id: str


class StoppedOut(_Out):
    stopped: bool = True


class ValveResetOut(_Out):
    accepted: bool = True
    mcu_ack: bool | None = True


# --------------------------------------------------------------------------------------
# 模型 / 任务
# --------------------------------------------------------------------------------------


class ModelClassOut(BaseModel):
    name: str
    sample_count: int
    enabled: bool
    changed: bool = Field(False, description="上次训练之后该类样本是否有增删")


class ModelOut(_Out):
    id: int
    name: str | None = None
    description: str | None = None
    created_at: str | None = None
    trained_at: str | None = None
    deployed: bool = False
    algo: str | None = None
    image_size: int | None = None
    proc_scale: int = Field(1, description="按缩小几倍的图训练的：1 = 原像素，2 = 降像素处理")
    classes: list[ModelClassOut] = Field(default_factory=list)
    metrics_summary: dict[str, Any] | None = None
    needs_retrain: bool = Field(False, description="已训练且训练后样本有改动，需要重新训练")
    origin: dict[str, Any] | None = Field(
        None, description="从模型包导入的模型的来源信息；本机训练的为 null"
    )


# ---- 总控 / 多盒子（docs/03 §14）----

BoxLayerName = Literal["upper", "lower", "none"]


class BoxOut(_Out):
    id: int
    host: str = Field("", description="盒子地址（IP 或主机名）；空 = 还没填")
    port: int = 8000
    layer: BoxLayerName = "none"
    front_camera: int = Field(description="正面相机编号（2N−1）")
    back_camera: int = Field(description="背面相机编号（2N）")
    back_camera_enabled: bool = Field(False, description="背面相机是否启用（暂未支持，恒为 false）")
    url: str | None = Field(None, description="这个盒子自己的界面地址")


class FleetOut(_Out):
    role: Literal["sorter", "master"]
    max_boxes: int
    layers: list[str]
    boxes: list[BoxOut] = Field(default_factory=list, description="非总控时为空")


class BoxPatchIn(RequestIdBody):
    host: str | None = None
    port: int | None = Field(None, ge=1, le=65535)
    layer: BoxLayerName | None = None


class BoxStatusOut(_Out):
    id: int
    configured: bool
    online: bool
    error: str | None = None
    run_state: str | None = None
    version: str | None = None
    faults: list[str | None] = Field(default_factory=list)
    model: dict[str, Any] | None = Field(
        None, description="正在用的模型 {id, name, trained_at, origin}"
    )


class FleetDeployIn(RequestIdBody):
    source_box: int = Field(ge=1, description="模型在哪个盒子上")
    model_id: int = Field(ge=1, description="来源盒子上的模型编号")
    layer: Literal["upper", "lower"] | None = Field(None, description="部署到哪一层")
    box_ids: list[int] | None = Field(None, description="只部署到这些盒子（给了就不看 layer）")
    target_model_id: int | None = Field(
        None, ge=1, description="放到目标盒子的哪个编号（缺省与来源同编号）"
    )


class LicenseCodeIn(RequestIdBody):
    code: str = Field(description="16 位数字，可以带空格或横线")


class LicenseSettingsIn(RequestIdBody):
    remind_days: int = Field(description="到期前几天开始提醒，1~30")


class LicenseOut(_Out):
    """``GET /license``；分选盒子只有 ``role`` 和 ``locked``。字段见 docs/03 §16。"""

    role: str
    locked: bool


class EngineerLoginIn(RequestIdBody):
    password: str


class EngineerPasswordIn(RequestIdBody):
    old: str
    new: str = Field(description="4~12 位数字")


class OkOut(_Out):
    ok: bool


class SystemLockIn(RequestIdBody):
    locked: bool


class SystemLockOut(_Out):
    locked: bool


class MachineStartIn(RequestIdBody):
    force: bool = Field(False, description="有通讯故障时，操作工已经确认仍要运行")


class MachineAcceptedOut(_Out):
    accepted: bool
    state: str


class MachineOutputsOut(_Out):
    outputs: dict[str, bool]
    mcu_ack: bool = Field(description="false = 主控板没应答，状态已记下，连上后补发")


class MachineOut(_Out):
    """``GET /machine``；非总控只有 ``enabled=false``。字段见 docs/03 §15。"""

    enabled: bool


class MachineFaultsOut(_Out):
    active: int
    items: list[dict[str, Any]]


class FleetLayerParamsOut(_Out):
    layer: str
    source_box: int
    valve: dict[str, Any]
    blow: dict[str, Any]
    limits: dict[str, Any]
    differs: dict[str, list[int]]
    classes: list[str] | None = None
    boxes: list[dict[str, Any]]


class FleetLayerApplyOut(_Out):
    layer: str
    section: str
    applied: dict[str, Any] | None
    ok: int
    failed: int
    boxes: list[dict[str, Any]]


class FleetLayerScoresOut(_Out):
    layer: str
    available: bool
    running: bool
    total: int
    blown: int
    hist: list[int]
    boxes: list[int]


class FleetRunIn(RequestIdBody):
    action: Literal["start", "pause", "stop"]
    layer: Literal["upper", "lower", "all"] | None = Field(
        None, description="哪一层；all = 全部在用的盒子"
    )
    box_ids: list[int] | None = Field(None, description="只操作这些盒子（给了就不看 layer）")


class FleetCopyIn(RequestIdBody):
    source_box: int = Field(ge=1, description="以哪个盒子的设置为准")
    items: list[Literal["blow", "camera"]] = Field(
        description="blow = 吹气设置；camera = 相机曝光与行频（不含白平衡）"
    )
    layer: Literal["upper", "lower"] | None = None
    box_ids: list[int] | None = None


class FleetBoxResultOut(_Out):
    model_config = ConfigDict(extra="allow")

    id: int
    ok: bool
    message: str


class FleetBatchOut(_Out):
    model_config = ConfigDict(extra="allow")

    ok: int
    failed: int
    boxes: list[FleetBoxResultOut]


class FleetDeployStartedOut(_Out):
    job_id: str
    targets: list[int]


class ModelImportOut(_Out):
    model: ModelOut
    source: dict[str, Any] | None = Field(None, description="模型包 manifest 里的来源信息")
    warnings: list[str] = Field(
        default_factory=list, description="模型包里的相机参数与本机差得多时的提示"
    )
    deploy_job_id: str | None = Field(None, description="deploy=true 时提交的部署任务")


class ModelCreateIn(RequestIdBody):
    name: str = ""
    description: str = ""


class ModelPatchIn(RequestIdBody):
    name: str | None = None
    description: str | None = None


class ModelDeletedOut(_Out):
    deleted: bool = True
    id: int


class BackupIn(RequestIdBody):
    target_id: int
    overwrite: bool = False


class TrainIn(RequestIdBody):
    classes: list[str] | None = Field(None, description="省略 = 该模型所有有样本的类别")


class JobOut(_Out):
    job_id: str
    type: JobTypeName
    model_id: int | None = None
    status: JobStatusName
    progress: float
    stage: str | None = None
    message: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    result: dict[str, Any] | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class CancelledOut(_Out):
    cancelled: bool


class CheckItemOut(_Out):
    """详细检查里判错的一张样本。"""

    n: int = Field(description="编号，从 1 起；同一次检查结果内不变")
    cls: str = Field(description="采样时标注的类别")
    pred: str = Field(description="识别成的类别")
    conf: float = Field(description="识别成该类别的把握（0~1）")
    sample_id: str
    thumb_url: str | None = Field(None, description="样本已被彻底清除时为空")
    image_url: str | None = None
    exists: bool = Field(description="样本是否还在样本库里（删除后为 false，回收站里的仍带图）")


class ModelCheckOut(_Out):
    """样本详细检查的结果。``available=false`` 时只有 ``estimate_s`` 有意义。"""

    available: bool
    stale: bool = Field(False, description="检查之后样本有增删（新采的没查过、删掉的仍列着）")
    estimate_s: float | None = Field(
        None, description="按上一次训练估的检查用时（秒）；没训练过为空"
    )
    checked_at: str | None = None
    classes: list[str] = Field(default_factory=list)
    folds: int | None = None
    epochs: int | None = None
    duration_s: float | None = None
    total: int = Field(0, description="一共判了多少张样本")
    accuracy: float | None = None
    labels: list[str] = Field(default_factory=list)
    matrix: list[list[int]] = Field(default_factory=list, description="行 = 标注，列 = 识别结果")
    stop_reason: str | None = None
    misjudged: list[CheckItemOut] = Field(default_factory=list)


# --------------------------------------------------------------------------------------
# 样本
# --------------------------------------------------------------------------------------


class CaptureIn(RequestIdBody):
    camera_id: int
    max_samples: int = 200
    max_frames: int | None = 50
    timeout_s: float = 120.0


class SampleOut(_Out):
    sample_id: str
    thumb_url: str
    image_url: str
    created_at: str
    camera_id: int
    bbox: list[int]
    area_px: int
    deleted: bool = False


class SampleListOut(_Out):
    total: int
    items: list[SampleOut]


class SampleDeletedOut(_Out):
    deleted: bool
    undo_batch: str | None = None


class SamplesDeleteIn(RequestIdBody):
    ids: list[str] = Field(..., min_length=1)


class SamplesDeletedOut(_Out):
    deleted: int
    undo_batches: list[str] = Field(default_factory=list)


class RestoredOut(_Out):
    restored: bool


class UndoDeleteOut(_Out):
    restored: int


class ClearedOut(_Out):
    deleted: int
    undo_batch: str | None = None
