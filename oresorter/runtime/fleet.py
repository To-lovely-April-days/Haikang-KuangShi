"""总控：管理同一台设备上的其它算力盒（docs/01 §3.6、docs/03 §14）。

一台设备最多 12 个分选盒子（每个带自己的相机和阀板），外加一台总控盒子。总控跑的是同一份程序，
``fleet.role = master``；它不做分选，只通过各盒子自己的 HTTP 接口（docs/03）去查状态、取模型包、
推模型包。分选盒子之间互不通信，也不需要知道总控的存在。

本模块：

- :class:`BoxClient` — 访问一个盒子的 HTTP 客户端（标准库 ``urllib``，不依赖第三方包；每次调用都带超时）；
- :class:`FleetService` — 盒子名单、在线状态汇总、"把某盒子上训练好的模型部署到一层"的后台任务。

网络约定：只走交换机那个网口；盒子掉线 / 超时一律变成 :class:`BoxError`，不会拖垮总控，也不影响
其它盒子的部署（各盒子并行、各自成败）。
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from oresorter.api.errors import ApiError
from oresorter.config import BoxConfig, FleetConfig
from oresorter.data import bundle
from oresorter.fsutil import ensure_dir
from oresorter.log import get_logger
from oresorter.runtime.jobs import JobHandle, JobType

if TYPE_CHECKING:
    from oresorter.runtime.context import AppContext

log = get_logger(__name__)

API_PREFIX = "/api/v1"
STATUS_CACHE_S = 2.0
"""在线状态的缓存时间：界面每几秒轮询一次，多个界面同时开着也只查一轮。"""
JOB_POLL_S = 1.0
FLEET_EXPORT_DIR = "exports"
FLEET_BUNDLES_KEPT = 2
_CHUNK = 1024 * 1024

STATS_KEYS = ("particles_per_min", "blown_per_min", "particles_total", "blown_total")
"""汇总到总控的计数（取自各盒子 ``GET /state`` 的 ``stats``）。"""
RUN_ACTIONS = ("start", "pause", "stop")
COPY_ITEMS = ("blow", "camera")
CAMERA_COPY_FIELDS = ("exposure_us", "line_rate_hz")
CAMERA_COPY_OPTIONAL = ("preamp_gain",)  # 来源相机读得到才复制
"""按层统一的相机成像参数。白平衡系数不复制：每台相机和光源都有个体差异，要各自对着白纸做。"""
RUN_TIMEOUT_S = 15.0
"""一键启停时等一个盒子答复的上限（开始运行要下发下位机、建流水线，比查状态慢）。"""

LAYER_NAMES = {"upper": "上层", "lower": "下层", "none": "未用"}
LAYER_SECTIONS = ("valve", "blow")
"""总控上按层统一改的参数分组：喷阀参数（含延时）、吹气设置。"""
VALVE_ACTIONS = {
    "single": "/valve/test/single",
    "cycle": "/valve/test/cycle",
    "stop": "/valve/test/stop",
    "reset": "/valve/reset",
}


class BoxError(Exception):
    """访问某个盒子失败。``code``：``OFFLINE``（连不上 / 超时）或盒子返回的错误码。"""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status: int | None = None,
        detail: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.detail = detail or {}


class Transport(Protocol):
    """一次 HTTP 请求。测试里换成直连另一个应用实例的假实现。"""

    def __call__(
        self,
        method: str,
        url: str,
        *,
        timeout: float,
        body: bytes | None = None,
        body_file: Path | None = None,
        dest: Path | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, bytes]:
        """返回 ``(状态码, 响应体)``；给了 ``dest`` 时把 2xx 的响应体写进文件并返回空字节串。

        连不上 / 超时抛 ``OSError``（含 ``urllib.error.URLError``、``socket.timeout``）。
        """
        ...


def urllib_transport(
    method: str,
    url: str,
    *,
    timeout: float,
    body: bytes | None = None,
    body_file: Path | None = None,
    dest: Path | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    """默认传输：标准库 ``urllib``，不走系统代理（盒子都在本地交换机上）。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    hdrs = dict(headers or {})
    fh = None
    data: Any = body
    try:
        if body_file is not None:
            fh = open(body_file, "rb")  # noqa: SIM115 —— 要活到请求发完
            data = fh
            hdrs["Content-Length"] = str(body_file.stat().st_size)
        req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
        try:
            with opener.open(req, timeout=timeout) as resp:
                if dest is None:
                    return resp.status, resp.read()
                with open(dest, "wb") as out:
                    while True:
                        chunk = resp.read(_CHUNK)
                        if not chunk:
                            break
                        out.write(chunk)
                return resp.status, b""
        except urllib.error.HTTPError as e:
            return e.code, e.read()
    finally:
        if fh is not None:
            fh.close()


class BoxClient:
    """访问一个分选盒子的接口。所有方法失败都抛 :class:`BoxError`。"""

    def __init__(self, box: BoxConfig, transport: Transport = urllib_transport):
        self.box = box
        self.base = f"http://{box.host}:{box.port}{API_PREFIX}"
        self._transport = transport

    def _url(self, path: str, params: dict[str, Any] | None = None) -> str:
        url = self.base + path
        if params:
            clean = {
                k: (str(v).lower() if isinstance(v, bool) else v)
                for k, v in params.items()
                if v is not None
            }
            url += "?" + urllib.parse.urlencode(clean)
        return url

    def _call(self, method: str, path: str, *, timeout: float, **kw: Any) -> bytes:
        params = kw.pop("params", None)
        try:
            status, body = self._transport(method, self._url(path, params), timeout=timeout, **kw)
        except (TimeoutError, OSError) as e:
            reason = getattr(e, "reason", None) or e
            raise BoxError("OFFLINE", f"连不上（{reason}）") from e
        if 200 <= status < 300:
            return body
        code, message = "INTERNAL", f"盒子返回 {status}"
        detail: dict[str, Any] = {}
        try:
            err = json.loads(body.decode("utf-8")).get("error") or {}
            code = str(err.get("code") or code)
            message = str(err.get("message") or message)
            if isinstance(err.get("detail"), dict):
                detail = err["detail"]
        except (ValueError, AttributeError, UnicodeDecodeError):
            pass
        raise BoxError(code, message, status=status, detail=detail)

    def get_json(self, path: str, *, timeout: float) -> Any:
        body = self._call("GET", path, timeout=timeout)
        try:
            return json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise BoxError("INTERNAL", "盒子返回的不是 JSON") from e

    def post_json(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float,
        params: dict[str, Any] | None = None,
    ) -> Any:
        body = self._call(
            "POST",
            path,
            timeout=timeout,
            params=params,
            body=json.dumps(payload or {}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return json.loads(body.decode("utf-8")) if body else None

    def put_json(self, path: str, payload: dict[str, Any], *, timeout: float) -> Any:
        body = self._call(
            "PUT",
            path,
            timeout=timeout,
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return json.loads(body.decode("utf-8")) if body else None

    def download(self, path: str, dest: Path, *, timeout: float) -> None:
        self._call("GET", path, timeout=timeout, dest=dest)

    def upload(self, path: str, file: Path, *, timeout: float, params: dict[str, Any]) -> Any:
        body = self._call(
            "POST",
            path,
            timeout=timeout,
            params=params,
            body_file=file,
            headers={"Content-Type": "application/zip"},
        )
        return json.loads(body.decode("utf-8")) if body else None


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class FleetService:
    """总控的业务入口（路由层只调这里）。非总控的盒子上，除 ``describe`` 外的方法都返回 409。"""

    def __init__(
        self,
        ctx: AppContext,
        *,
        transport: Transport = urllib_transport,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.ctx = ctx
        self.transport = transport
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._status_cache: tuple[float, list[dict[str, Any]]] | None = None
        self._deploy_state: dict[str, Any] | None = None

    # ------------------------------------------------------------------ 基础
    @property
    def cfg(self) -> FleetConfig:
        return self.ctx.cfg.fleet

    @property
    def is_master(self) -> bool:
        return self.cfg.role == "master"

    def _require_master(self) -> None:
        if not self.is_master:
            raise ApiError("CONFLICT", "本机不是总控，不能管理其它盒子", {"role": self.cfg.role})

    def _client(self, box: BoxConfig) -> BoxClient:
        return BoxClient(box, self.transport)

    def _configured(self, box_id: int) -> BoxConfig:
        box = self.cfg.box(box_id)
        if not box.host:
            raise ApiError("CONFLICT", f"{box_id} 号盒子还没填地址", {"box_id": box_id})
        return box

    @staticmethod
    def _box_doc(box: BoxConfig) -> dict[str, Any]:
        return {
            "id": box.id,
            "host": box.host,
            "port": box.port,
            "layer": box.layer,
            # 相机编号按现场图固定：N 号盒子正面 2N−1、背面 2N。背面相机（一个盒子带两台）还没做，只留位置
            "front_camera": 2 * box.id - 1,
            "back_camera": 2 * box.id,
            "back_camera_enabled": False,
            "url": f"http://{box.host}:{box.port}/hmi/" if box.host else None,
        }

    # ------------------------------------------------------------------ 名单
    def describe(self) -> dict[str, Any]:
        """``GET /fleet``：角色 + 1..max_boxes 全部编号（没填的也占一行）。"""
        cfg = self.cfg
        return {
            "role": cfg.role,
            "max_boxes": cfg.max_boxes,
            "layers": list(LAYER_NAMES),
            "boxes": (
                [self._box_doc(cfg.box(i)) for i in range(1, cfg.max_boxes + 1)]
                if self.is_master
                else []
            ),
        }

    def update_box(self, box_id: int, patch: dict[str, Any]) -> dict[str, Any]:
        """``PUT /fleet/boxes/{id}``：改地址 / 端口 / 所在层，立即保存。"""
        self._require_master()
        box = self.ctx.config.update_box(box_id, patch)
        with self._lock:
            self._status_cache = None
        return self._box_doc(box)

    # ------------------------------------------------------------------ 状态
    def _probe(self, box: BoxConfig) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "id": box.id,
            "configured": bool(box.host),
            "online": False,
            "error": None,
            "run_state": None,
            "version": None,
            "locked": None,
            "faults": [],
            "model": None,
            "stats": None,
        }
        if not box.host:
            return doc
        client = self._client(box)
        timeout = self.cfg.request_timeout_s
        try:
            state = client.get_json("/state", timeout=timeout)
            doc.update(
                online=True,
                run_state=state.get("run_state"),
                version=state.get("version"),
                locked=state.get("locked"),
                faults=[f.get("code") for f in state.get("faults") or [] if isinstance(f, dict)],
                stats={k: (state.get("stats") or {}).get(k, 0) for k in STATS_KEYS},
            )
            if state.get("deployed_model_id") is not None:
                cur = client.get_json("/models/current", timeout=timeout)
                if isinstance(cur, dict):
                    doc["model"] = {
                        "id": cur.get("id"),
                        "name": cur.get("name"),
                        "trained_at": cur.get("trained_at"),
                        "origin": cur.get("origin"),
                    }
        except BoxError as e:
            doc["error"] = e.message
        except Exception as e:  # 盒子返回了意料之外的内容，不能让一个盒子拖垮整张表
            doc["error"] = f"状态读取失败: {type(e).__name__}"
            log.warning("读取盒子状态异常", extra={"box": box.id, "err": str(e)})
        return doc

    def _map(self, fn: Callable[[BoxConfig], Any], boxes: Sequence[BoxConfig]) -> list[Any]:
        """对一批盒子并行执行 ``fn``（每个盒子一个线程，用完即收）。"""
        if not boxes:
            return []
        with ThreadPoolExecutor(max_workers=len(boxes), thread_name_prefix="fleet") as pool:
            return list(pool.map(fn, boxes))

    def status(self, *, force: bool = False) -> list[dict[str, Any]]:
        """``GET /fleet/status``：各盒子在线与否、运行状态、正在用的模型。"""
        self._require_master()
        now = self._clock()
        with self._lock:
            cached = self._status_cache
            if not force and cached is not None and now - cached[0] < STATUS_CACHE_S:
                return cached[1]
        cfg = self.cfg
        docs = self._map(self._probe, [cfg.box(i) for i in range(1, cfg.max_boxes + 1)])
        with self._lock:
            self._status_cache = (self._clock(), docs)
        return docs

    def box_models(self, box_id: int) -> list[dict[str, Any]]:
        """``GET /fleet/boxes/{id}/models``：某个盒子上的模型列表（只要已创建的）。"""
        self._require_master()
        box = self._configured(box_id)
        try:
            models = self._client(box).get_json("/models", timeout=self.cfg.request_timeout_s)
        except BoxError as e:
            raise ApiError(
                "DEVICE_OFFLINE" if e.code == "OFFLINE" else "INTERNAL",
                f"{box_id} 号盒子：{e.message}",
                {"box_id": box_id, "device": f"box{box_id}"},
            ) from e
        return [m for m in models if isinstance(m, dict) and m.get("created_at")]

    # ------------------------------------------------------------------ 一键启停 / 按层复制设置
    def _each(
        self, boxes: Sequence[BoxConfig], fn: Callable[[BoxClient, BoxConfig], dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """对一批盒子并行执行一个动作，逐盒子给出 ``{"id", "ok", "message", ...}``；一个失败不影响其它。"""

        def one(box: BoxConfig) -> dict[str, Any]:
            try:
                client = self._client(box)
                # 先探一下在不在线：连不上的盒子几秒内就报，不用等满动作本身的超时
                client.get_json("/health", timeout=self.cfg.request_timeout_s)
                return {"id": box.id, "ok": True, "message": "完成", **fn(client, box)}
            except BoxError as e:
                hint = "（该盒子程序太旧，请先升级）" if e.status in (404, 405) else ""
                out: dict[str, Any] = {"id": box.id, "ok": False, "message": e.message + hint}
                if isinstance(e.detail.get("reasons"), list):
                    out["reasons"] = e.detail["reasons"]
                return out
            except (KeyError, TypeError, ValueError, AttributeError) as e:
                return {"id": box.id, "ok": False, "message": f"盒子返回异常: {e}"}

        results = self._map(one, list(boxes))
        with self._lock:
            self._status_cache = None
        return results

    def run(
        self, action: str, *, layer: str | None = None, box_ids: Sequence[int] | None = None
    ) -> dict[str, Any]:
        """``POST /fleet/run``：让一层（或全部 / 指定）盒子一起运行、暂停或停止。

        各盒子各自成败；不能运行的盒子把原因（``reasons``，同 docs/03 §4）带回来。
        """
        self._require_master()
        if action not in RUN_ACTIONS:
            raise ApiError("VALIDATION", f"action 只能是 {list(RUN_ACTIONS)}", {"action": action})
        targets = self._targets(layer, box_ids, allow_all=True)

        def fn(client: BoxClient, box: BoxConfig) -> dict[str, Any]:
            out = client.post_json(f"/run/{action}", timeout=RUN_TIMEOUT_S) or {}
            doc: dict[str, Any] = {"run_state": out.get("run_state")}
            if out.get("mcu_ack") is False:
                doc["message"] = "已执行，但下位机没有确认"
            return doc

        results = self._each(targets, fn)
        ok = sum(1 for r in results if r["ok"])
        log.info("一键启停", extra={"action": action, "ok": ok, "failed": len(results) - ok})
        return {"action": action, "ok": ok, "failed": len(results) - ok, "boxes": results}

    def copy_settings(
        self,
        source_box: int,
        items: Sequence[str],
        *,
        layer: str | None = None,
        box_ids: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """``POST /fleet/copy``：把来源盒子的设置复制到一层（或指定）的其它盒子。

        ``items``：``blow`` = 吹哪几类、最低置信度、粒度范围；``camera`` = 相机曝光、行频、增益（不含白平衡）。
        喷阀标定、吹气延时等跟着盒子走的参数不在其中。来源盒子自己不动。
        """
        self._require_master()
        source = self._configured(source_box)
        wanted = [i for i in dict.fromkeys(items) if i in COPY_ITEMS]
        if not wanted or len(wanted) != len(set(items)):
            raise ApiError(
                "VALIDATION", f"items 只能是 {list(COPY_ITEMS)} 且不能为空", {"items": list(items)}
            )
        targets = [b for b in self._targets(layer, box_ids) if b.id != source.id]
        if not targets:
            raise ApiError("CONFLICT", "这一层除了来源盒子没有别的盒子", {"layer": layer})
        timeout = self.cfg.request_timeout_s
        src = self._client(source)
        settings: dict[str, Any] = {}
        try:
            if "blow" in wanted:
                settings["blow"] = dict(src.get_json("/params", timeout=timeout)["blow"])
            if "camera" in wanted:
                cams = src.get_json("/cameras", timeout=timeout)
                doc = src.get_json(f"/cameras/{cams[0]['id']}/params", timeout=timeout)
                settings["camera"] = {k: doc[k] for k in CAMERA_COPY_FIELDS} | {
                    k: doc[k] for k in CAMERA_COPY_OPTIONAL if doc.get(k) is not None
                }
        except BoxError as e:
            raise ApiError(
                "DEVICE_OFFLINE" if e.code in ("OFFLINE", "DEVICE_OFFLINE") else "CONFLICT",
                f"读取 {source.id} 号盒子的设置失败：{e.message}",
                {"box_id": source.id, "device": f"box{source.id}"},
            ) from e
        except (KeyError, IndexError, TypeError) as e:
            raise ApiError(
                "INTERNAL", f"{source.id} 号盒子返回的设置不完整: {e}", {"box_id": source.id}
            ) from e

        def fn(client: BoxClient, box: BoxConfig) -> dict[str, Any]:
            warnings: list[str] = []
            if "blow" in settings:
                out = client.put_json("/params/blow", settings["blow"], timeout=timeout) or {}
                warnings += list(out.get("warnings") or [])
            if "camera" in settings:
                cams = client.get_json("/cameras", timeout=timeout)
                out = (
                    client.put_json(
                        f"/cameras/{cams[0]['id']}/params",
                        settings["camera"],
                        timeout=RUN_TIMEOUT_S,
                    )
                    or {}
                )
                warnings += list(out.get("warnings") or [])
            return {"message": "已复制", "warnings": warnings}

        results = self._each(targets, fn)
        ok = sum(1 for r in results if r["ok"])
        log.info("按层复制设置", extra={"source": source.id, "items": wanted, "ok": ok})
        return {
            "source_box": source.id,
            "items": wanted,
            "settings": settings,
            "ok": ok,
            "failed": len(results) - ok,
            "boxes": results,
        }

    # ------------------------------------------------------------------ 按层改参数 / 按层看分数 / 测某个盒子的阀
    def _box_api_error(self, box_id: int, e: BoxError) -> ApiError:
        """盒子返回的错误原样带回界面（范围不对、状态不允许等），连不上 → 503。"""
        if e.code == "OFFLINE":
            return ApiError(
                "DEVICE_OFFLINE",
                f"{box_id} 号盒子：{e.message}",
                {"box_id": box_id, "device": f"box{box_id}"},
            )
        return ApiError(
            e.code,
            f"{box_id} 号盒子：{e.message}",
            {**e.detail, "box_id": box_id},
            status=e.status if e.status and e.status >= 400 else None,
        )

    def layer_params(self, layer: str) -> dict[str, Any]:
        """``GET /fleet/layers/{layer}/params``：这一层的喷阀参数、吹气设置和范围。

        以这一层编号最小的在线盒子为准；``differs`` 列出和它不一样的盒子（正常应该是空的，
        不空说明有盒子被单独改过，在总控上再保存一次就统一了）。
        """
        self._require_master()
        targets = self._targets(layer, None)
        timeout = self.cfg.request_timeout_s

        def fn(client: BoxClient, _box: BoxConfig) -> dict[str, Any]:
            doc = client.get_json("/params", timeout=timeout)
            classes: list[str] | None = None
            try:
                cur = client.get_json("/models/current", timeout=timeout)
                if isinstance(cur, dict):
                    classes = [
                        c["name"] for c in cur.get("classes") or [] if c.get("sample_count", 0) > 0
                    ]
            except BoxError:
                classes = None  # 还没调用方案
            return {"params": doc, "classes": classes}

        results = self._each(targets, fn)
        oks = [r for r in results if r["ok"]]
        if not oks:
            raise ApiError(
                "DEVICE_OFFLINE",
                f"{LAYER_NAMES[layer]}没有在线的盒子",
                {"layer": layer, "device": "boxes"},
            )
        first = oks[0]["params"]
        out: dict[str, Any] = {
            "layer": layer,
            "source_box": oks[0]["id"],
            "classes": oks[0]["classes"],
            "limits": {s: first["limits"][s] for s in LAYER_SECTIONS},
            "differs": {
                s: [r["id"] for r in oks[1:] if r["params"].get(s) != first[s]]
                for s in LAYER_SECTIONS
            },
            "boxes": [{"id": r["id"], "ok": r["ok"], "message": r["message"]} for r in results],
        }
        for s in LAYER_SECTIONS:
            out[s] = first[s]
        return out

    def set_layer_params(self, layer: str, section: str, patch: dict[str, Any]) -> dict[str, Any]:
        """``PUT /fleet/layers/{layer}/params/{section}``：把改动发给这一层的全部盒子。

        各盒子各自校验、各自保存（范围以盒子为准）。一个都没成功 → 把第一个盒子的错误原样返回；
        部分成功 → 200，逐盒子给结果，界面提示哪几个没改上。
        """
        self._require_master()
        if section not in LAYER_SECTIONS:
            raise ApiError("NOT_FOUND", f"按层只能改 {list(LAYER_SECTIONS)}", {"section": section})
        if not isinstance(patch, dict) or not patch:
            raise ApiError("VALIDATION", "请求体必须是非空对象", {"section": section})
        targets = self._targets(layer, None)
        first_error: list[tuple[int, BoxError]] = []

        def fn(client: BoxClient, box: BoxConfig) -> dict[str, Any]:
            try:
                out = client.put_json(f"/params/{section}", patch, timeout=RUN_TIMEOUT_S) or {}
            except BoxError as e:
                if e.code != "OFFLINE":
                    first_error.append((box.id, e))
                raise
            return {
                "applied": out.get("applied"),
                "warnings": list(out.get("warnings") or []),
                "mcu_ack": out.get("mcu_ack"),
            }

        results = self._each(targets, fn)
        oks = [r for r in results if r["ok"]]
        if not oks:
            if first_error:
                box_id, err = min(first_error, key=lambda t: t[0])
                raise self._box_api_error(box_id, err)
            raise ApiError(
                "DEVICE_OFFLINE",
                f"{LAYER_NAMES[layer]}没有在线的盒子",
                {"layer": layer, "device": "boxes"},
            )
        log.info(
            "按层改参数",
            extra={
                "layer": layer,
                "section": section,
                "ok": len(oks),
                "failed": len(results) - len(oks),
            },
        )
        return {
            "layer": layer,
            "section": section,
            "applied": oks[0]["applied"],
            "ok": len(oks),
            "failed": len(results) - len(oks),
            "boxes": results,
        }

    def layer_scores(self, layer: str) -> dict[str, Any]:
        """``GET /fleet/layers/{layer}/scores``：这一层各盒子的分数分布加在一起（docs/03 §4 的 ``hist``）。"""
        self._require_master()
        targets = self._targets(layer, None)
        timeout = self.cfg.request_timeout_s
        results = self._each(
            targets, lambda c, _b: {"scores": c.get_json("/run/scores", timeout=timeout)}
        )
        hist = [0] * 256
        total = blown = 0
        used: list[int] = []
        running = False
        for r in results:
            sc = r.get("scores") if r["ok"] else None
            if not isinstance(sc, dict) or not sc.get("available"):
                continue
            h = sc.get("hist") or []
            for i in range(min(256, len(h))):
                hist[i] += int(h[i] or 0)
            total += int(sc.get("total") or 0)
            blown += int(sc.get("blown") or 0)
            running = running or bool(sc.get("running"))
            used.append(r["id"])
        return {
            "layer": layer,
            "available": bool(used),
            "running": running,
            "total": total,
            "blown": blown,
            "hist": hist,
            "boxes": used,
        }

    def box_valve(self, box_id: int, action: str, body: dict[str, Any] | None) -> Any:
        """``POST /fleet/boxes/{id}/valve/{action}``：替界面去点某个盒子的喷阀检测（single / cycle / stop / reset）。"""
        self._require_master()
        path = VALVE_ACTIONS.get(action)
        if path is None:
            raise ApiError("NOT_FOUND", f"action 只能是 {list(VALVE_ACTIONS)}", {"action": action})
        box = self._configured(box_id)
        try:
            return self._client(box).post_json(path, body or None, timeout=RUN_TIMEOUT_S) or {}
        except BoxError as e:
            raise self._box_api_error(box_id, e) from e

    # ------------------------------------------------------------------ 按层部署
    def _targets(
        self, layer: str | None, box_ids: Sequence[int] | None, *, allow_all: bool = False
    ) -> list[BoxConfig]:
        cfg = self.cfg
        if box_ids:
            return [self._configured(int(i)) for i in dict.fromkeys(box_ids)]
        if allow_all and layer == "all":
            boxes = [b for b in cfg.boxes if b.layer != "none" and b.host]
            if not boxes:
                raise ApiError("CONFLICT", "还没有盒子，请先在盒子管理里设置", {"layer": layer})
            return boxes
        if layer not in ("upper", "lower"):
            raise ApiError("VALIDATION", "要选上层还是下层", {"layer": layer})
        boxes = [b for b in cfg.boxes if b.layer == layer and b.host]
        if not boxes:
            raise ApiError(
                "CONFLICT",
                f"{LAYER_NAMES[layer]}还没有盒子，请先在盒子管理里设置",
                {"layer": layer},
            )
        return boxes

    def deploy(
        self,
        source_box: int,
        model_id: int,
        *,
        layer: str | None = None,
        box_ids: Sequence[int] | None = None,
        target_model_id: int | None = None,
    ) -> dict[str, Any]:
        """``POST /fleet/deploy``：把 ``source_box`` 上的模型 ``model_id`` 部署到一层（或指定的盒子）。

        目标盒子上放到 ``target_model_id``（缺省与来源同编号），那个编号原有的样本保留、训练结果被换掉。
        同一时间只允许一个这样的任务。返回 ``{"job_id", "targets"}``。
        """
        self._require_master()
        source = self._configured(source_box)
        targets = self._targets(layer, box_ids)
        slot = int(target_model_id) if target_model_id is not None else int(model_id)
        if slot < 1 or model_id < 1:
            raise ApiError("VALIDATION", "模型编号必须 ≥ 1", {"model_id": model_id})
        state = {
            "source_box": source.id,
            "model_id": int(model_id),
            "target_model_id": slot,
            "layer": layer if not box_ids else None,
            "started_at": _now_iso(),
            "finished_at": None,
            "boxes": {
                b.id: {
                    "id": b.id,
                    "stage": "waiting",
                    "ok": None,
                    "message": "等待",
                    "warnings": [],
                }
                for b in targets
            },
        }
        job = self.ctx.jobs.submit(
            JobType.fleet_deploy,
            self._deploy_task(source, int(model_id), slot, targets, state),
            model_id=int(model_id),
            meta={
                "source_box": source.id,
                "target_model_id": slot,
                "layer": state["layer"],
                "targets": [b.id for b in targets],
            },
        )
        state["job_id"] = job.job_id
        with self._lock:
            self._deploy_state = state
        return {"job_id": job.job_id, "targets": [b.id for b in targets]}

    def deploy_progress(self) -> dict[str, Any] | None:
        """``GET /fleet/deploy``：最近一次按层部署的逐盒子进度（没做过 → null）。"""
        self._require_master()
        with self._lock:
            st = self._deploy_state
            if st is None:
                return None
            return {**st, "boxes": [dict(v) for _, v in sorted(st["boxes"].items())]}

    def _set_box(self, state: dict[str, Any], box_id: int, **patch: Any) -> None:
        with self._lock:
            state["boxes"][box_id].update(patch)

    def _deploy_task(
        self,
        source: BoxConfig,
        model_id: int,
        slot: int,
        targets: list[BoxConfig],
        state: dict[str, Any],
    ) -> Callable[[JobHandle], dict[str, Any]]:
        cfg = self.cfg

        def fetch(handle: JobHandle) -> Path | None:
            """需要传包的话，先从来源盒子把模型包取到总控本地。"""
            if all(b.id == source.id and slot == model_id for b in targets):
                return None
            out_dir = ensure_dir(self.ctx.data_dir / FLEET_EXPORT_DIR)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = out_dir / f"fleet-box{source.id}-model{model_id}-{stamp}.zip"
            handle.set_progress(0.02, f"从 {source.id} 号盒子取模型")
            try:
                # 先探一下在不在线：连不上的盒子几秒内就报，不用等满传输超时
                self._client(source).get_json("/health", timeout=cfg.request_timeout_s)
                self._client(source).download(
                    f"/models/{model_id}/export", path, timeout=cfg.transfer_timeout_s
                )
                bundle.read_manifest(path)
            except BoxError as e:
                path.unlink(missing_ok=True)
                hint = "（该盒子程序太旧，请先升级）" if e.status in (404, 405) else ""
                raise ApiError(
                    "DEVICE_OFFLINE" if e.code == "OFFLINE" else "CONFLICT",
                    f"从 {source.id} 号盒子取模型失败：{e.message}{hint}",
                    {"box_id": source.id},
                ) from e
            except Exception:
                path.unlink(missing_ok=True)
                raise
            self.ctx.runtime._prune_dir(
                out_dir, FLEET_BUNDLES_KEPT, protect=path.name, pattern="fleet-*.zip"
            )
            return path

        def one(handle: JobHandle, box: BoxConfig, path: Path | None) -> None:
            client = self._client(box)
            try:
                client.get_json("/health", timeout=cfg.request_timeout_s)
                if box.id == source.id and slot == model_id:
                    self._set_box(state, box.id, stage="deploying", message="部署中")
                    job_id = client.post_json(
                        f"/models/{model_id}/deploy", timeout=cfg.request_timeout_s
                    )["job_id"]
                    warnings: list[str] = []
                else:
                    assert path is not None
                    self._set_box(state, box.id, stage="sending", message="传模型")
                    out = client.upload(
                        f"/models/{slot}/import",
                        path,
                        timeout=cfg.transfer_timeout_s,
                        params={"overwrite": True, "deploy": True, "box": source.id},
                    )
                    job_id = out["deploy_job_id"]
                    warnings = list(out.get("warnings") or [])
                self._set_box(state, box.id, stage="deploying", message="部署中", warnings=warnings)
                deadline = self._clock() + cfg.deploy_timeout_s
                while True:
                    handle.check_cancel()
                    job = client.get_json(f"/jobs/{job_id}", timeout=cfg.request_timeout_s)
                    status = job.get("status")
                    if status == "succeeded":
                        result = job.get("result") or {}
                        self._set_box(
                            state,
                            box.id,
                            stage="done",
                            ok=True,
                            message="已部署",
                            backend=result.get("backend"),
                            warnings=warnings + list(result.get("warnings") or []),
                        )
                        return
                    if status in ("failed", "cancelled"):
                        raise BoxError("CONFLICT", job.get("message") or f"部署{status}")
                    if self._clock() >= deadline:
                        raise BoxError("TIMEOUT", "等部署完成超时")
                    self._sleep(JOB_POLL_S)
            except BoxError as e:
                hint = "（该盒子程序太旧，请先升级）" if e.status in (404, 405) else ""
                self._set_box(state, box.id, stage="failed", ok=False, message=e.message + hint)
                log.warning("盒子部署失败", extra={"box": box.id, "err": e.message})
            except (KeyError, TypeError, ValueError) as e:
                self._set_box(state, box.id, stage="failed", ok=False, message=f"盒子返回异常: {e}")

        def fn(handle: JobHandle) -> dict[str, Any]:
            done = 0
            done_lock = threading.Lock()
            try:
                path = fetch(handle)
                handle.check_cancel()
                handle.set_progress(0.1, f"0/{len(targets)}")

                def run(box: BoxConfig) -> None:
                    nonlocal done
                    try:
                        one(handle, box, path)
                    finally:
                        with done_lock:
                            done += 1
                            n = done
                        handle.set_progress(0.1 + 0.9 * n / len(targets), f"{n}/{len(targets)}")

                self._map(run, targets)
            finally:
                with self._lock:
                    state["finished_at"] = _now_iso()
                    for b in state["boxes"].values():
                        if b["ok"] is None:
                            b.update(stage="failed", ok=False, message="没有执行（任务中断）")
                    self._status_cache = None
            boxes = [dict(v) for _, v in sorted(state["boxes"].items())]
            ok = sum(1 for b in boxes if b["ok"])
            return {
                "source_box": source.id,
                "model_id": model_id,
                "target_model_id": slot,
                "ok": ok,
                "failed": len(boxes) - ok,
                "boxes": boxes,
            }

        return fn
