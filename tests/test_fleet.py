"""模型包导出 / 导入（docs/03 §8.1）与总控多盒子管理（docs/03 §14）。

多盒子用"同一进程里的几个应用实例 + 假传输"来测：总控的 HTTP 请求按主机名转给对应盒子的 TestClient，
不占端口、不走网络；连不上的盒子就是名单里有、但没有对应实例的主机名。
"""

from __future__ import annotations

import json
import shutil
import threading
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import pytest
import yaml
from fastapi.testclient import TestClient

from oresorter.api.app import create_app
from oresorter.config import DEFAULT_CLASS_NAMES, ConfigError, ConfigService, FleetConfig
from oresorter.data import bundle
from oresorter.data.samples import StoreError
from oresorter.data.store import ModelStore
from tests.test_service import (  # noqa: F401 —— trained_model_dir 是 fixture
    build_ctx,
    svc_cfg,
    trained_model_dir,
    wait_until,
)


def make_store(root: Path, classes: list[str] | None = None) -> ModelStore:
    store = ModelStore(root / "models", 7, classes or list(DEFAULT_CLASS_NAMES), min_free_mb=0)
    store.ensure_root()
    return store


@pytest.fixture
def src_store(tmp_path: Path, trained_model_dir: Path) -> ModelStore:  # noqa: F811
    store = make_store(tmp_path / "src")
    shutil.copytree(trained_model_dir, store.model_dir(1))
    return store


@pytest.fixture
def bundle_zip(tmp_path: Path, src_store: ModelStore) -> Path:
    path = tmp_path / "out" / "m1.zip"
    bundle.export_bundle(src_store, 1, path, camera={"exposure_us": 30.0, "line_rate_hz": 21500})
    return path


# --------------------------------------------------------------------------------------
# 模型包
# --------------------------------------------------------------------------------------


def test_export_has_results_only(src_store: ModelStore, bundle_zip: Path):
    (src_store.train_dir(1) / "model.plan").write_bytes(b"engine")
    path = bundle_zip.with_name("again.zip")
    manifest = bundle.export_bundle(src_store, 1, path)
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
    # 不带样本、不带 TensorRT 引擎
    assert names == {"manifest.json", "meta.json", "train/best.pt", "train/model.onnx"} | (
        {"train/metrics.json"} & names
    )
    assert manifest["format"] == bundle.BUNDLE_FORMAT and manifest["source"]["model_id"] == 1
    assert manifest["model"]["classes"] == src_store.meta(1).classes
    assert set(manifest["files"]) == names - {"manifest.json"}
    assert not list(path.parent.glob("*.tmp"))


def test_export_untrained_rejected(tmp_path: Path):
    store = make_store(tmp_path)
    store.create(2)
    with pytest.raises(StoreError) as ei:
        bundle.export_bundle(store, 2, tmp_path / "x.zip")
    assert ei.value.code == "CONFLICT"
    assert not (tmp_path / "x.zip").exists()


def test_import_into_empty_slot(tmp_path: Path, src_store: ModelStore, bundle_zip: Path):
    dst = make_store(tmp_path / "dst")
    meta, manifest = bundle.import_bundle(dst, bundle_zip, 3, origin={"box": 5})
    assert dst.trained(3) and dst.has_onnx(3) and not dst.has_engine(3)
    assert meta.id == 3 and meta.classes == src_store.meta(1).classes
    assert meta.origin["box"] == 5 and meta.origin["model_id"] == 1
    assert manifest["camera"]["line_rate_hz"] == 21500
    doc = dst.describe(3)
    assert doc["trained_at"] and doc["origin"]["box"] == 5
    # 本机没有样本，但不该一导入就提示"需要重新训练"
    assert doc["needs_retrain"] is False
    assert all(c["sample_count"] == 0 for c in doc["classes"])
    assert not [p for p in dst.root.iterdir() if p.name.startswith(".")]


def test_import_overwrite_keeps_samples(
    tmp_path: Path, trained_model_dir: Path, bundle_zip: Path  # noqa: F811
):
    dst = make_store(tmp_path / "dst")
    shutil.copytree(trained_model_dir, dst.model_dir(1))  # 目标编号有自己的样本和旧模型
    before = dst.samples(1).counts()
    assert sum(before.values()) > 0
    (dst.train_dir(1) / "model.plan").write_bytes(b"old engine")

    with pytest.raises(StoreError) as ei:
        bundle.import_bundle(dst, bundle_zip, 1)
    assert ei.value.code == "CONFLICT"

    meta, _ = bundle.import_bundle(dst, bundle_zip, 1, overwrite=True)
    assert dst.samples(1).counts() == before
    assert not dst.has_engine(1)  # 旧引擎跟着旧 train/ 一起换掉
    assert meta.sample_counts == before
    assert dst.describe(1)["needs_retrain"] is False


def _rewrite_zip(src: Path, dst: Path, edit) -> None:
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        items = {n: zin.read(n) for n in zin.namelist()}
        edit(items)
        for n, data in items.items():
            zout.writestr(n, data)


def test_import_rejects_bad_bundles(tmp_path: Path, bundle_zip: Path):
    dst = make_store(tmp_path / "dst")

    def expect_rejected(path: Path, word: str) -> None:
        with pytest.raises(StoreError) as ei:
            bundle.import_bundle(dst, path, 2)
        assert ei.value.code == "VALIDATION" and word in ei.value.message
        assert not dst.exists(2) and not dst.model_dir(2).exists()
        assert not [p for p in dst.root.iterdir() if p.name.startswith(".")]

    junk = tmp_path / "junk.zip"
    junk.write_bytes(b"not a zip")
    expect_rejected(junk, "不是有效的模型包")

    bad = tmp_path / "bad.zip"
    _rewrite_zip(
        bundle_zip, bad, lambda it: it.update({"train/best.pt": it["train/best.pt"] + b"x"})
    )
    expect_rejected(bad, "校验不通过")

    _rewrite_zip(bundle_zip, bad, lambda it: it.update({"../evil.sh": b"rm -rf"}))
    expect_rejected(bad, "不认识的文件")

    _rewrite_zip(bundle_zip, bad, lambda it: it.pop("train/best.pt"))
    expect_rejected(bad, "缺少")

    def newer(items: dict[str, bytes]) -> None:
        m = json.loads(items["manifest.json"])
        m["format_version"] = bundle.BUNDLE_VERSION + 1
        items["manifest.json"] = json.dumps(m).encode()

    _rewrite_zip(bundle_zip, bad, newer)
    expect_rejected(bad, "请先升级")


def test_import_rejects_unknown_classes(tmp_path: Path, bundle_zip: Path):
    dst = make_store(tmp_path / "dst", ["X", "Y"])
    with pytest.raises(StoreError) as ei:
        bundle.import_bundle(dst, bundle_zip, 1)
    assert ei.value.code == "VALIDATION" and ei.value.detail["unknown"]
    assert not dst.exists(1)


# --------------------------------------------------------------------------------------
# 接口：导出 / 导入
# --------------------------------------------------------------------------------------


@pytest.fixture
def box(tmp_path: Path, trained_model_dir: Path):  # noqa: F811
    """一个带已训练模型 1 的分选盒子。"""
    ctx = build_ctx(svc_cfg(tmp_path / "box"), trained_model_dir)
    with TestClient(create_app(ctx)) as tc:
        tc.ctx = ctx  # type: ignore[attr-defined]
        yield tc


def wait_job(tc: TestClient, job_id: str) -> dict:
    out: dict = {}

    def done() -> bool:
        out.update(tc.get(f"/api/v1/jobs/{job_id}").json())
        return out["status"] in ("succeeded", "failed", "cancelled")

    wait_until(done, timeout=60.0, step=0.05)
    return out


def test_api_export_import_and_deploy(box: TestClient):
    r = box.get("/api/v1/models/1/export")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    assert "oresorter-model-1-" in r.headers["content-disposition"]
    blob = r.content

    assert box.get("/api/v1/models/2/export").status_code == 404
    assert box.post("/api/v1/models/2/import", content=b"").status_code == 400
    assert box.post("/api/v1/models/2/import", content=b"junk").status_code == 400

    r = box.post("/api/v1/models/2/import?deploy=true&box=4", content=blob)
    assert r.status_code == 200, r.text
    doc = r.json()
    assert doc["model"]["id"] == 2 and doc["model"]["trained_at"]
    assert doc["model"]["origin"]["box"] == 4 and doc["warnings"] == []
    job = wait_job(box, doc["deploy_job_id"])
    assert job["status"] == "succeeded", job
    assert box.get("/api/v1/models/current").json()["id"] == 2

    # 已存在：不带 overwrite → 409；正在用的模型：不带 deploy → 409
    assert box.post("/api/v1/models/2/import", content=blob).status_code == 409
    r = box.post("/api/v1/models/2/import?overwrite=true", content=blob)
    assert r.status_code == 409 and "正在使用" in r.json()["error"]["message"]
    r = box.post("/api/v1/models/2/import?overwrite=true&deploy=true", content=blob)
    assert r.status_code == 200
    assert wait_job(box, r.json()["deploy_job_id"])["status"] == "succeeded"


def test_api_import_warns_on_different_camera(box: TestClient):
    blob = box.get("/api/v1/models/1/export").content
    exposure = box.ctx.cfg.cameras[0].exposure_us  # type: ignore[attr-defined]
    box.ctx.config.update_camera(1, {"exposure_us": exposure * 2})  # type: ignore[attr-defined]
    doc = box.post("/api/v1/models/3/import", content=blob).json()
    assert any("曝光" in w for w in doc["warnings"]) and doc["deploy_job_id"] is None


# --------------------------------------------------------------------------------------
# 总控
# --------------------------------------------------------------------------------------


def test_fleet_config_rules(tmp_path: Path):
    f = FleetConfig(boxes=[{"id": 2, "host": " 192.168.0.202 "}])
    assert f.box(2).host == "192.168.0.202" and f.box(5).host == "" and f.box(5).layer == "none"
    with pytest.raises(ConfigError):
        f.box(13)
    for bad in (
        [{"id": 1, "host": "http://a"}],
        [{"id": 1, "host": "a"}, {"id": 1, "host": "b"}],
        [{"id": 1, "host": "a"}, {"id": 2, "host": "A"}],
        [{"id": 13, "host": "a"}],
        [{"id": 1, "layer": "middle"}],
    ):
        with pytest.raises(ValueError):
            FleetConfig(boxes=bad)


def test_fleet_boxes_persist_and_role_comes_from_yaml(tmp_path: Path):
    cfg = svc_cfg(tmp_path, **{"fleet.role": "master"})
    data = cfg.model_dump(mode="json")
    yml = tmp_path / "master.yaml"
    yml.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    svc = ConfigService.from_yaml(yml)
    svc.update_box(3, {"host": "10.0.0.3", "layer": "lower"})
    with pytest.raises(ConfigError):
        svc.update_box(4, {"host": "10.0.0.3"})  # 同一个地址填了两次
    with pytest.raises(ConfigError):
        svc.update_box(3, {"id": 9})

    again = ConfigService.from_yaml(yml)
    assert (
        again.config.fleet.box(3).layer == "lower" and again.config.fleet.box(3).host == "10.0.0.3"
    )

    # yaml 改回分选盒子：角色以 yaml 为准，名单还在但不起作用
    data["fleet"]["role"] = "sorter"
    yml.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    assert ConfigService.from_yaml(yml).config.fleet.role == "sorter"


def test_fleet_endpoints_need_master(box: TestClient):
    doc = box.get("/api/v1/fleet").json()
    assert doc["role"] == "sorter" and doc["boxes"] == []
    assert box.get("/api/v1/fleet/status").status_code == 409
    assert box.put("/api/v1/fleet/boxes/1", json={"host": "a"}).status_code == 409
    r = box.post("/api/v1/fleet/deploy", json={"source_box": 1, "model_id": 1, "layer": "upper"})
    assert r.status_code == 409


class Fleet:
    """一台总控 + 若干分选盒子（同进程），总控的请求按主机名转给对应的 TestClient。"""

    def __init__(self) -> None:
        self.boxes: dict[str, TestClient] = {}
        self.locks: dict[str, threading.Lock] = {}
        self.master: TestClient | None = None

    def transport(
        self, method, url, *, timeout, body=None, body_file=None, dest=None, headers=None
    ):
        u = urlparse(url)
        tc = self.boxes.get(u.hostname or "")
        if tc is None:
            raise OSError("no route to host")
        path = u.path + (f"?{u.query}" if u.query else "")
        content = body_file.read_bytes() if body_file is not None else body
        with self.locks[u.hostname]:
            r = tc.request(method, path, content=content, headers=headers)
        if dest is not None and r.status_code < 300:
            dest.write_bytes(r.content)
            return r.status_code, b""
        return r.status_code, r.content


@pytest.fixture
def fleet(tmp_path: Path, trained_model_dir: Path):  # noqa: F811
    """总控 + box1（有已训练的模型 1）+ box2（空）；名单里另有连不上的 box9。"""
    f = Fleet()
    stack = []
    try:
        for name, trained in (("box1", trained_model_dir), ("box2", None)):
            ctx = build_ctx(svc_cfg(tmp_path / name), trained)
            tc = TestClient(create_app(ctx))
            tc.__enter__()
            stack.append(tc)
            tc.ctx = ctx  # type: ignore[attr-defined]
            f.boxes[name] = tc
            f.locks[name] = threading.Lock()
        mctx = build_ctx(svc_cfg(tmp_path / "master", **{"fleet.role": "master"}))
        mctx.fleet.transport = f.transport
        mctx.fleet._sleep = lambda s: threading.Event().wait(0.02)
        f.master = TestClient(create_app(mctx))
        f.master.__enter__()
        # 这里只测"管理盒子"的接口：把整机流程的线程停掉，免得它定时查盒子状态和测试同时访问盒子
        mctx.machine.stop()
        stack.append(f.master)
        f.master.ctx = mctx  # type: ignore[attr-defined]
        yield f
    finally:
        for tc in reversed(stack):
            tc.__exit__(None, None, None)


def test_fleet_roster_and_status(fleet: Fleet):
    m = fleet.master
    # 总控的根路径直接进界面（分选盒子的根路径是相机检测页）
    r = m.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/hmi/"
    assert fleet.boxes["box1"].get("/", follow_redirects=False).status_code == 200
    doc = m.get("/api/v1/fleet").json()
    assert doc["role"] == "master" and len(doc["boxes"]) == 12
    b3 = doc["boxes"][2]
    assert (b3["id"], b3["front_camera"], b3["back_camera"]) == (3, 5, 6)
    assert b3["back_camera_enabled"] is False and b3["host"] == "" and b3["url"] is None

    r = m.put("/api/v1/fleet/boxes/1", json={"host": "box1", "layer": "upper"})
    assert r.status_code == 200 and r.json()["url"] == "http://box1:8000/hmi/"
    assert (
        m.put("/api/v1/fleet/boxes/2", json={"host": "box2", "layer": "upper"}).status_code == 200
    )
    assert (
        m.put("/api/v1/fleet/boxes/9", json={"host": "box9", "layer": "lower"}).status_code == 200
    )
    assert m.put("/api/v1/fleet/boxes/3", json={"host": "box1"}).status_code == 400
    assert m.put("/api/v1/fleet/boxes/13", json={"host": "x"}).status_code == 404
    assert m.put("/api/v1/fleet/boxes/3", json={"layer": "top"}).status_code == 400

    st = {s["id"]: s for s in m.get("/api/v1/fleet/status?force=true").json()}
    assert len(st) == 12
    assert st[1]["online"] and st[1]["run_state"] == "stopped" and st[1]["model"] is None
    assert st[2]["online"] and st[2]["version"]
    assert st[9]["configured"] and not st[9]["online"] and "连不上" in st[9]["error"]
    assert not st[4]["configured"] and not st[4]["online"] and st[4]["error"] is None

    models = m.get("/api/v1/fleet/boxes/1/models").json()
    assert [x["id"] for x in models] == [1] and models[0]["trained_at"]
    assert m.get("/api/v1/fleet/boxes/2/models").json() == []
    assert m.get("/api/v1/fleet/boxes/9/models").status_code == 503
    assert m.get("/api/v1/fleet/boxes/4/models").status_code == 409


def test_fleet_deploy_to_layer(fleet: Fleet):
    m = fleet.master
    assert m.get("/api/v1/fleet/deploy").json() is None
    for i, host, layer in ((1, "box1", "upper"), (2, "box2", "upper"), (9, "box9", "upper")):
        m.put(f"/api/v1/fleet/boxes/{i}", json={"host": host, "layer": layer})
    body = {"source_box": 1, "model_id": 1, "layer": "lower"}
    assert m.post("/api/v1/fleet/deploy", json=body).status_code == 409  # 下层没有盒子
    assert m.post("/api/v1/fleet/deploy", json={**body, "layer": None}).status_code == 400
    assert m.post("/api/v1/fleet/deploy", json={**body, "source_box": 4}).status_code == 409

    r = m.post("/api/v1/fleet/deploy", json={**body, "layer": "upper"})
    assert r.status_code == 200, r.text
    assert r.json()["targets"] == [1, 2, 9]
    job = wait_job(m, r.json()["job_id"])
    assert job["status"] == "succeeded" and job["type"] == "fleet_deploy", job
    res = {b["id"]: b for b in job["result"]["boxes"]}
    assert (job["result"]["ok"], job["result"]["failed"]) == (2, 1)
    assert res[1]["ok"] and res[2]["ok"] and res[1]["backend"]
    assert res[9]["ok"] is False and "连不上" in res[9]["message"]

    # 来源盒子直接部署自己的模型；另一台是导入来的，记着来源
    b1, b2 = fleet.boxes["box1"], fleet.boxes["box2"]
    assert b1.get("/api/v1/models/current").json()["origin"] is None
    cur = b2.get("/api/v1/models/current").json()
    assert cur["id"] == 1 and cur["origin"]["box"] == 1 and cur["needs_retrain"] is False

    prog = m.get("/api/v1/fleet/deploy").json()
    assert prog["finished_at"] and [b["stage"] for b in prog["boxes"]] == ["done", "done", "failed"]
    st = {s["id"]: s for s in m.get("/api/v1/fleet/status").json()}
    assert st[2]["model"]["id"] == 1 and st[2]["model"]["origin"]["box"] == 1
    assert len(list((m.ctx.data_dir / "exports").glob("fleet-*.zip"))) == 1  # type: ignore[attr-defined]


def test_fleet_deploy_to_other_slot_and_source_offline(fleet: Fleet):
    m = fleet.master
    m.put("/api/v1/fleet/boxes/1", json={"host": "box1", "layer": "upper"})
    m.put("/api/v1/fleet/boxes/2", json={"host": "box2", "layer": "lower"})
    m.put("/api/v1/fleet/boxes/9", json={"host": "box9"})

    # 指定盒子 + 换编号：来源盒子自己也走导入（放到 5 号）
    r = m.post(
        "/api/v1/fleet/deploy",
        json={"source_box": 1, "model_id": 1, "box_ids": [1, 2], "target_model_id": 5},
    )
    job = wait_job(m, r.json()["job_id"])
    assert job["result"]["ok"] == 2, job
    for tc in fleet.boxes.values():
        assert tc.get("/api/v1/models/current").json()["id"] == 5

    # 来源盒子上没有这个模型 / 来源连不上 → 整个任务失败，目标不动
    r = m.post("/api/v1/fleet/deploy", json={"source_box": 2, "model_id": 3, "box_ids": [1]})
    job = wait_job(m, r.json()["job_id"])
    assert job["status"] == "failed" and "取模型失败" in job["message"]
    r = m.post("/api/v1/fleet/deploy", json={"source_box": 9, "model_id": 1, "box_ids": [1]})
    job = wait_job(m, r.json()["job_id"])
    assert job["status"] == "failed" and "连不上" in job["message"]
    prog = m.get("/api/v1/fleet/deploy").json()
    assert prog["boxes"][0]["ok"] is False
    assert fleet.boxes["box1"].get("/api/v1/models/current").json()["id"] == 5


# --------------------------------------------------------------------------------------
# 真实传输（urllib）：对着本机临时起的 HTTP 服务走一遍下载 / 上传 / 报错 / 连不上
# --------------------------------------------------------------------------------------


def test_urllib_transport_roundtrip(tmp_path: Path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from oresorter.config import BoxConfig
    from oresorter.runtime.fleet import BoxClient, BoxError

    seen: dict[str, object] = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # 安静
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/v1/blob":
                self._send(200, b"z" * 300_000, "application/zip")
            elif self.path == "/api/v1/state":
                self._send(200, b'{"run_state": "stopped"}')
            else:
                self._send(
                    409, json.dumps({"error": {"code": "CONFLICT", "message": "不行"}}).encode()
                )

        def do_POST(self):
            n = int(self.headers["Content-Length"])
            seen["path"], seen["body"] = self.path, self.rfile.read(n)
            seen["ctype"] = self.headers["Content-Type"]
            self._send(200, b'{"deploy_job_id": "j-1"}')

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = BoxClient(BoxConfig(id=1, host="127.0.0.1", port=srv.server_address[1]))
        assert client.get_json("/state", timeout=5)["run_state"] == "stopped"
        dest = tmp_path / "blob.zip"
        client.download("/blob", dest, timeout=5)
        assert dest.stat().st_size == 300_000
        out = client.upload(
            "/models/2/import", dest, timeout=5, params={"overwrite": True, "box": 3, "x": None}
        )
        assert out == {"deploy_job_id": "j-1"}
        assert seen["path"] == "/api/v1/models/2/import?overwrite=true&box=3"
        assert seen["body"] == b"z" * 300_000 and seen["ctype"] == "application/zip"
        with pytest.raises(BoxError) as ei:
            client.get_json("/nope", timeout=5)
        assert ei.value.code == "CONFLICT" and ei.value.message == "不行" and ei.value.status == 409
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)
    with pytest.raises(BoxError) as ei:
        client.get_json("/state", timeout=2)  # 服务已关
    assert ei.value.code == "OFFLINE"


# --------------------------------------------------------------------------------------
# 一键启停 / 计数汇总 / 按层复制设置
# --------------------------------------------------------------------------------------


def _roster(fleet: Fleet) -> TestClient:
    m = fleet.master
    for i, host, layer in ((1, "box1", "upper"), (2, "box2", "upper"), (9, "box9", "lower")):
        assert (
            m.put(f"/api/v1/fleet/boxes/{i}", json={"host": host, "layer": layer}).status_code
            == 200
        )
    return m


def test_fleet_run_all_boxes(fleet: Fleet):
    m = _roster(fleet)
    assert m.post("/api/v1/fleet/run", json={"action": "go", "layer": "all"}).status_code == 400
    assert m.post("/api/v1/fleet/run", json={"action": "stop"}).status_code == 400

    # 都还没调用方案：各盒子自己拒绝，原因原样带回来；连不上的也各算各的
    r = m.post("/api/v1/fleet/run", json={"action": "start", "layer": "all"})
    assert r.status_code == 200, r.text
    doc = r.json()
    res = {b["id"]: b for b in doc["boxes"]}
    assert (doc["ok"], doc["failed"]) == (0, 3) and sorted(res) == [1, 2, 9]
    assert "NO_MODEL_DEPLOYED" in res[1]["reasons"] and "连不上" in res[9]["message"]

    # box1 部署后：上层一起运行 → box1 跑起来，box2 仍被拒
    b1 = fleet.boxes["box1"]
    assert (
        wait_job(b1, b1.post("/api/v1/models/1/deploy").json()["job_id"])["status"] == "succeeded"
    )
    doc = m.post("/api/v1/fleet/run", json={"action": "start", "layer": "upper"}).json()
    res = {b["id"]: b for b in doc["boxes"]}
    assert res[1]["ok"] and res[1]["run_state"] == "running" and not res[2]["ok"]
    st = {s["id"]: s for s in m.get("/api/v1/fleet/status").json()}  # 启停后缓存已作废
    assert st[1]["run_state"] == "running" and set(st[1]["stats"]) == {
        "particles_per_min",
        "blown_per_min",
        "particles_total",
        "blown_total",
    }
    assert st[9]["stats"] is None

    doc = m.post("/api/v1/fleet/run", json={"action": "stop", "box_ids": [1]}).json()
    assert doc["ok"] == 1 and doc["boxes"][0]["run_state"] == "stopped"
    assert b1.get("/api/v1/state").json()["run_state"] == "stopped"


def test_fleet_copy_settings(fleet: Fleet):
    m = _roster(fleet)
    b1, b2 = fleet.boxes["box1"], fleet.boxes["box2"]
    assert (
        b1.put("/api/v1/params/blow", json={"classes": ["A"], "min_confidence": 99}).status_code
        == 200
    )
    cam = b1.get("/api/v1/cameras/1/params").json()
    r = b1.put("/api/v1/cameras/1/params", json={"exposure_us": cam["exposure_us"] + 7})
    assert r.status_code == 200, r.text
    want_exp = b1.get("/api/v1/cameras/1/params").json()["exposure_us"]
    px_before = b2.get("/api/v1/cameras/1/params").json()["start_px"]

    body = {"source_box": 1, "items": ["blow", "camera"], "layer": "upper"}
    assert m.post("/api/v1/fleet/copy", json={**body, "items": []}).status_code == 400
    assert m.post("/api/v1/fleet/copy", json={**body, "items": ["valve"]}).status_code == 400
    assert m.post("/api/v1/fleet/copy", json={**body, "source_box": 9}).status_code == 503
    assert (
        m.post("/api/v1/fleet/copy", json={**body, "box_ids": [1]}).status_code == 409
    )  # 只有来源自己

    r = m.post("/api/v1/fleet/copy", json=body)
    assert r.status_code == 200, r.text
    doc = r.json()
    assert (doc["ok"], doc["failed"]) == (1, 0) and [b["id"] for b in doc["boxes"]] == [2]
    assert doc["settings"]["blow"]["classes"] == ["A"]
    assert set(doc["settings"]["camera"]) == {
        "exposure_us",
        "line_rate_hz",
        "preamp_gain",
    }  # 不含白平衡
    blow = b2.get("/api/v1/params").json()["blow"]
    assert blow["classes"] == ["A"] and blow["min_confidence"] == 99
    cam2 = b2.get("/api/v1/cameras/1/params").json()
    assert cam2["exposure_us"] == want_exp and cam2["start_px"] == px_before  # 喷阀标定不动

    # 只复制吹气设置到另一层；那层的盒子连不上 → 逐盒子报失败
    doc = m.post(
        "/api/v1/fleet/copy", json={"source_box": 1, "items": ["blow"], "layer": "lower"}
    ).json()
    assert (doc["ok"], doc["failed"]) == (0, 1) and "连不上" in doc["boxes"][0]["message"]
