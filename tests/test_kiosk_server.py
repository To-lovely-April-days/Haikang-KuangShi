"""显示盒子的"后端地址设置"本地服务（deploy/hmi_kiosk/kiosk_server.py，纯标准库）。"""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "deploy" / "hmi_kiosk" / "kiosk_server.py"
PAGE = ROOT / "deploy" / "hmi_kiosk" / "connect.html"

spec = importlib.util.spec_from_file_location("kiosk_server", SRC)
assert spec and spec.loader
ks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ks)


# ---------------------------------------------------------------------------- 地址校验


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://192.168.1.10:8000", "http://192.168.1.10:8000"),
        ("192.168.0.200:8000", "http://192.168.0.200:8000"),
        ("  http://10.0.0.5:9000/  ", "http://10.0.0.5:9000"),
        ("192.168.1.10", "http://192.168.1.10:8000"),  # 不写端口默认 8000
    ],
)
def test_normalize_url_ok(raw, expected):
    assert ks.normalize_url(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        None,
        123,
        "https://192.168.1.10:8000",
        "http://192.168.1.10:8000/hmi/",
        "http://192.168.1.10:8000?x=1",
        "http://example.com:8000",  # 只接受 IP
        "http://192.168.1:8000",
        "http://192.168.1.256:8000",
        "http://192.168.1.10:0",
        "http://192.168.1.10:70000",
        "http://192.168.1.10:abc",
        "http://user@192.168.1.10:8000",
    ],
)
def test_normalize_url_rejects(raw):
    with pytest.raises(ValueError):
        ks.normalize_url(raw)


# ---------------------------------------------------------------------------- 配置读写


def test_load_config_defaults_when_missing_or_corrupt(tmp_path: Path):
    path = tmp_path / "sub" / "backend.json"
    assert ks.load_config(path) == {"url": ks.DEFAULT_URL}
    path.parent.mkdir()
    path.write_text("{not json", encoding="utf-8")
    assert ks.load_config(path) == {"url": ks.DEFAULT_URL}
    path.write_text(json.dumps({"url": "http://nope"}), encoding="utf-8")
    assert ks.load_config(path) == {"url": ks.DEFAULT_URL}


def test_save_config_roundtrip_and_validation(tmp_path: Path):
    path = tmp_path / "cfg" / "backend.json"
    assert ks.save_config(path, "192.168.0.200:8000") == {"url": "http://192.168.0.200:8000"}
    assert ks.load_config(path) == {"url": "http://192.168.0.200:8000"}
    assert not list(path.parent.glob("*.tmp"))
    with pytest.raises(ValueError):
        ks.save_config(path, "http://bad host")
    assert ks.load_config(path) == {"url": "http://192.168.0.200:8000"}  # 失败不破坏原配置


def test_set_url_cli(tmp_path: Path, capsys):
    path = tmp_path / "backend.json"
    assert ks.main(["--config", str(path), "--set-url", "192.168.1.10:8000"]) == 0
    assert capsys.readouterr().out.strip() == "http://192.168.1.10:8000"
    assert ks.main(["--config", str(path), "--set-url", "garbage"]) == 2
    assert ks.load_config(path) == {"url": "http://192.168.1.10:8000"}


# ---------------------------------------------------------------------------- HTTP 接口与探测


@pytest.fixture
def kiosk(tmp_path: Path):
    """起本地设置服务，返回 (基地址, 配置文件路径)。"""
    cfg = tmp_path / "backend.json"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ks.make_handler(cfg, PAGE))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}", cfg
    finally:
        httpd.shutdown()
        httpd.server_close()


def _get(url: str):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.headers, r.read()


def _post(url: str, data: dict):
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_page_and_config_endpoints(kiosk):
    base, cfg = kiosk
    status, headers, body = _get(base + "/")
    assert status == 200 and "text/html" in headers["Content-Type"]
    assert headers["Cache-Control"] == "no-store"
    assert "后端地址设置".encode() in body

    assert json.loads(_get(base + "/config")[2]) == {"url": ks.DEFAULT_URL}
    assert _post(base + "/config", {"url": "192.168.0.200:8000"}) == (
        200,
        {"url": "http://192.168.0.200:8000"},
    )
    assert json.loads(cfg.read_text(encoding="utf-8")) == {"url": "http://192.168.0.200:8000"}

    status, body = _post(base + "/config", {"url": "http://example.com:8000"})
    assert status == 400 and "IP" in body["error"]
    assert json.loads(_get(base + "/config")[2]) == {"url": "http://192.168.0.200:8000"}

    with pytest.raises(urllib.error.HTTPError) as ei:
        _get(base + "/etc/passwd")
    assert ei.value.code == 404


def test_probe_real_backend(kiosk, client):
    """对着真的后端应用探测：把 TestClient 背后的 app 用 uvicorn 起在本机端口上。"""
    import socket
    import time

    import uvicorn

    base, _ = kiosk
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(
        uvicorn.Config(client.app, host="127.0.0.1", port=port, log_level="error")
    )
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started
        r = json.loads(_get(f"{base}/probe?url=http://127.0.0.1:{port}")[2])
        assert r["ok"] is True and r["url"] == f"http://127.0.0.1:{port}" and r["version"]
    finally:
        server.should_exit = True
        t.join(timeout=10)


def test_probe_unreachable_wrong_service_and_bad_url(kiosk):
    base, _ = kiosk
    # 没有服务监听的端口
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    free = sock.getsockname()[1]
    sock.close()
    r = json.loads(_get(f"{base}/probe?url=http://127.0.0.1:{free}")[2])
    assert r["ok"] is False and "连不上" in r["error"]
    assert "Errno" not in r["error"] and "端口" in r["error"]  # 给操作员看的原因，不是系统报错原文

    # 有服务应答但不是我们的后端（拿设置服务自己当目标：/api/v1/health → 404）
    r = json.loads(_get(f"{base}/probe?url={base}")[2])
    assert r["ok"] is False and "不是分选机后端" in r["error"]

    r = json.loads(_get(f"{base}/probe?url=garbage")[2])
    assert r["ok"] is False and "IP" in r["error"]
