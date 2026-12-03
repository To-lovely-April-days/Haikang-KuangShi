#!/usr/bin/env python3
"""显示盒子上的本地小服务：提供"后端地址设置页"，并把地址保存在本机。

只用标准库（显示盒子上不装任何依赖），只监听 127.0.0.1。由 ``deploy/setup_hmi_kiosk.sh`` 安装，
开机后由全屏启动脚本拉起，浏览器先打开这里：

- 后端连得上 → 设置页自动跳到 ``http://<后端>/hmi/?kiosk=<本服务端口>``；
- 连不上 → 停在设置页，操作员在触摸屏上改 IP / 端口。

接口：
- ``GET /``            设置页（connect.html）
- ``GET /config``      ``{"url": "http://192.168.1.10:8000"}``
- ``POST /config``     体 ``{"url": "..."}``，校验后原子保存
- ``GET /probe?url=``  由本服务去访问后端的 ``/api/v1/health``（浏览器直接跨域访问会被拦），
                       返回 ``{"ok": true, "version": "..."}`` 或 ``{"ok": false, "error": "..."}``
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

DEFAULT_URL = "http://192.168.1.10:8000"
DEFAULT_PORT = 8099
PROBE_TIMEOUT_S = 2.5
HERE = Path(__file__).resolve().parent


def normalize_url(value: object) -> str:
    """校验并规范化后端地址，返回 ``http://<IPv4>:<端口>``；不合法抛 ``ValueError``（中文原因）。

    只接受 IPv4 地址（现场都是固定 IP，不依赖域名解析）和 1~65535 的端口。
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError("地址不能为空")
    text = value.strip()
    if "://" not in text:
        text = "http://" + text
    parts = urlsplit(text)
    if parts.scheme != "http":
        raise ValueError("地址必须以 http:// 开头")
    if parts.path not in ("", "/") or parts.query or parts.fragment or parts.username:
        raise ValueError("只填 IP 和端口，后面不要带别的内容")
    host = parts.hostname or ""
    try:
        ip = ipaddress.IPv4Address(host)
    except ValueError:
        raise ValueError(
            f"IP 地址不对：{host or '（空）'}，应为 4 段数字，如 192.168.1.10"
        ) from None
    try:
        port = parts.port if parts.port is not None else 8000
    except ValueError:
        raise ValueError("端口应为 1~65535 的数字") from None
    if not (1 <= port <= 65535):
        raise ValueError("端口应为 1~65535 的数字")
    return f"http://{ip}:{port}"


def load_config(path: Path) -> dict[str, str]:
    """读配置；文件不存在或损坏时返回默认地址（不抛异常，设置页总能打开）。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {"url": normalize_url(data.get("url"))}
    except (OSError, ValueError, AttributeError):
        return {"url": DEFAULT_URL}


def save_config(path: Path, url: str) -> dict[str, str]:
    """校验后原子写入（临时文件 + ``os.replace``），返回保存后的配置。"""
    cfg = {"url": normalize_url(url)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return cfg


def _friendly(exc: BaseException) -> str:
    """把网络错误换成操作员能看懂的原因。"""
    reason = getattr(exc, "reason", exc)
    text = str(reason)
    if isinstance(reason, TimeoutError) or "timed out" in text:
        return "没有回应（IP 不对、算力盒没开机，或网线没接好）"
    if isinstance(reason, ConnectionRefusedError):
        return "那个地址有设备，但端口上没有后端在运行（端口不对，或后端程序没启动）"
    if "unreachable" in text.lower() or "no route" in text.lower():
        return "网络不通（这台屏幕和那个地址不在同一个网段，或网线没接好）"
    return text


def probe(url: str, timeout: float = PROBE_TIMEOUT_S) -> dict[str, object]:
    """访问后端的健康检查接口，判断这个地址上是不是我们的后端。"""
    try:
        base = normalize_url(url)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    try:
        with urllib.request.urlopen(base + "/api/v1/health", timeout=timeout) as resp:
            body = json.loads(resp.read(4096).decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {
            "ok": False,
            "url": base,
            "error": f"这个地址有设备应答，但不是分选机后端（HTTP {exc.code}）",
        }
    except (OSError, ValueError) as exc:
        return {"ok": False, "url": base, "error": "连不上：" + _friendly(exc)}
    if not isinstance(body, dict) or body.get("ok") is not True:
        return {"ok": False, "url": base, "error": "这个地址有设备应答，但不是分选机后端"}
    return {"ok": True, "url": base, "version": str(body.get("version", ""))}


def make_handler(config_path: Path, page_path: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "oresorter-kiosk"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: object) -> None:
            self._send(
                status,
                json.dumps(data, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def do_GET(self) -> None:
            parts = urlsplit(self.path)
            if parts.path in ("/", "/index.html", "/connect.html"):
                try:
                    self._send(200, page_path.read_bytes(), "text/html; charset=utf-8")
                except OSError:
                    self._send(
                        500,
                        "设置页文件丢失，请重新运行 setup_hmi_kiosk.sh".encode(),
                        "text/plain; charset=utf-8",
                    )
            elif parts.path == "/config":
                self._json(200, load_config(config_path))
            elif parts.path == "/probe":
                url = (parse_qs(parts.query).get("url") or [load_config(config_path)["url"]])[0]
                self._json(200, probe(url))
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if urlsplit(self.path).path != "/config":
                self._json(404, {"error": "not found"})
                return
            try:
                length = min(int(self.headers.get("Content-Length") or 0), 4096)
                data = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                cfg = save_config(config_path, data.get("url") if isinstance(data, dict) else None)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            except OSError as exc:
                self._json(500, {"error": f"保存失败：{exc}"})
                return
            self._json(200, cfg)

    return Handler


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="HMI 显示盒子的后端地址设置服务")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument(
        "--config", type=Path, default=Path.home() / ".config" / "oresorter-hmi" / "backend.json"
    )
    p.add_argument("--page", type=Path, default=HERE / "connect.html")
    p.add_argument("--set-url", default=None, help="只写入后端地址然后退出（安装脚本用）")
    args = p.parse_args(argv)
    if args.set_url is not None:
        try:
            print(save_config(args.config, args.set_url)["url"])
        except ValueError as exc:
            print(f"地址不对：{exc}", file=sys.stderr)
            return 2
        return 0
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.config, args.page))
    except OSError as exc:
        print(f"端口 {args.port} 打不开：{exc}", file=sys.stderr)
        return 1
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
