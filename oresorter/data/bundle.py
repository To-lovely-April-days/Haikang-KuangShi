"""模型包：把一个训练好的模型打成一个 zip，拿到另一台算力盒导入（docs/03 §8.1）。

包里只有"训练的结果"，不带样本图片，也不带 TensorRT 引擎（``model.plan`` 绑定设备，必须在目标盒子上
重新生成，部署时自动做）::

    manifest.json        包格式、来源、模型概要、导出时的相机参数、每个文件的大小与 SHA-256
    meta.json            源模型的 meta.json 原文
    train/best.pt        PyTorch 权重（必有）
    train/model.onnx     ONNX（有则带；没有时目标盒子只能用 PyTorch 推理）
    train/metrics.json   训练指标（有则带）

导入规则（:func:`import_bundle`）：

- 只认上面这几个固定文件名，zip 里多出来的任何成员（含带目录穿越的名字）一律拒绝；逐个文件边解压边算
  SHA-256，与 manifest 不符 → ``VALIDATION``，目标目录保持原样；
- 包里的类别必须都在本机类别配置里，否则拒绝（部署后吹哪一类对不上）；
- 目标编号没有模型 → 整目录原子换入；目标编号已有模型（``overwrite=True``）→ **保留它的样本**，只换
  ``train/`` 与 ``meta.json``（先换 ``train/`` 再写 meta；权重自带类别与输入尺寸，meta 只是说明）；
- 导入后 ``meta.origin`` 记录来源，``sample_fingerprints`` 取本机当时的样本指纹，因此不会一导入就被标成
  "需要重新训练"。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from oresorter import __version__
from oresorter.data.samples import StoreError, model_fingerprints
from oresorter.data.store import BEST_PT, META_NAME, ONNX_NAME, TRAIN_DIR, ModelMeta, ModelStore
from oresorter.fsutil import atomic_replace_dir, ensure_dir, read_json
from oresorter.log import get_logger

__all__ = [
    "BUNDLE_FORMAT",
    "BUNDLE_VERSION",
    "MANIFEST_NAME",
    "export_bundle",
    "import_bundle",
    "read_manifest",
]

log = get_logger(__name__)

BUNDLE_FORMAT = "oresorter-model"
BUNDLE_VERSION = 1
MANIFEST_NAME = "manifest.json"
METRICS_NAME = "metrics.json"

#: 包内允许出现的文件（zip 成员名 → 是否必须有）。
BUNDLE_FILES: dict[str, bool] = {
    META_NAME: True,
    f"{TRAIN_DIR}/{BEST_PT}": True,
    f"{TRAIN_DIR}/{ONNX_NAME}": False,
    f"{TRAIN_DIR}/{METRICS_NAME}": False,
}
MAX_MEMBER_BYTES = 1024 * 1024 * 1024
"""单个文件解压后的上限（1 GB）：防止伪造的 zip 把盘写满。"""
MAX_MANIFEST_BYTES = 1024 * 1024
_CHUNK = 1024 * 1024


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _bad(message: str, **detail: Any) -> StoreError:
    return StoreError("VALIDATION", message, detail)


# --------------------------------------------------------------------------------------
# 导出
# --------------------------------------------------------------------------------------


def export_bundle(
    store: ModelStore,
    model_id: int,
    out_path: str | Path,
    *,
    camera: dict[str, Any] | None = None,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """把模型 ``model_id`` 打包写到 ``out_path``（先写临时文件再原子改名），返回 manifest。

    Args:
        camera: 导出时本机相机的成像参数（曝光、行频、白平衡系数），导入方用来提示"两台成像不一致"。
        source: 附加的来源信息（合并进 ``manifest.source``）。

    Raises:
        StoreError: NOT_FOUND（模型不存在）、CONFLICT（未训练）、INTERNAL（写文件失败）。
    """
    meta = store.meta(model_id)
    if not store.trained(model_id):
        raise StoreError("CONFLICT", f"模型 {model_id} 未训练，没有可导出的结果", {"id": model_id})
    model_dir = store.model_dir(model_id)
    out = Path(out_path)
    ensure_dir(out.parent)
    members: list[tuple[str, Path]] = []
    for name, required in BUNDLE_FILES.items():
        p = model_dir / name
        if p.is_file():
            members.append((name, p))
        elif required:
            raise StoreError("CONFLICT", f"模型 {model_id} 缺少 {name}", {"id": model_id})
    manifest: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "format_version": BUNDLE_VERSION,
        "exported_at": _now_iso(),
        "app_version": __version__,
        "source": {
            "host": socket.gethostname(),
            "model_id": model_id,
            "name": meta.name,
            **(source or {}),
        },
        "model": {
            "name": meta.name,
            "description": meta.description,
            "trained_at": meta.trained_at,
            "algo": meta.algo,
            "image_size": meta.image_size,
            "proc_scale": meta.proc_scale,
            "classes": list(meta.classes),
            "metrics_summary": meta.metrics_summary,
        },
        "camera": camera,
        "files": {
            name: {"size": p.stat().st_size, "sha256": _sha256_file(p)} for name, p in members
        },
    }
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        # 权重几乎压不动，用 STORED：在算力盒上打包快得多
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            zf.writestr(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=2))
            for name, p in members:
                zf.write(p, name)
        os.replace(tmp, out)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise StoreError("INTERNAL", f"写模型包失败: {e}", {"id": model_id}) from e
    log.info("导出模型包", extra={"id": model_id, "path": str(out), "bytes": out.stat().st_size})
    return manifest


# --------------------------------------------------------------------------------------
# 导入
# --------------------------------------------------------------------------------------


def _open_zip(path: str | Path) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(path, "r")
    except (zipfile.BadZipFile, OSError) as e:
        raise _bad(f"不是有效的模型包: {e}") from e


def _load_manifest(zf: zipfile.ZipFile) -> dict[str, Any]:
    try:
        info = zf.getinfo(MANIFEST_NAME)
    except KeyError as e:
        raise _bad("不是模型包：缺少 manifest.json") from e
    if info.file_size > MAX_MANIFEST_BYTES:
        raise _bad("manifest.json 过大")
    try:
        doc = json.loads(zf.read(MANIFEST_NAME).decode("utf-8"))
    except (ValueError, zipfile.BadZipFile) as e:
        raise _bad(f"manifest.json 损坏: {e}") from e
    if not isinstance(doc, dict) or doc.get("format") != BUNDLE_FORMAT:
        raise _bad("不是模型包：manifest.format 不对")
    version = doc.get("format_version")
    if not isinstance(version, int) or version < 1 or version > BUNDLE_VERSION:
        raise _bad(
            f"模型包版本 {version!r} 本机不认识（本机支持到 {BUNDLE_VERSION}），请先升级本机程序",
            format_version=version,
        )
    if not isinstance(doc.get("files"), dict) or not isinstance(doc.get("model"), dict):
        raise _bad("manifest.json 缺少 files / model")
    return doc


def read_manifest(path: str | Path) -> dict[str, Any]:
    """只读出并校验 manifest（不解压其它文件）。不是合法模型包 → ``StoreError(VALIDATION)``。"""
    with _open_zip(path) as zf:
        return _load_manifest(zf)


def _extract_checked(zf: zipfile.ZipFile, manifest: dict[str, Any], dest: Path) -> None:
    """把包内文件解压到 ``dest``（固定文件名），边写边校验大小与 SHA-256。"""
    names = {i.filename for i in zf.infolist() if not i.is_dir()}
    extra = sorted(names - set(BUNDLE_FILES) - {MANIFEST_NAME})
    if extra:
        raise _bad(f"模型包里有不认识的文件: {extra[:5]}", unknown=extra[:20])
    for name, required in BUNDLE_FILES.items():
        if name not in names:
            if required:
                raise _bad(f"模型包缺少 {name}", missing=name)
            continue
        want = manifest["files"].get(name)
        if not isinstance(want, dict) or not isinstance(want.get("sha256"), str):
            raise _bad(f"manifest 里没有 {name} 的校验值", file=name)
        info = zf.getinfo(name)
        if info.file_size > MAX_MEMBER_BYTES:
            raise _bad(f"{name} 过大（{info.file_size} 字节）", file=name)
        target = dest / name
        ensure_dir(target.parent)
        h = hashlib.sha256()
        written = 0
        try:
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                while True:
                    chunk = src.read(_CHUNK)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > MAX_MEMBER_BYTES:
                        raise _bad(f"{name} 过大", file=name)
                    h.update(chunk)
                    dst.write(chunk)
                dst.flush()
                os.fsync(dst.fileno())
        except (zipfile.BadZipFile, EOFError) as e:
            raise _bad(f"{name} 损坏: {e}", file=name) from e
        if h.hexdigest() != want["sha256"]:
            raise _bad(f"{name} 校验不通过，模型包在传输中损坏", file=name)


def import_bundle(
    store: ModelStore,
    path: str | Path,
    target_id: int,
    *,
    overwrite: bool = False,
    origin: dict[str, Any] | None = None,
) -> tuple[ModelMeta, dict[str, Any]]:
    """把模型包导入为模型 ``target_id``，返回 ``(新的 meta, manifest)``。

    Raises:
        StoreError: VALIDATION（不是模型包 / 校验不过 / 类别本机没有 / 编号越界）、
            CONFLICT（目标已存在且 ``overwrite=False``）、INTERNAL（文件系统错误）。
    """
    dst_dir = store.model_dir(target_id)  # 顺带做编号范围校验
    store.ensure_root()
    tmp = Path(tempfile.mkdtemp(prefix=f".{target_id}.import.", dir=str(store.root)))
    try:
        with _open_zip(path) as zf:
            manifest = _load_manifest(zf)
            classes = manifest["model"].get("classes")
            if not isinstance(classes, list) or not classes:
                raise _bad("模型包里没有类别信息")
            unknown = [c for c in classes if c not in store.class_names]
            if unknown:
                raise _bad(
                    f"模型包里的类别 {unknown} 本机没有，请先在本机添加同名类别",
                    unknown=unknown,
                    local=list(store.class_names),
                )
            try:
                _extract_checked(zf, manifest, tmp)
            except OSError as e:
                raise StoreError("INTERNAL", f"解压模型包失败: {e}", {"id": target_id}) from e
        try:
            src_meta = read_json(tmp / META_NAME, default=None)
        except ValueError as e:
            raise _bad("模型包里的 meta.json 损坏") from e
        if not isinstance(src_meta, dict):
            raise _bad("模型包里的 meta.json 损坏")
        try:
            meta = ModelMeta.model_validate(src_meta)
        except ValueError as e:
            raise _bad(f"模型包里的 meta.json 字段非法: {e}") from e
        if not meta.trained_at:
            meta.trained_at = manifest["model"].get("trained_at") or manifest.get("exported_at")
        meta.id = target_id
        meta.name = (meta.name or "").strip() or f"模型{target_id}"
        meta.origin = {
            "imported_at": _now_iso(),
            "exported_at": manifest.get("exported_at"),
            **{k: v for k, v in (manifest.get("source") or {}).items() if k != "name"},
            **(origin or {}),
        }
        with store._lock:
            existed = store.exists(target_id)
            if existed and not overwrite:
                raise StoreError(
                    "CONFLICT", f"目标模型 {target_id} 已存在，需确认覆盖", {"id": target_id}
                )
            try:
                if existed:
                    _swap_train_dir(store, dst_dir, tmp, meta, target_id)
                else:
                    # 残留的半成品目录（有目录无 meta.json）视为未创建，直接整目录换掉
                    meta.created_at = _now_iso()
                    meta.sample_counts = dict.fromkeys(store.class_names, 0)
                    meta.sample_fingerprints = dict.fromkeys(store.class_names, "")
                    meta.save(tmp / META_NAME)
                    store._scaffold(tmp)
                    atomic_replace_dir(tmp, dst_dir)
            except OSError as e:
                raise StoreError("INTERNAL", f"写入模型目录失败: {e}", {"id": target_id}) from e
            repo = store._repos.get(target_id)
            if repo is not None:
                repo.refresh_seq()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log.info(
        "导入模型包",
        extra={"id": target_id, "overwrite": overwrite, "source": manifest.get("source")},
    )
    return meta, manifest


def _swap_train_dir(
    store: ModelStore, dst_dir: Path, tmp: Path, meta: ModelMeta, target_id: int
) -> None:
    """目标模型已存在：保留样本，只把 ``train/`` 换成包里的，再写 meta。调用方持有 ``store._lock``。"""
    old = ModelMeta.load_lenient(dst_dir / META_NAME, target_id, store.class_names)
    meta.created_at = old.created_at or _now_iso()
    store._scaffold(dst_dir)
    meta.sample_counts = store.samples(target_id).counts()
    meta.sample_fingerprints = model_fingerprints(dst_dir, store.class_names)
    atomic_replace_dir(tmp / TRAIN_DIR, dst_dir / TRAIN_DIR)
    meta.save(dst_dir / META_NAME)
