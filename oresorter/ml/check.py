"""样本详细检查：把样本分成 K 份轮流训练，让每张样本都由一个"没见过它"的模型判一次，列出判错的。

普通训练只留两成样本做验证，看得到"实际 A 认成 B 几张"，看不到是哪几张、其余八成也没被考过。
这里按训练的同一配方做分层 K 折（默认 5 折）：每折用其余折训练、只判本折，汇总后得到每一张样本的
判断，判错的按"标注 → 识别结果"分组、组内按把握从高到低排好并编号，供操作员对着图找原因
（标错了类别、反光、阴影、分界本身模糊……）。

- 只读样本，不动 ``train/`` 下的任何产物，已部署的模型不受影响；
- 结果写 ``{model_dir}/check/check.json``，进度 ``progress.json``、失败 ``error.json``、日志 ``check.log``；
- 每折跑满 ``min(max_epochs, CHECK_MAX_EPOCHS)`` 轮（不按验证折挑最好的一轮，以免泄漏），每折的
  时长上限与一次普通训练相同（``max_train_minutes``）。

子进程入口：``python -m oresorter.ml.check --model-dir D --config runtime_config.yaml [--classes A,B]``。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from oresorter.config import MlConfig
from oresorter.data.samples import model_fingerprints
from oresorter.fsutil import atomic_write_json, ensure_dir
from oresorter.log import get_logger
from oresorter.ml import metrics, models
from oresorter.ml import train as tr
from oresorter.ml.dataset import Item, SampleDataset, kfold_split, list_model_samples
from oresorter.ml.train import TrainConfig, TrainError

log = get_logger(f"{tr._ML_LOGGER_NAME}.check")

CHECK_DIR = "check"
RESULT_FILE = "check.json"
PROGRESS_FILE = "progress.json"
ERROR_FILE = "error.json"
LOG_FILE = "check.log"
RESULT_VERSION = 1

CHECK_FOLDS = 5
"""默认折数：每张样本由用其余 4/5 样本训练出的模型来判。"""
CHECK_MAX_EPOCHS = 20
"""每折最多训练多少轮。比普通训练的上限（30）少：这里不选最好的一轮、也不早停，20 轮已经收敛，
再多只是多花时间（盒子上一次检查要训练 5 遍）。"""

ProgressCb = Callable[[dict[str, Any]], None]


def check_dir(model_dir: str | Path) -> Path:
    """``{model_dir}/check``（不检查存在性）。"""
    return Path(model_dir) / CHECK_DIR


def _predict(
    model: torch.nn.Module, items: Sequence[Item], cfg: TrainConfig, device: torch.device
) -> np.ndarray:
    """``items`` 逐张的类别概率 ``(N, C)``，顺序与 ``items`` 一致。"""
    ds = SampleDataset(
        items,
        cfg.image_size,
        train=False,
        seed=cfg.seed,
        bg_color=cfg.bg_color,
        bg_threshold=cfg.bg_threshold,
        proc_scale=cfg.proc_scale,
    )
    loader = DataLoader(ds, batch_size=int(cfg.batch_size), shuffle=False, num_workers=0)
    out: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for xb, _ in loader:
            logits = model(xb.to(device))
            out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 0), np.float32)


def misjudged_list(
    rows: Sequence[tuple[Path, int, int, float]], classes: Sequence[str]
) -> list[dict[str, Any]]:
    """判错的样本，排好并编号。``rows`` 每项 ``(样本路径, 标注类别序号, 识别类别序号, 识别的把握)``。

    顺序：先按标注类别、再按识别成的类别（都按 ``classes`` 的顺序），组内把握高的在前（越有把握地
    判错，越可能是标注本身有问题），把握相同按文件名。编号 ``n`` 从 1 起，一次检查内不变。
    """
    wrong = [r for r in rows if r[1] != r[2]]
    wrong.sort(key=lambda r: (r[1], r[2], -r[3], r[0].stem))
    return [
        {
            "n": i + 1,
            "cls": str(classes[y]),
            "stem": p.stem,
            "pred": str(classes[yp]),
            "conf": round(float(conf), 4),
        }
        for i, (p, y, yp, conf) in enumerate(wrong)
    ]


def run(
    model_dir: str | Path,
    classes: Sequence[str] | None,
    cfg: TrainConfig,
    *,
    class_names: Sequence[str] | None = None,
    k: int = CHECK_FOLDS,
    progress_cb: ProgressCb | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """对一个模型目录的样本做详细检查，结果写 ``check/check.json`` 并返回。

    Args:
        model_dir: ``{data_dir}/models/{id}``。
        classes: 参与检查的类别；省略 = 目录下有样本的类别（规则同 ``train.run``）。
        cfg: 训练配方（``max_epochs`` 会被压到不超过 ``CHECK_MAX_EPOCHS``）。
        class_names: 系统配置的类别全集（决定类别顺序）。
        k: 折数；某类样本比它少时取该类的样本数（至少 2）。
        progress_cb: 进度回调，收到 ``{"progress", "stage", "status", "fold", "folds", ...}``。
        stop_event: 置位后尽快停止并抛 ``TrainError("CANCELLED")``，不写结果（上一次的结果保留）。

    Returns:
        ``check.json`` 的内容：``{"version", "checked_at", "classes", "folds", "epochs", "duration_s",
        "total", "sample_counts", "fingerprints", "labels", "matrix", "accuracy", "macro_f1", "per_class",
        "misjudged": [{"n", "cls", "stem", "pred", "conf"}], "device", "stop_reason"}``。

    Raises:
        TrainError: NOT_FOUND / VALIDATION（样本不足 ``detail.insufficient``、类别数 < 2、参数越界）/
            CANCELLED / INTERNAL。
    """
    cfg.validate()
    if int(k) < 2:
        raise TrainError("VALIDATION", f"折数必须 ≥ 2，得到 {k}", {"k": k})
    mdir = Path(model_dir)
    if not mdir.is_dir():
        raise TrainError("NOT_FOUND", f"模型目录不存在: {mdir}", {"model_dir": str(mdir)})
    out_dir = ensure_dir(check_dir(mdir))
    progress_path = out_dir / PROGRESS_FILE
    (out_dir / ERROR_FILE).unlink(missing_ok=True)
    progress_path.unlink(missing_ok=True)
    t_start = time.monotonic()
    state: dict[str, Any] = {"progress": 0.0}

    def emit(progress: float, stage: str, **extra: Any) -> None:
        payload: dict[str, Any] = {
            "progress": round(float(progress), 4),
            "stage": stage,
            "status": extra.pop("status", "running"),
            "elapsed_s": round(time.monotonic() - t_start, 1),
        }
        payload.update(extra)
        state["progress"] = payload["progress"]
        try:
            atomic_write_json(progress_path, payload)
        except Exception:
            log.exception("写 progress.json 失败")
        if progress_cb is not None:
            try:
                progress_cb(payload)
            except Exception:
                log.exception("progress_cb 异常")

    with tr._file_logging(out_dir / LOG_FILE):
        try:
            return _run(mdir, out_dir, classes, class_names, cfg, int(k), stop_event, emit, t_start)
        except TrainError as exc:
            status = "cancelled" if exc.code == "CANCELLED" else "failed"
            log.warning("检查中止", extra={"code": exc.code, "reason": exc.message})
            emit(state["progress"], exc.code.lower(), status=status, error=exc.to_dict())
            raise
        except Exception as exc:
            log.exception("检查异常")
            err = TrainError(
                "INTERNAL", f"检查异常: {type(exc).__name__}: {exc}", {"type": type(exc).__name__}
            )
            emit(state["progress"], "error", status="failed", error=err.to_dict())
            raise err from exc


def _run(
    mdir: Path,
    out_dir: Path,
    classes: Sequence[str] | None,
    class_names: Sequence[str] | None,
    cfg: TrainConfig,
    k: int,
    stop_event: threading.Event | None,
    emit: Callable[..., None],
    t_start: float,
) -> dict[str, Any]:
    class_list = tr._resolve_classes(mdir, classes, class_names)
    # 指纹在列样本之前取：检查期间样本又有增删时，结果里的指纹对不上，界面会提示"样本有改动"
    fingerprints = model_fingerprints(mdir, list(class_names) if class_names else None)
    samples = list_model_samples(mdir, class_list)
    sample_counts = {c: len(v) for c, v in samples.items()}
    need = int(cfg.min_samples_per_class)
    insufficient = {c: n for c, n in sample_counts.items() if n < need}
    if insufficient:
        raise TrainError(
            "VALIDATION",
            "样本不足: "
            + ", ".join(f"{c} 仅 {n} 张（需 ≥ {need}）" for c, n in insufficient.items()),
            {"insufficient": insufficient, "min_samples_per_class": need},
        )
    if len(class_list) < 2:
        raise TrainError(
            "VALIDATION",
            f"至少需要 2 个有样本的类别，当前 {len(class_list)} 个",
            {"classes": class_list},
        )
    # 每类至少要能分到每一折里一张；样本很少的类别把折数压下来
    k_eff = max(2, min(k, min(sample_counts.values())))
    if min(sample_counts.values()) < 2:
        raise TrainError(
            "VALIDATION", "每个类别至少要有 2 张样本才能检查", {"sample_counts": sample_counts}
        )
    epochs = min(int(cfg.max_epochs), CHECK_MAX_EPOCHS)
    fold_cfg = replace(cfg, max_epochs=epochs, head_epochs=min(int(cfg.head_epochs), epochs))
    tr._seed_everything(fold_cfg.seed)
    device = models.select_device(fold_cfg.device)
    items: list[Item] = [(p, idx) for idx, c in enumerate(class_list) for p in samples[c]]
    folds = kfold_split(items, k_eff, fold_cfg.seed)
    log.info(
        "开始详细检查",
        extra={
            "model_dir": str(mdir),
            "classes": class_list,
            "sample_counts": sample_counts,
            "folds": k_eff,
            "epochs": epochs,
            "device": str(device),
        },
    )
    emit(0.0, "prepare", fold=0, folds=k_eff)

    rows: list[tuple[Path, int, int, float]] = []
    stop_reason = "completed"
    for i, (train_items, val_items) in enumerate(folds):
        tr._check_stop(stop_event)
        torch.manual_seed(fold_cfg.seed + i)

        def on_epoch(epoch: int, _entry: dict[str, Any], _best: bool, i: int = i) -> None:
            emit(
                (i + epoch / epochs) / k_eff,
                f"fold {i + 1}/{k_eff} epoch {epoch}/{epochs}",
                fold=i + 1,
                folds=k_eff,
                epoch=epoch,
            )

        result, model = tr._fit(
            train_items,
            val_items,
            class_list,
            fold_cfg,
            device=device,
            time_budget_s=float(fold_cfg.max_train_minutes) * 60.0,
            stop_event=stop_event,
            select_best=False,
            on_epoch=on_epoch,
        )
        if result.stop_reason == "time limit":
            stop_reason = "time limit"
        probs = _predict(model, val_items, fold_cfg, device)
        del model
        for (path, label), p in zip(val_items, probs, strict=True):
            pred = int(np.argmax(p))
            rows.append((path, int(label), pred, float(p[pred])))
        log.info("折完成", extra={"fold": i + 1, "folds": k_eff, "n_val": len(val_items)})

    rep = metrics.report([r[1] for r in rows], [r[2] for r in rows], class_list)
    doc: dict[str, Any] = dict(rep)
    doc.update(
        {
            "version": RESULT_VERSION,
            "checked_at": tr._now_iso(),
            "classes": class_list,
            "folds": k_eff,
            "epochs": epochs,
            "duration_s": round(time.monotonic() - t_start, 3),
            "total": len(rows),
            "sample_counts": sample_counts,
            "fingerprints": fingerprints,
            "misjudged": misjudged_list(rows, class_list),
            "device": str(device),
            "stop_reason": stop_reason,
        }
    )
    atomic_write_json(out_dir / RESULT_FILE, doc)
    emit(1.0, "done", status="done", fold=k_eff, folds=k_eff)
    log.info(
        "详细检查完成",
        extra={
            "total": len(rows),
            "misjudged": len(doc["misjudged"]),
            "accuracy": round(float(rep["accuracy"]), 4),
            "duration_s": doc["duration_s"],
        },
    )
    return doc


# --------------------------------------------------------------------------------------
# 子进程入口
# --------------------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m oresorter.ml.check", description="样本详细检查（子进程入口）"
    )
    p.add_argument("--model-dir", required=True, help="模型目录 {data_dir}/models/{id}")
    p.add_argument("--classes", default=None, help="参与检查的类别，逗号分隔；省略 = 有样本的类别")
    p.add_argument("--config", default=None, help="yaml 配置（取 ml 分组、class_names、bg_color）")
    p.add_argument("--folds", type=int, default=CHECK_FOLDS)
    p.add_argument("--epochs", type=int, default=None, help="覆盖 max_epochs（仍不超过检查的上限）")
    p.add_argument("--head-epochs", type=int, default=None)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--allow-any-image-size", action="store_true", help="仅测试用")
    p.add_argument("--device", default=None, choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--min-samples", type=int, default=None, help="覆盖 min_samples_per_class")
    p.add_argument("--max-minutes", type=float, default=None, help="覆盖 max_train_minutes（每折）")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-pretrained", action="store_true", help="不加载离线预训练权重（测试用）")
    p.add_argument("--nice", type=int, default=0, help="降低本进程优先级；0 = 不改")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口。退出码 0 成功 / 1 失败；失败时错误 JSON 输出到 stderr 并写 ``check/error.json``。"""
    from oresorter.log import setup_logging

    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    setup_logging(args.log_level)
    tr._apply_nice(int(args.nice))
    model_dir = Path(args.model_dir)
    overrides: dict[str, Any] = {
        "max_epochs": args.epochs,
        "head_epochs": args.head_epochs,
        "image_size": args.image_size,
        "device": args.device,
        "batch_size": args.batch_size,
        "min_samples_per_class": args.min_samples,
        "max_train_minutes": args.max_minutes,
        "seed": args.seed,
    }
    if args.no_pretrained:
        overrides["pretrained"] = False
    strict_size = not args.allow_any_image_size

    stop_event = threading.Event()

    def _on_signal(signum: int, _frame: Any) -> None:
        log.warning("收到信号，准备停止检查", extra={"signal": signum})
        stop_event.set()

    previous: dict[int, Any] = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError):  # 非主线程时不可注册
            previous[sig] = signal.signal(sig, _on_signal)

    class_names: list[str] | None = None
    try:
        if args.config:
            from oresorter.config import load as load_config

            app_cfg = load_config(args.config)
            class_names = list(app_cfg.system.class_names)
            overrides["bg_color"] = tuple(int(c) for c in app_cfg.capture.bg_color)
            overrides["bg_threshold"] = float(app_cfg.capture.bg_threshold)
            overrides["proc_scale"] = 2 if app_cfg.capture.half_res else 1
            cfg = TrainConfig.from_ml_config(app_cfg.ml, strict_image_size=strict_size, **overrides)
        else:
            cfg = TrainConfig.from_ml_config(MlConfig(), strict_image_size=strict_size, **overrides)
        classes = (
            [c.strip() for c in args.classes.split(",") if c.strip()] if args.classes else None
        )
        doc = run(
            model_dir,
            classes,
            cfg,
            class_names=class_names,
            k=int(args.folds),
            stop_event=stop_event,
        )
    except TrainError as exc:
        _write_error(model_dir, exc.to_dict())
        return 1
    except Exception as exc:  # 配置加载等其它错误
        log.exception("检查入口异常")
        _write_error(
            model_dir,
            {"code": "INTERNAL", "message": str(exc), "detail": {"type": type(exc).__name__}},
        )
        return 1
    finally:
        for sig, handler in previous.items():
            with contextlib.suppress(ValueError):
                signal.signal(sig, handler)
    summary = {k: doc[k] for k in ("total", "accuracy", "folds", "epochs", "duration_s")}
    summary["misjudged"] = len(doc["misjudged"])
    sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


def _write_error(model_dir: Path, err: dict[str, Any]) -> None:
    log.error("检查失败", extra={"code": err.get("code"), "reason": err.get("message")})
    if model_dir.is_dir():  # 模型目录本身不存在时不落盘，不凭空创建假模型目录
        try:
            atomic_write_json(
                ensure_dir(check_dir(model_dir)) / ERROR_FILE, {**err, "ts": tr._now_iso()}
            )
        except Exception:
            log.exception("写 error.json 失败")
    sys.stderr.write(json.dumps(err, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sys.exit(main())
