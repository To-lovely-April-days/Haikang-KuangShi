"""样本详细检查（oresorter.ml.check）：K 折判每一张样本、判错的排好编号、结果与进度文件。"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest

from oresorter.ml import check
from oresorter.ml.train import TrainError
from tests.test_train import make_model_dir, make_rgba, small_cfg, write_png_rgba


def plant_wrong(mdir: Path, cls: str, looks_like: str, stem: str) -> None:
    """往 ``cls`` 类里放一张长得像 ``looks_like`` 类的样本（标错了类别的石头）。"""
    rng = np.random.default_rng(99)
    write_png_rgba(mdir / "samples" / cls / f"{stem}.png", make_rgba(rng, looks_like))


@pytest.fixture(scope="module")
def checked(tmp_path_factory):
    mdir = make_model_dir(tmp_path_factory.mktemp("check"), {"A": 12, "B": 12})
    plant_wrong(mdir, "A", "B", "zz_wrong_a")
    plant_wrong(mdir, "B", "A", "zz_wrong_b")
    events: list[dict] = []
    doc = check.run(mdir, None, small_cfg(max_epochs=4), k=3, progress_cb=events.append)
    return mdir, doc, events


def test_every_sample_is_judged_exactly_once(checked):
    _mdir, doc, _ = checked
    assert doc["total"] == 26
    assert doc["sample_counts"] == {"A": 13, "B": 13}
    assert doc["folds"] == 3 and doc["epochs"] == 4
    assert sum(sum(row) for row in doc["matrix"]) == 26
    assert doc["labels"] == doc["classes"] == ["A", "B"]


def test_planted_mislabelled_samples_are_listed_and_numbered(checked):
    _mdir, doc, _ = checked
    wrong = doc["misjudged"]
    by_stem = {m["stem"]: m for m in wrong}
    assert by_stem["zz_wrong_a"]["cls"] == "A" and by_stem["zz_wrong_a"]["pred"] == "B"
    assert by_stem["zz_wrong_b"]["cls"] == "B" and by_stem["zz_wrong_b"]["pred"] == "A"
    assert [m["n"] for m in wrong] == list(range(1, len(wrong) + 1))
    # 判错的张数与混淆矩阵的非对角元素一致
    off_diag = sum(v for i, row in enumerate(doc["matrix"]) for j, v in enumerate(row) if i != j)
    assert len(wrong) == off_diag
    assert all(0.5 <= m["conf"] <= 1.0 for m in wrong)


def test_result_and_progress_files(checked):
    mdir, doc, events = checked
    out = check.check_dir(mdir)
    assert json.loads((out / check.RESULT_FILE).read_text(encoding="utf-8")) == doc
    prog = json.loads((out / check.PROGRESS_FILE).read_text(encoding="utf-8"))
    assert prog["status"] == "done" and prog["progress"] == 1.0
    assert not (out / check.ERROR_FILE).exists()
    assert (out / check.LOG_FILE).stat().st_size > 0
    values = [e["progress"] for e in events]
    assert values == sorted(values) and values[-1] == 1.0
    assert any(e["stage"].startswith("fold 2/3") for e in events)
    # 不碰训练产物
    assert not (mdir / "train").exists()
    assert set(doc["fingerprints"]) == {"A", "B"}


def test_misjudged_order_is_by_label_then_prediction_then_confidence():
    rows = [
        (Path("b1.png"), 1, 0, 0.6),
        (Path("a2.png"), 0, 1, 0.7),
        (Path("ok.png"), 0, 0, 0.9),
        (Path("a1.png"), 0, 1, 0.9),
        (Path("a0.png"), 0, 1, 0.7),
    ]
    out = check.misjudged_list(rows, ["A", "B"])
    assert [(m["n"], m["stem"]) for m in out] == [(1, "a1"), (2, "a0"), (3, "a2"), (4, "b1")]
    assert out[0] == {"n": 1, "cls": "A", "stem": "a1", "pred": "B", "conf": 0.9}


def test_epochs_are_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "CHECK_MAX_EPOCHS", 2)
    mdir = make_model_dir(tmp_path, {"A": 6, "B": 6})
    doc = check.run(mdir, None, small_cfg(max_epochs=5), k=2)
    assert doc["epochs"] == 2 and doc["folds"] == 2


def test_folds_shrink_to_smallest_class(tmp_path):
    mdir = make_model_dir(tmp_path, {"A": 3, "B": 8})
    doc = check.run(mdir, None, small_cfg(max_epochs=1, min_samples_per_class=2), k=5)
    assert doc["folds"] == 3 and doc["total"] == 11


def test_insufficient_samples_and_too_few_classes(tmp_path):
    mdir = make_model_dir(tmp_path / "a", {"A": 6, "B": 2})
    with pytest.raises(TrainError) as ei:
        check.run(mdir, None, small_cfg(min_samples_per_class=4))
    assert ei.value.code == "VALIDATION" and ei.value.detail["insufficient"] == {"B": 2}
    prog = json.loads((check.check_dir(mdir) / check.PROGRESS_FILE).read_text(encoding="utf-8"))
    assert prog["status"] == "failed"
    one = make_model_dir(tmp_path / "b", {"A": 6})
    with pytest.raises(TrainError) as ei:
        check.run(one, None, small_cfg())
    assert ei.value.code == "VALIDATION"
    with pytest.raises(TrainError) as ei:
        check.run(tmp_path / "missing", None, small_cfg())
    assert ei.value.code == "NOT_FOUND"


def test_cancel_keeps_previous_result(tmp_path):
    mdir = make_model_dir(tmp_path, {"A": 6, "B": 6})
    first = check.run(mdir, None, small_cfg(max_epochs=1), k=2)
    stop = threading.Event()
    stop.set()
    with pytest.raises(TrainError) as ei:
        check.run(mdir, None, small_cfg(max_epochs=1), k=2, stop_event=stop)
    assert ei.value.code == "CANCELLED"
    out = check.check_dir(mdir)
    assert json.loads((out / check.RESULT_FILE).read_text(encoding="utf-8")) == first
    assert (
        json.loads((out / check.PROGRESS_FILE).read_text(encoding="utf-8"))["status"] == "cancelled"
    )


def test_cli_writes_result_and_error_file(tmp_path, capsys):
    mdir = make_model_dir(tmp_path, {"A": 6, "B": 6})
    common = ["--no-pretrained", "--allow-any-image-size", "--image-size", "32", "--device", "cpu"]
    common += ["--min-samples", "4", "--batch-size", "8"]
    rc = check.main(["--model-dir", str(mdir), "--folds", "2", "--epochs", "1", *common])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["total"] == 12 and summary["folds"] == 2
    assert (check.check_dir(mdir) / check.RESULT_FILE).is_file()
    rc = check.main(["--model-dir", str(mdir), "--classes", "A", *common])
    assert rc == 1
    err = json.loads((check.check_dir(mdir) / check.ERROR_FILE).read_text(encoding="utf-8"))
    assert err["code"] == "VALIDATION"
    missing = tmp_path / "nope"
    assert check.main(["--model-dir", str(missing), *common]) == 1
    assert not missing.exists()
