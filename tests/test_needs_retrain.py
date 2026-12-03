"""模型的 ``needs_retrain`` / 类别的 ``changed``：训练之后样本有没有改动（图像页"需重新训练"提示）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from oresorter.data.samples import class_fingerprint, model_fingerprints
from oresorter.data.store import ModelStore

CLASSES = ["A", "B", "C"]


@pytest.fixture
def store(tmp_path: Path) -> ModelStore:
    s = ModelStore(tmp_path / "data" / "models", max_models=3, class_names=CLASSES)
    s.ensure_root()
    return s


def _crop() -> np.ndarray:
    img = np.zeros((20, 30, 4), np.uint8)
    img[..., :3] = (200, 40, 40)
    img[2:-2, 2:-2, 3] = 255
    return img


def _fill(store: ModelStore, mid: int, counts: dict[str, int]) -> dict[str, list[str]]:
    repo = store.samples(mid)
    return {c: [repo.add(c, _crop()).sample_id for _ in range(n)] for c, n in counts.items()}


def _mark_trained(store: ModelStore, mid: int, *, with_fingerprints: bool = True) -> None:
    """模拟一次训练完成：写入 trained_at、训练时的张数与（可选）指纹。"""
    repo = store.samples(mid)
    patch = {
        "trained_at": "2026-12-04T10:00:00+08:00",
        "classes": [c for c, n in repo.counts().items() if n],
        "sample_counts": repo.counts(),
    }
    if with_fingerprints:
        patch["sample_fingerprints"] = model_fingerprints(store.model_dir(mid), CLASSES)
    store.update_meta(mid, **patch)


def _flags(store: ModelStore, mid: int) -> tuple[bool, dict[str, bool]]:
    d = store.describe(mid)
    return d["needs_retrain"], {c["name"]: c["changed"] for c in d["classes"]}


# ---------------------------------------------------------------------------- 指纹函数


def test_fingerprint_empty_and_missing_dir(tmp_path: Path):
    assert class_fingerprint(tmp_path / "nope") == ""
    (tmp_path / "A").mkdir()
    assert class_fingerprint(tmp_path / "A") == ""


def test_fingerprint_depends_only_on_file_set(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    for name in ("x1.png", "x2.png"):
        (a / name).write_bytes(b"1")
    for name in ("x2.png", "x1.png"):  # 写入顺序、内容都不同
        (b / name).write_bytes(b"22")
    (b / "x1.json").write_text("{}")  # 非 png 不参与
    assert class_fingerprint(a) == class_fingerprint(b) != ""
    (b / "x3.png").write_bytes(b"3")
    assert class_fingerprint(a) != class_fingerprint(b)


def test_model_fingerprints_lists_class_dirs_without_trash(store: ModelStore):
    store.create(1)
    ids = _fill(store, 1, {"A": 2, "B": 1})
    store.samples(1).soft_delete([ids["B"][0]])  # B 进回收站 → 当前为空
    fps = model_fingerprints(store.model_dir(1))
    assert ".trash" not in fps
    assert fps["A"] != "" and fps["B"] == ""
    assert model_fingerprints(store.model_dir(1), CLASSES) == store.samples(1).fingerprints()


# ---------------------------------------------------------------------------- needs_retrain


def test_placeholder_and_untrained_models_never_need_retrain(store: ModelStore):
    assert _flags(store, 2) == (False, dict.fromkeys(CLASSES, False))  # 未创建
    store.create(1)
    _fill(store, 1, {"A": 3, "B": 3})
    assert _flags(store, 1) == (False, dict.fromkeys(CLASSES, False))  # 有样本但没训练过


def test_trained_and_untouched_is_clean(store: ModelStore):
    store.create(1)
    _fill(store, 1, {"A": 3, "B": 3})
    _mark_trained(store, 1)
    assert _flags(store, 1) == (False, dict.fromkeys(CLASSES, False))


def test_adding_samples_marks_only_that_class(store: ModelStore):
    store.create(1)
    _fill(store, 1, {"A": 3, "B": 3})
    _mark_trained(store, 1)
    store.samples(1).add("B", _crop())
    assert _flags(store, 1) == (True, {"A": False, "B": True, "C": False})


def test_new_class_after_training_counts_as_change(store: ModelStore):
    store.create(1)
    _fill(store, 1, {"A": 3, "B": 3})
    _mark_trained(store, 1)
    store.samples(1).add("C", _crop())
    assert _flags(store, 1) == (True, {"A": False, "B": False, "C": True})


def test_delete_then_restore_is_clean_again(store: ModelStore):
    store.create(1)
    ids = _fill(store, 1, {"A": 3, "B": 3})
    _mark_trained(store, 1)
    repo = store.samples(1)
    repo.soft_delete([ids["A"][0]])
    assert _flags(store, 1) == (True, {"A": True, "B": False, "C": False})
    repo.restore(ids["A"][0])
    assert _flags(store, 1) == (False, dict.fromkeys(CLASSES, False))


def test_same_count_but_different_samples_is_detected(store: ModelStore):
    """删 1 张再补 1 张：张数不变，靠指纹发现。"""
    store.create(1)
    ids = _fill(store, 1, {"A": 3, "B": 3})
    _mark_trained(store, 1)
    repo = store.samples(1)
    repo.soft_delete([ids["A"][0]])
    repo.add("A", _crop())
    assert repo.count("A") == 3
    assert _flags(store, 1) == (True, {"A": True, "B": False, "C": False})


def test_clear_class_is_a_change_and_undo_reverts(store: ModelStore):
    store.create(1)
    _fill(store, 1, {"A": 3, "B": 3})
    _mark_trained(store, 1)
    repo = store.samples(1)
    repo.clear("B")
    assert _flags(store, 1)[0] is True
    repo.undo_last("B")
    assert _flags(store, 1)[0] is False


def test_retraining_clears_the_flag(store: ModelStore):
    store.create(1)
    _fill(store, 1, {"A": 3, "B": 3})
    _mark_trained(store, 1)
    store.samples(1).add("A", _crop())
    assert _flags(store, 1)[0] is True
    _mark_trained(store, 1)
    assert _flags(store, 1) == (False, dict.fromkeys(CLASSES, False))


def test_old_models_without_fingerprints_fall_back_to_counts(store: ModelStore):
    """旧版本训练的模型 meta 里没有指纹：比张数。"""
    store.create(1)
    ids = _fill(store, 1, {"A": 3, "B": 3})
    _mark_trained(store, 1, with_fingerprints=False)
    assert store.meta(1).sample_fingerprints is None
    assert _flags(store, 1) == (False, dict.fromkeys(CLASSES, False))
    store.samples(1).soft_delete([ids["B"][0]])
    assert _flags(store, 1) == (True, {"A": False, "B": True, "C": False})


def test_backup_keeps_clean_state(store: ModelStore):
    store.create(1)
    _fill(store, 1, {"A": 3, "B": 3})
    _mark_trained(store, 1)
    store.backup(1, 2)
    assert _flags(store, 2) == (False, dict.fromkeys(CLASSES, False))


def test_rename_class_migrates_fingerprints(store: ModelStore):
    store.create(1)
    _fill(store, 1, {"A": 3, "B": 3})
    _mark_trained(store, 1)
    store.rename_class("B", "铁矿")
    need, changed = _flags(store, 1)
    assert need is False and changed == {"A": False, "铁矿": False, "C": False}
    assert "铁矿" in (store.meta(1).sample_fingerprints or {})
