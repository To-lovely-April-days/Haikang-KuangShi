"""快照/预览图清理：算力盒时钟回到 1970 年时，刚写入的那张不能被当成最旧的删掉。"""

from __future__ import annotations

from pathlib import Path

from oresorter.runtime.service import RuntimeService


def _touch(d: Path, *names: str) -> None:
    for n in names:
        (d / n).write_bytes(b"x")


def _names(d: Path) -> list[str]:
    return sorted(p.name for p in d.glob("*.jpg"))


def test_new_file_with_old_clock_name_survives(tmp_path):
    old = [f"cam1_20261205_10000{i}_000000.jpg" for i in range(3)]
    new = "cam1_19700101_000412_000000.jpg"  # 时钟回到 1970：名字排在最前
    _touch(tmp_path, *old, new)
    RuntimeService._prune_dir(tmp_path, 3, protect=new)
    left = _names(tmp_path)
    assert new in left and len(left) == 3
    assert old[0] not in left  # 让位的是其余文件里最旧的


def test_keep_one_leaves_only_the_new_file(tmp_path):
    _touch(tmp_path, "cam1_20261205_100000_000000.jpg", "cam1_19700101_000001_000000.jpg")
    RuntimeService._prune_dir(tmp_path, 1, protect="cam1_19700101_000001_000000.jpg")
    assert _names(tmp_path) == ["cam1_19700101_000001_000000.jpg"]


def test_prune_without_protect_keeps_newest_names(tmp_path):
    names = [f"cam1_20261205_10000{i}_000000.jpg" for i in range(5)]
    _touch(tmp_path, *names)
    (tmp_path / "note.txt").write_text("不动")
    RuntimeService._prune_dir(tmp_path, 2)
    assert _names(tmp_path) == names[-2:]
    assert (tmp_path / "note.txt").exists()
