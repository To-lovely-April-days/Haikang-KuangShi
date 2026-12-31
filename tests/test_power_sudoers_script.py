"""deploy/power_sudoers.sh：只放开关机和重启两条命令，写错时不留下坏文件。"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("visudo") is None, reason="需要 bash 和 visudo"
)


def run(tmp: Path, user: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(DEPLOY / "power_sudoers.sh"), user],
        env={**os.environ, "ORESORTER_SUDOERS_DIR": str(tmp)},
        capture_output=True,
        text=True,
        timeout=20,
    )


def test_only_poweroff_and_reboot(tmp_path: Path):
    r = run(tmp_path, "nvidia")
    assert r.returncode == 0, r.stderr
    f = tmp_path / "oresorter-power"
    assert f.read_text() == (
        "nvidia ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff, /usr/bin/systemctl reboot\n"
    )
    assert f.stat().st_mode & 0o777 == 0o440


def test_bad_rule_is_not_installed(tmp_path: Path):
    assert run(tmp_path, "a b ( c").returncode != 0
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["setup_box.sh", "install_jetson.sh"])
def test_installers_call_it(name: str):
    assert "deploy/power_sudoers.sh" in (DEPLOY / name).read_text(encoding="utf-8")
