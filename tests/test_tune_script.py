"""deploy/tune_jetson.sh 的功率档逻辑：按名字找最高档、先切档后锁频。

用假的 nvpmodel / jetson_clocks / ip 顶替真命令，只核对脚本调了什么、按什么顺序调。
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "tune_jetson.sh"

CONF_SUPER = """\
# Orin Nano Super（JetPack 6.2）
< POWER_MODEL ID=0 NAME=15W >
CPU_ONLINE CORE_0 1
< POWER_MODEL ID=1 NAME=25W >
< POWER_MODEL ID=2 NAME=MAXN_SUPER >
< PM_CONFIG DEFAULT=2 >
"""

CONF_OLD = """\
< POWER_MODEL ID=0 NAME=MAXN >
< POWER_MODEL ID=1 NAME=10W >
< PM_CONFIG DEFAULT=0 >
"""

CONF_NO_MAX = """\
< POWER_MODEL ID=0 NAME=15W >
< POWER_MODEL ID=1 NAME=7W >
"""

FAKE_NVPMODEL = """\
#!/usr/bin/env bash
state="$FAKE_DIR/mode"
case "$1" in
  -q)
    id=$(cat "$state")
    name=$(sed -n "s/^< *POWER_MODEL *ID=$id *NAME=\\([A-Za-z0-9_]*\\) *>.*/\\1/p" "$ORESORTER_NVPMODEL_CONF")
    echo "NV Power Mode: $name"
    echo "$id"
    ;;
  -m)
    echo "nvpmodel -m $2" >> "$FAKE_DIR/calls"
    [ -e "$FAKE_DIR/refuse" ] || echo "$2" > "$state"
    ;;
esac
"""

FAKE_CLOCKS = '#!/usr/bin/env bash\necho "jetson_clocks" >> "$FAKE_DIR/calls"\n'
FAKE_IP = "#!/usr/bin/env bash\nexit 0\n"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="需要 bash")


def _run(
    tmp_path: Path, conf: str, mode: int, *, refuse: bool = False, env: dict[str, str] | None = None
) -> tuple[list[str], str]:
    """在假环境里跑一遍脚本，返回（依次调用的命令，脚本输出）。"""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (
        ("nvpmodel", FAKE_NVPMODEL),
        ("jetson_clocks", FAKE_CLOCKS),
        ("ip", FAKE_IP),
    ):
        f = bin_dir / name
        f.write_text(body)
        f.chmod(f.stat().st_mode | stat.S_IXUSR)
    conf_file = tmp_path / "nvpmodel.conf"
    conf_file.write_text(conf)
    (tmp_path / "mode").write_text(f"{mode}\n")
    if refuse:
        (tmp_path / "refuse").touch()
    run_env = {
        "PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "FAKE_DIR": str(tmp_path),
        "ORESORTER_NVPMODEL_CONF": str(conf_file),
        "ORESORTER_CAM_IF": "",
    }
    run_env.update(env or {})
    r = subprocess.run(
        ["bash", str(SCRIPT)], env=run_env, capture_output=True, text=True, timeout=30, check=False
    )
    assert r.returncode == 0, r.stderr
    calls_file = tmp_path / "calls"
    calls = calls_file.read_text().splitlines() if calls_file.exists() else []
    return calls, r.stdout


def test_switches_to_maxn_super_then_locks(tmp_path: Path) -> None:
    calls, out = _run(tmp_path, CONF_SUPER, mode=0)
    # 顺序不能反：切档会把锁频冲掉
    assert calls == ["nvpmodel -m 2", "jetson_clocks"]
    assert "15W → MAXN_SUPER" in out


def test_already_max_only_locks(tmp_path: Path) -> None:
    calls, out = _run(tmp_path, CONF_SUPER, mode=2)
    assert calls == ["jetson_clocks"]
    assert "已是 MAXN_SUPER" in out


def test_older_board_uses_maxn(tmp_path: Path) -> None:
    calls, _ = _run(tmp_path, CONF_OLD, mode=1)
    assert calls == ["nvpmodel -m 0", "jetson_clocks"]


def test_no_max_mode_leaves_power_mode_alone(tmp_path: Path) -> None:
    calls, out = _run(tmp_path, CONF_NO_MAX, mode=0)
    assert calls == ["jetson_clocks"]
    assert "功率档不动" in out


def test_env_override_picks_mode(tmp_path: Path) -> None:
    calls, _ = _run(tmp_path, CONF_SUPER, mode=2, env={"ORESORTER_POWER_MODE": "0"})
    assert calls == ["nvpmodel -m 0", "jetson_clocks"]


def test_switch_refused_still_locks_and_says_so(tmp_path: Path) -> None:
    calls, out = _run(tmp_path, CONF_SUPER, mode=0, refuse=True)
    assert calls == ["nvpmodel -m 2", "jetson_clocks"]
    assert "没有切过去" in out
