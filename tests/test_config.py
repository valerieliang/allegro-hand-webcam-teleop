from __future__ import annotations

from pathlib import Path

import pytest

from control.teleop_loop import TeleopLoop
from main import load_config


def test_config_paths_resolve_from_any_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    config = load_config()

    for path in (config.urdf_path, config.limits_path):
        assert Path(path).is_absolute()
        assert Path(path).exists(), path


def test_substeps_follow_real_elapsed_time() -> None:
    class _Sim:
        timestep = 1.0 / 240.0

    loop = TeleopLoop()
    loop._sim = _Sim()

    assert loop._substeps_for(1.0 / 60.0) == 4
    assert loop._substeps_for(1.0 / 25.0) == 10   # slow loop -> more physics per pass
    assert loop._substeps_for(0.0) == 1
    assert loop._substeps_for(30.0) == 24         # stall is capped
