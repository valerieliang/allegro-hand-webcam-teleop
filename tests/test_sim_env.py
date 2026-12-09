from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pybullet")

from simulation.sim_env import AllegroSimEnv  # noqa: E402


def _drive(sim: AllegroSimEnv, command: np.ndarray, control_steps: int) -> np.ndarray:
    history = []
    for _ in range(control_steps):
        sim.set_joint_angles(command)
        for _ in range(4):  # 60 Hz control, 240 Hz physics
            sim.step()
        history.append(sim.get_joint_angles())
    return np.array(history)


def test_joints_track_commands_without_stalling_or_jitter() -> None:
    command = np.zeros(16)
    command[12] = 0.263          # thumb CMC lower limit
    command[1] = 1.0             # index mcp
    command[10] = 1.0            # ring pip
    command[0] = 0.3             # index spread

    with AllegroSimEnv(gui=False) as sim:
        history = _drive(sim, command, control_steps=240)

    final, tail = history[-1], history[-30:]
    # The old kp=10 / kd=5 gains stalled flexion at ~0.65 rad and made joint 0
    # swing by several tenths of a radian every step.
    assert abs(final[1] - 1.0) < 0.02
    assert abs(final[10] - 1.0) < 0.02
    assert abs(final[0] - 0.3) < 0.02
    assert np.max(np.abs(final - command)) < 0.03          # passive joints stay put too
    assert np.max(np.abs(np.diff(tail, axis=0))) < 0.01    # no jitter


def test_timestep_property_matches_constructor() -> None:
    with AllegroSimEnv(gui=False, timestep=1.0 / 120.0) as sim:
        assert sim.timestep == pytest.approx(1.0 / 120.0)
