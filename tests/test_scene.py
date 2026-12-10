from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pybullet")

import pybullet as pb

from simulation.grasp import is_grasp
from simulation.objects import FloatingObjects
from simulation.robot_controller import hand_closure
from simulation.sim_env import AllegroSimEnv

_PALM_FORWARD = pb.getQuaternionFromEuler([0.0, 0.0, np.pi / 2])


@pytest.fixture(scope="module")
def sim():
    with AllegroSimEnv(gui=False, scene=True) as env:
        yield env


def _ticks(sim: AllegroSimEnv, n: int) -> None:
    for _ in range(n):
        for _ in range(4):
            sim.step()


def test_scene_starts_with_one_apple_in_front_of_the_palm(sim: AllegroSimEnv) -> None:
    assert [o.name for o in sim.objects.objects] == ["apple"]
    assert sim.objects.objects[0].home[1] > 0.1          # ahead of the hand (+Y)
    np.testing.assert_allclose(sim.palm_position(), [0.0, 0.0, 0.28], atol=1e-3)


def test_wrist_pose_moves_palm_with_speed_cap(sim: AllegroSimEnv) -> None:
    target = np.array([0.1, -0.05, 0.3])
    sim.set_wrist_pose(target, np.array(_PALM_FORWARD))
    sim.step()
    # One 1/240 s step may move at most 3 m/s * dt.
    moved = np.linalg.norm(sim.palm_position() - [0.0, 0.0, 0.28])
    assert moved <= 3.0 / 240.0 + 1e-6
    _ticks(sim, 15)
    np.testing.assert_allclose(sim.palm_position(), target, atol=2e-3)


def test_blend_steps_glide_at_constant_speed(sim: AllegroSimEnv) -> None:
    start = sim.palm_position()
    target = start + np.array([0.0, 0.04, 0.0])
    sim.set_wrist_pose(target, np.array(_PALM_FORWARD), blend_steps=8)
    steps = []
    for _ in range(8):
        sim.step()
        steps.append(np.linalg.norm(sim.palm_position() - start))
    per_step = np.diff([0.0, *steps])
    np.testing.assert_allclose(per_step, 0.005, atol=1e-4)   # no jump-then-wait
    np.testing.assert_allclose(sim.palm_position(), target, atol=1e-4)


def test_grasped_fruit_follows_hand_and_floats_after_release(sim: AllegroSimEnv) -> None:
    apple = sim.objects.objects[0]
    sim.grasp._attach(apple)
    assert sim.held_object_names == ["apple"]

    start = np.asarray(pb.getBasePositionAndOrientation(apple.body_id)[0])
    shift = np.array([-0.08, 0.0, 0.05])
    sim.set_wrist_pose(sim.palm_position() + shift, np.array(_PALM_FORWARD))
    _ticks(sim, 20)
    carried = np.asarray(pb.getBasePositionAndOrientation(apple.body_id)[0])
    np.testing.assert_allclose(carried - start, shift, atol=1e-3)  # rigid, no slip

    # Fingers cannot close past the grab pose (plus a small squeeze).
    fist = np.full(16, 1.5)
    capped = sim.grasp.limit_command(fist)
    grip = sim.grasp._held[apple.body_id].grip
    assert np.all(capped[[1, 2, 5, 6, 9, 10]] <= grip[[1, 2, 5, 6, 9, 10]] + 0.061)

    sim.update_grasp(0.3)            # inside the hysteresis band: still held
    assert sim.held_object_names == ["apple"]
    sim.update_grasp(0.0)            # hand open: let go
    assert sim.held_object_names == []
    assert not apple.held
    _ticks(sim, 30)
    assert apple.anchor is not None   # settled and hovering where it was dropped
    dropped = np.asarray(pb.getBasePositionAndOrientation(apple.body_id)[0])
    assert np.linalg.norm(dropped - carried) < 0.05   # not fired off on release

    sim.reset_objects()
    np.testing.assert_allclose(
        pb.getBasePositionAndOrientation(apple.body_id)[0], apple.home, atol=1e-6
    )


def test_partial_fast_opening_releases_but_grip_jitter_does_not(sim: AllegroSimEnv) -> None:
    apple = sim.objects.objects[0]
    sim.grasp._attach(apple)
    sim.grasp._peak_grip = 0.0
    # Holding: smoothed closure stays high; fast signal jitters around 1.0.
    for fast in (1.0, 0.92, 1.05, 0.9, 1.02):
        sim.update_grasp(1.0, fast)
    assert sim.held_object_names == ["apple"]
    # Fingers open partway (to ~65% of the grip) before the smoothed
    # closure has even moved: that is a release.
    sim.update_grasp(1.0, 0.65)
    assert sim.held_object_names == []
    sim.reset_objects()


def test_grasp_needs_pinch_or_power_grasp() -> None:
    assert is_grasp({"thumb", "index"})                  # pinch
    assert is_grasp({"palm", "index", "middle"})         # power grasp
    assert not is_grasp({"index", "middle", "ring"})     # fingertips only
    assert not is_grasp({"palm", "ring"})                # one finger + palm
    assert not is_grasp({"thumb"})


def test_unknown_scene_object_is_rejected() -> None:
    with pytest.raises(ValueError):
        FloatingObjects(names=("pineapple",))


def test_hand_closure_tracks_finger_flexion() -> None:
    cmd = np.zeros(16)
    assert hand_closure(cmd) == 0.0
    cmd[[1, 2, 3, 5, 6, 7, 9, 10, 11, 14, 15]] = 1.0
    cmd[[0, 4, 8, 12, 13]] = 5.0     # spread / thumb rotation do not count
    assert hand_closure(cmd) == pytest.approx(1.0)


def test_wrist_pose_requires_scene() -> None:
    # sim_env uses PyBullet's default client, so avoid opening a second sim
    # while the module fixture is alive: call the method on a plain stand-in.
    plain = SimpleNamespace(_scene=False)
    with pytest.raises(RuntimeError):
        AllegroSimEnv.set_wrist_pose(plain, np.zeros(3), np.array([0, 0, 0, 1.0]))
