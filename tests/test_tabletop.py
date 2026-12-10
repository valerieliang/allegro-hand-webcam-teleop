from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pybullet")

import pybullet as pb

from simulation.objects import BLOCK_HALF
from simulation.sim_env import AllegroSimEnv
from simulation.tasks import TASK_NAMES, tower_height

_FWD = np.array(pb.getQuaternionFromEuler([0.0, 0.0, np.pi / 2]))


@pytest.fixture(scope="module")
def sim():
    with AllegroSimEnv(gui=False, scene=True, scene_mode="tabletop", task="free") as env:
        yield env


def _ticks(sim: AllegroSimEnv, n: int) -> None:
    for _ in range(n):
        for _ in range(4):
            sim.step()


def _pos(body: int) -> np.ndarray:
    return np.asarray(pb.getBasePositionAndOrientation(body)[0])


def _place(body: int, xyz) -> None:
    pb.resetBasePositionAndOrientation(body, list(xyz), [0, 0, 0, 1])
    pb.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0])


def test_every_task_layout_rests_on_the_table(sim: AllegroSimEnv) -> None:
    for name in TASK_NAMES:
        sim.set_task(name)
        start = [_pos(o.body_id) for o in sim.objects.objects]
        _ticks(sim, 60)
        for obj, p0 in zip(sim.objects.objects, start):
            p = _pos(obj.body_id)
            assert np.linalg.norm(p - p0) < 0.01, f"{name}: {obj.name} moved"
            assert p[2] > sim.surface_z
    sim.set_task("free")


def test_apple_lifted_and_set_down_gently_rests(sim: AllegroSimEnv) -> None:
    sim.set_task("free")
    apple = sim.objects.by_name("apple")
    rest_z = _pos(apple.body_id)[2]
    sim.grasp._attach(apple)
    sim.update_grasp(0.6)
    # Lift 10 cm: it comes with the hand, held firmly.
    sim.set_wrist_pose(sim.palm_position() + [0.0, 0.0, 0.1], _FWD)
    _ticks(sim, 30)
    assert _pos(apple.body_id)[2] == pytest.approx(rest_z + 0.1, abs=0.005)
    assert sim.grip_strength == pytest.approx(1.0)
    # Lower it back to 3 mm above the table, then let go: a gentle landing.
    sim.set_wrist_pose(sim.palm_position() + [0.0, 0.0, -0.097], _FWD)
    _ticks(sim, 30)
    sim.update_grasp(0.0)
    assert sim.held_object_names == []
    _ticks(sim, 60)
    assert _pos(apple.body_id)[2] == pytest.approx(rest_z, abs=0.003)
    status = sim.update_task()
    assert status.message.startswith("Gentle")


def test_dropped_from_height_falls_and_is_reported(sim: AllegroSimEnv) -> None:
    sim.reset_objects()
    apple = sim.objects.by_name("apple")
    rest_z = _pos(apple.body_id)[2]
    sim.grasp._attach(apple)
    sim.update_grasp(0.6)
    sim.set_wrist_pose(sim.palm_position() + [0.0, 0.0, 0.12], _FWD)
    _ticks(sim, 30)
    sim.update_grasp(0.0)
    sim.set_wrist_pose(sim.palm_position() + [0.0, -0.15, 0.0], _FWD)  # get the hand out of the way
    _ticks(sim, 90)
    assert _pos(apple.body_id)[2] == pytest.approx(rest_z, abs=0.01)
    assert sim.update_task().message.startswith("Dropped")
    sim.reset_objects()


def test_loose_grip_slips_and_squeezing_stops_it(sim: AllegroSimEnv) -> None:
    sim.reset_objects()
    _ticks(sim, 10)
    apple = sim.objects.by_name("apple")
    sim.grasp._attach(apple)
    sim.update_grasp(0.6)                       # grab pose: closure 0.6
    sim.set_wrist_pose(sim.palm_position() + [0.0, 0.0, 0.12], _FWD)
    _ticks(sim, 30)
    held_z = _pos(apple.body_id)[2]

    sim.update_grasp(0.6 - 0.05)                # a little loose: slow slip
    assert 0.5 < sim.grip_strength < 1.0
    _ticks(sim, 10)
    slid = held_z - _pos(apple.body_id)[2]
    assert 0.002 < slid < 0.02
    assert sim.held_object_names == ["apple"]

    sim.update_grasp(0.65)                      # squeeze: it stops
    assert sim.grip_strength == pytest.approx(1.0)
    _ticks(sim, 1)
    z = _pos(apple.body_id)[2] - sim.palm_position()[2]
    _ticks(sim, 10)
    assert _pos(apple.body_id)[2] - sim.palm_position()[2] == pytest.approx(z, abs=1e-4)

    sim.update_grasp(0.6 - 0.14)                # very loose: slides right out
    _ticks(sim, 40)
    assert sim.held_object_names == []
    assert sim.grasp.slip_drops >= 1
    sim.reset_objects()


def test_slowly_loosening_a_hard_squeeze_does_not_drop_instantly(sim: AllegroSimEnv) -> None:
    sim.reset_objects()
    apple = sim.objects.by_name("apple")
    sim.grasp._attach(apple)
    sim.update_grasp(0.4)                       # touched it at 0.4
    sim.update_grasp(1.0)                       # then squeezed hard
    sim.update_grasp(0.62, 0.62)                # relaxed by 0.38 from the peak
    assert sim.held_object_names == ["apple"]   # still above the grab pose
    assert sim.grip_strength == pytest.approx(1.0)
    sim.update_grasp(0.0)
    sim.reset_objects()


def test_bowl_task_counts_a_success_and_starts_a_new_round(sim: AllegroSimEnv) -> None:
    sim.set_task("bowl")
    apple = sim.objects.by_name("apple")
    bowl = sim.containers[0]
    assert sim.update_task().successes == 0
    _place(apple.body_id, bowl.center + [0.0, 0.0, 0.05])
    for _ in range(80):                         # ~1.3 s: settle 0.5 s, then win
        _ticks(sim, 1)
        status = sim.update_task()
    assert status.successes == 1
    assert status.message.startswith("SUCCESS")
    assert status.best_time is not None
    for _ in range(120):                        # celebration pause, then reset
        _ticks(sim, 1)
        status = sim.update_task()
    assert not bowl.contains(_pos(apple.body_id))
    assert status.successes == 1
    assert status.elapsed < 1.5                 # the timer restarted


def test_sort_task_needs_matching_colours(sim: AllegroSimEnv) -> None:
    sim.set_task("sort")
    baskets = {b.colour: b for b in sim.containers}
    for obj in sim.objects.objects:
        wrong = "green" if obj.colour != "green" else "red"
        _place(obj.body_id, baskets[wrong].center + [0.0, 0.0, 0.06])
    _ticks(sim, 60)
    assert sim.update_task().progress == "0/4 sorted"
    # Two fruit share the yellow basket: put them side by side.
    offsets = {"banana": [0.0, -0.045, 0.06], "lemon": [0.0, 0.05, 0.06]}
    for obj in sim.objects.objects:
        _place(obj.body_id, baskets[obj.colour].center + offsets.get(obj.name, [0, 0, 0.06]))
    _ticks(sim, 90)
    status = sim.update_task()
    assert status.progress == "4/4 sorted"


def test_stack_task_detects_a_tower(sim: AllegroSimEnv) -> None:
    sim.set_task("stack")
    z = sim.surface_z + BLOCK_HALF
    for i, obj in enumerate(sim.objects.objects):
        _place(obj.body_id, [0.0, 0.22, z + 2 * BLOCK_HALF * i + 0.002])
    _ticks(sim, 60)
    for _ in range(40):
        _ticks(sim, 1)
        status = sim.update_task()
    assert status.successes == 1


def test_tower_height_ignores_offset_and_floating_blocks() -> None:
    h = BLOCK_HALF
    base = np.array([0.0, 0.2, 0.15 + h])
    assert tower_height([base, base + [0, 0, 2 * h], base + [0, 0, 4 * h]], 0.15) == 3
    assert tower_height([base, base + [0.05, 0, 2 * h]], 0.15) == 1       # slid off
    assert tower_height([base + [0, 0, 0.1]], 0.15) == 0                  # not on table


def test_mechanisms_drag_along_their_joints(sim: AllegroSimEnv) -> None:
    sim.set_task("mechanisms")
    drawer = sim.mechanisms.by_name("drawer")
    sim.grasp._attach_mech(drawer)
    sim.update_grasp(0.6)
    # Pull back and sideways: only the motion along the track counts.
    sim.set_wrist_pose(sim.palm_position() + [0.05, -0.11, 0.03], _FWD)
    _ticks(sim, 40)
    assert drawer.position() == pytest.approx(0.11, abs=0.005)
    sim.update_grasp(0.0)
    _ticks(sim, 20)
    assert drawer.position() == pytest.approx(0.11, abs=0.005)  # stays open

    knob = sim.mechanisms.by_name("knob")
    sim.grasp._attach_mech(knob)
    sim.update_grasp(0.6)
    roll = pb.getQuaternionFromAxisAngle([0, 1, 0], np.radians(100))
    _, turned = pb.multiplyTransforms([0, 0, 0], roll, [0, 0, 0], _FWD.tolist())
    sim.set_wrist_pose(sim.palm_position(), np.array(turned))
    _ticks(sim, 40)
    assert abs(knob.position()) == pytest.approx(np.radians(100), abs=0.05)
    assert knob.done
    sim.update_grasp(0.0)

    lever = sim.mechanisms.by_name("lever")
    r0 = np.array([0.0, -0.06, 0.13])           # palm just in front of the ball
    sim.set_wrist_pose(lever.pivot + r0, _FWD)
    _ticks(sim, 30)
    q0 = lever.position()
    sim.grasp._attach_mech(lever)
    sim.update_grasp(0.6)
    c, s_ = np.cos(0.85), np.sin(0.85)          # sweep the palm 0.85 rad about the hinge
    r1 = np.array([0.0, r0[1] * c - r0[2] * s_, r0[1] * s_ + r0[2] * c])
    sim.set_wrist_pose(lever.pivot + r1, _FWD)
    _ticks(sim, 40)
    assert lever.position() == pytest.approx(q0 + 0.85, abs=0.03)
    sim.update_grasp(0.0)

    button = sim.mechanisms.by_name("button")
    assert not button.grabbable
    face = button.pivot + [0, -0.03, 0]
    sim.set_wrist_pose(face + [0, -0.08, 0], _FWD)
    _ticks(sim, 40)
    for dy in np.linspace(-0.06, 0.0, 20):
        sim.set_wrist_pose(face + [0, dy, 0], _FWD)
        _ticks(sim, 2)
    assert button.pressed and button.presses >= 1
    sim.set_wrist_pose(face + [0, -0.12, 0], _FWD)
    _ticks(sim, 60)
    assert not button.pressed                   # springs back out

    status = sim.update_task()
    assert status.progress == "drawer+ lever+ knob+ button+"
    sim.reset_objects()
    assert drawer.position() == pytest.approx(0.0, abs=1e-6)
    assert not drawer.done


def test_snapshot_restore_round_trips(sim: AllegroSimEnv) -> None:
    sim.set_task("bowl")
    apple = sim.objects.by_name("apple")
    sim.grasp._attach(apple)
    sim.update_grasp(0.6)
    sim.set_wrist_pose(sim.palm_position() + [0.0, 0.02, 0.08], _FWD)
    _ticks(sim, 10)
    snap = sim.snapshot()
    before = sim.observe()
    sim.update_grasp(0.0)
    _ticks(sim, 40)
    sim.restore(snap)
    after = sim.observe()
    assert after["held"] == ["apple"]
    np.testing.assert_allclose(after["objects"]["apple"], before["objects"]["apple"], atol=1e-6)
    np.testing.assert_allclose(after["palm"], before["palm"], atol=1e-6)
    sim.update_grasp(0.0)
    sim.reset_objects()


def test_tasks_need_tabletop() -> None:
    with pytest.raises(ValueError):
        AllegroSimEnv.__init__(object.__new__(AllegroSimEnv), gui=False, scene=True,
                               task="bowl")


def test_every_task_target_is_within_comfortable_reach(sim: AllegroSimEnv) -> None:
    """Grasp / drop / handle poses fit the default wrist workspace, needing
    at most a 1.6x bigger palm on camera (hand ~40% closer)."""
    from control.teleop_loop import TeleopConfig

    cfg = TeleopConfig()
    for name in TASK_NAMES:
        sim.set_task(name)
        palms = [_pos(o.body_id) + [-0.03, -0.06, -0.06] for o in sim.objects.objects]
        palms += [c.center + [0.03, -0.06, 0.06] for c in sim.containers]
        for m in sim.mechanisms.items if sim.mechanisms else []:
            lo, hi = pb.getAABB(m.body_id, 0)
            palms.append(np.array([(lo[0] + hi[0]) / 2, lo[1] - 0.03, (lo[2] + hi[2]) / 2 - 0.04]))
        for p in palms:
            forward = p[1] - cfg.wrist_center_y
            assert abs(p[0]) <= cfg.wrist_workspace_x / 2, name
            assert abs(forward) <= cfg.wrist_depth_range, name
            assert abs(p[2] - cfg.wrist_center_z) <= cfg.wrist_workspace_z / 2, name
            assert np.exp(forward / cfg.wrist_depth_gain) < 1.6, name
    sim.set_task("free")


def test_reach_marker_shows_where_the_hand_will_grab(sim: AllegroSimEnv) -> None:
    sim.set_task("free")
    apple = sim.objects.by_name("apple")
    target = _pos(apple.body_id) + [0.0, -0.11, 0.25]       # high above, behind the apple
    sim.set_wrist_pose(target, _FWD)
    _ticks(sim, 40)
    sim.update_task()
    marker = np.asarray(pb.getBasePositionAndOrientation(sim._marker)[0])
    np.testing.assert_allclose(marker[:2], sim.grab_point()[:2], atol=0.01)
    assert marker[2] == pytest.approx(sim.surface_z, abs=0.005)
    assert not sim._marker_low
    # Over the apple, the shadow sits on top of it rather than hidden under it.
    sim.set_wrist_pose(target + [0.0, 0.11 - 0.05, 0.0], _FWD)
    _ticks(sim, 30)
    sim.update_task()
    marker = np.asarray(pb.getBasePositionAndOrientation(sim._marker)[0])
    assert marker[2] > _pos(apple.body_id)[2]
    sim.set_wrist_pose(target - [0.0, 0.0, 0.2], _FWD)     # down to grabbing height
    _ticks(sim, 40)
    sim.update_task()
    assert sim._marker_low
    sim.set_wrist_pose(np.array([0.0, -0.3, 0.3]), _FWD)     # off the table: hidden
    _ticks(sim, 60)
    sim.update_task()
    assert pb.getBasePositionAndOrientation(sim._marker)[0][2] < -1.0
    sim.reset_objects()
