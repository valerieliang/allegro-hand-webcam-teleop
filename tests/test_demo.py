from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("pybullet")

import pybullet as pb

from control.teleop_loop import _draw_hud
from data.dataset import build_dataset, demo_arrays
from data.recorder import DemoRecorder, load_demo
from data.replay import make_env, object_error, replay_ticks
from simulation.robot_controller import hand_closure
from simulation.sim_env import AllegroSimEnv
from simulation.tasks import TaskStatus

_FWD = np.array(pb.getQuaternionFromEuler([0.0, 0.0, np.pi / 2]))


def _scripted_session(sim: AllegroSimEnv, recorder: DemoRecorder) -> None:
    """Reach for the apple, close the fingers on it (a real contact grasp),
    carry it over the bowl, lower it and let go -- driving the sim exactly
    the way the teleop loop does, and recording every tick."""
    apple = sim.objects.by_name("apple")
    bowl = sim.containers[0]
    apple_pos = np.asarray(pb.getBasePositionAndOrientation(apple.body_id)[0])
    grasp_at = apple_pos + [-0.03, -0.06, -0.06]      # palm low behind the apple
    open_hand = np.zeros(16)
    open_hand[[12, 13]] = [1.0, 0.3]

    def fingers(c: float) -> np.ndarray:
        cmd = open_hand.copy()
        cmd[[1, 2, 3, 5, 6, 7, 9, 10, 11, 14, 15]] = c
        return cmd

    plan = [(grasp_at + [0.0, -0.1, 0.06], 0.0)] * 25 + [(grasp_at, 0.0)] * 30
    plan += [(grasp_at, c) for c in np.linspace(0.0, 0.6, 20)] + [(grasp_at, 0.6)] * 10
    plan += [(grasp_at + [0.0, 0.0, 0.1], 0.6)] * 25
    events: list[str] = []
    i = 0
    extended = False
    while i < len(plan):
        if i == len(plan) - 1 and not extended:
            extended = True
            assert sim.held_object_names == ["apple"], "scripted grasp failed"
            offset = np.asarray(pb.getBasePositionAndOrientation(apple.body_id)[0])                 - sim.palm_position()
            over = bowl.center - offset
            plan += [(over + [0.0, 0.0, 0.12], 0.6)] * 40
            plan += [(over + [0.0, 0.0, 0.05], 0.6)] * 30
            plan += [(over + [0.0, 0.0, 0.05], 0.0)] * 5
            plan += [(over + [0.0, -0.15, 0.1], 0.0)] * 60
        target, c = plan[i]
        if i == 10:
            sim.reset_objects()             # a key press mid-demo
            events = ["reset"]
        substeps = 4 + (i % 3)              # uneven loop timing, like the real loop
        command = fingers(c)
        sim.set_joint_angles(command)
        sim.set_wrist_pose(target, _FWD, blend_steps=substeps)
        closure = hand_closure(command)
        sim.update_grasp(closure, closure)
        for _ in range(substeps):
            sim.step()
        sim.update_task()
        sim.touch_summary()                 # as the teleop loop does for its HUD
        recorder.tick(substeps=substeps, command=command, wrist=(target, _FWD),
                      closure=closure, fast_closure=closure, grasp_update=True,
                      events=events, observation=sim.observe())
        events = []
        i += 1


def test_record_replay_and_dataset_round_trip(tmp_path) -> None:
    path = tmp_path / "demo_bowl_test.jsonl"
    with AllegroSimEnv(gui=False, scene=True, scene_mode="tabletop", task="bowl") as sim:
        # Start mid-session: things already moved, so the initial state matters.
        for _ in range(30):
            sim.step()
        recorder = DemoRecorder(path, sim.settings, sim.snapshot())
        _scripted_session(sim, recorder)
        status = sim.update_task()
        recorder.close({"successes": status.successes})
        bowl = sim.containers[0]
        landed = np.asarray(pb.getBasePositionAndOrientation(
            sim.objects.by_name("apple").body_id)[0])
        assert bowl.contains(landed)        # the scripted demo itself succeeds
        assert status.successes == 1

    header, ticks, footer = load_demo(path)
    n = len(ticks)
    assert footer["ticks"] == n == 245
    assert ticks[10]["events"] == ["reset"]

    with make_env(header, gui=False) as sim:
        sim.restore(header["initial_state"])
        replay_ticks(sim, ticks)
        error = object_error(sim, ticks[-1]["obs"])
        assert error["apple"] < 0.002
        assert sim.update_task().successes == footer["successes"]

    obs, act, _ = demo_arrays(path)
    assert obs.shape == (n, 16 + 3 + 4 + 7)
    assert act.shape == (n, 16 + 7 + 1)
    np.testing.assert_allclose(act[70, :16], ticks[70]["command"], atol=1e-5)
    np.testing.assert_allclose(obs[71, -7:], ticks[70]["obs"]["objects"]["apple"], atol=1e-5)
    data = build_dataset([path, path])
    assert len(data["observations"]) == 2 * n
    assert list(data["episode_start"]) == [0, n]


def test_truncated_demo_still_loads(tmp_path) -> None:
    path = tmp_path / "demo_cut.jsonl"
    path.write_text(json.dumps({"type": "header", "sim": {}, "initial_state": {}}) + "\n"
                    + json.dumps({"type": "tick", "x": 1}) + "\n" + '{"type": "ti',
                    encoding="utf-8")
    _, ticks, footer = load_demo(path)
    assert len(ticks) == 1 and footer is None


def test_hud_draws_task_grip_and_recording() -> None:
    frame = np.zeros((360, 640, 3), np.uint8)
    status = TaskStatus("bowl", "Apple in the bowl", "Put the apple in the bowl", 3.2, 2,
                        2.5, "in bowl", "SUCCESS! 2.5 s")
    _draw_hud(frame, 30.0, None, "hand", "mediapipe", held=["apple"], interactive=True,
              task=status, grip=0.4, recording=True)
    assert frame.any()
