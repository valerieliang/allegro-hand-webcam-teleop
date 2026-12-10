"""Replay a recorded teleop demonstration in the simulator.

    python -m data.replay data/sessions/demo_bowl_20261210_141500.jsonl
    python -m data.replay DEMO --speed 0.5          # slow motion
    python -m data.replay DEMO --headless           # no window, just check it

The scene is rebuilt from the demo header and restored to the recorded
initial state, then every tick's actions (joint command, wrist target,
grasp closures, key events) are applied with the same number of physics
sub-steps.  At the end the replayed object poses are compared with the
recorded ones; PyBullet is deterministic for the same call sequence, so
they normally match to well under a millimetre.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from data.recorder import load_demo

_ROOT = Path(__file__).resolve().parents[1]
_URDF = _ROOT / "simulation" / "assets" / "allegro" / "allegro_hand_right.urdf"


def make_env(header: dict, gui: bool):
    from simulation.sim_env import AllegroSimEnv

    s = header["sim"]
    return AllegroSimEnv(
        urdf_path=_URDF, gui=gui, timestep=s["timestep"], gravity=s["gravity"],
        scene=s["scene"], scene_mode=s["scene_mode"], task=s["task"],
        scene_objects=tuple(s["scene_objects"]),
        grasp_close_rad=s["grasp_close_rad"], grasp_release_rad=s["grasp_release_rad"],
        grasp_release_drop_rad=s["grasp_release_drop_rad"], grip_slip=s["grip_slip"],
    )


def apply_events(sim, events: list[str]) -> None:
    for event in events:
        if event == "reset":
            sim.reset_objects()
        elif event.startswith("task:"):
            sim.set_task(event.removeprefix("task:"))


def replay_ticks(sim, ticks: list[dict], speed: float = 0.0, on_tick=None) -> None:
    """Apply recorded actions.  ``speed`` > 0 paces playback against the
    wall clock (1 = real time); 0 runs as fast as possible."""
    for i, tick in enumerate(ticks):
        t0 = time.perf_counter()
        apply_events(sim, tick["events"])
        sim.set_joint_angles(np.asarray(tick["command"]))
        if tick["wrist"] is not None:
            pos, quat = tick["wrist"]
            sim.set_wrist_pose(np.asarray(pos), np.asarray(quat), blend_steps=tick["substeps"])
        if tick["grasp_update"]:
            sim.update_grasp(tick["closure"], tick["fast_closure"])
        for _ in range(tick["substeps"]):
            sim.step()
        if sim.runner is not None:
            sim.update_task()
        sim.touch_summary()             # the live loop's HUD query, see teleop_loop
        if on_tick is not None:
            on_tick(i, tick)
        if speed > 0:
            wait = tick["substeps"] * sim.timestep / speed - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)


def object_error(sim, recorded_obs: dict) -> dict[str, float]:
    """Distance (m) between replayed and recorded object positions."""
    now = sim.observe().get("objects", {})
    return {name: float(np.linalg.norm(np.asarray(now[name][:3]) - np.asarray(pose[:3])))
            for name, pose in recorded_obs.get("objects", {}).items() if name in now}


def replay(path: str | Path, gui: bool = True, speed: float = 1.0) -> dict[str, float]:
    header, ticks, _ = load_demo(path)
    if not ticks:
        raise ValueError(f"{path} has no ticks.")
    with make_env(header, gui) as sim:
        sim.restore(header["initial_state"])
        replay_ticks(sim, ticks, speed=speed if gui else 0.0)
        error = object_error(sim, ticks[-1]["obs"])
        status = sim.update_task()
    print(f"[replay] {len(ticks)} ticks, "
          f"{sum(t['substeps'] for t in ticks) * header['sim']['timestep']:.1f} s simulated")
    if status is not None:
        print(f"[replay] task {status.name}: {status.successes} success(es)")
    for name, err in error.items():
        print(f"[replay] {name}: ends {err * 1000:.2f} mm from the recording")
    return error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("demo", type=Path)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    replay(args.demo, gui=not args.headless, speed=args.speed)


if __name__ == "__main__":
    main()
