"""Turn recorded demonstrations into arrays for imitation learning.

    python -m data.dataset data/sessions -o data/dataset.npz
    python -m data.dataset data/sessions --task bowl -o data/bowl.npz

Each control tick becomes one (observation, action) pair:

  observation  joint angles (16), palm position (3), hand quaternion (4),
               then each object's pose (7 = xyz + quaternion) in the demo's
               object order, then each mechanism's joint position (1).
  action       Allegro joint command (16), wrist target position (3) and
               quaternion (4) (the current palm pose when there was no
               target that tick), and the grasp closure (1).

Observations are taken BEFORE the tick's action (the previous tick's
result; the first tick uses the recorded initial state), so action[i] is
what the operator did in response to observation[i].  ``episode`` gives the
demo index of every row and ``episode_start`` the first row of each demo.
Demos of different tasks have different object sets, so build one dataset
per task (``--task``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data.recorder import load_demo


def _obs_vector(obs: dict, objects: list[str], mechanisms: list[str]) -> np.ndarray:
    parts = [obs["joints"], obs["palm"], obs["hand_quat"]]
    parts += [obs["objects"][name] for name in objects]
    parts += [[obs["mechanisms"][name]] for name in mechanisms]
    return np.concatenate([np.asarray(p, dtype=np.float32) for p in parts])


def _initial_obs(state: dict, first_tick: dict) -> dict:
    """Observation dict rebuilt from a snapshot (for the first tick)."""
    obs = dict(first_tick["obs"])       # same keys / object order
    obs["joints"] = [q for q, _ in state["hand"]["joints"]]
    obs["hand_quat"] = state["hand"]["base"][1]
    # Palm position is not in the snapshot; the first tick's is within a
    # few millimetres of it (one control step of motion).
    if "objects" in state:
        obs["objects"] = {n: [*o["pose"][0], *o["pose"][1]] for n, o in state["objects"].items()}
    if "mechanisms" in state:
        obs["mechanisms"] = {n: m["q"][0] for n, m in state["mechanisms"].items()}
    return obs


def demo_arrays(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """(observations, actions, info) for one demo file."""
    header, ticks, _ = load_demo(path)
    if not ticks:
        return np.zeros((0, 0), np.float32), np.zeros((0, 24), np.float32), {}
    first = ticks[0]["obs"]
    objects = list(first.get("objects", {}))
    mechanisms = list(first.get("mechanisms", {}))
    prev = _initial_obs(header["initial_state"], ticks[0])
    obs_rows, act_rows = [], []
    for tick in ticks:
        if set(tick["obs"].get("objects", {})) != set(objects):
            break           # task switched mid-demo: the layout changed, stop here
        obs_rows.append(_obs_vector(prev, objects, mechanisms))
        if tick["wrist"] is not None:
            wrist = [*tick["wrist"][0], *tick["wrist"][1]]
        else:
            wrist = [*prev["palm"], *prev["hand_quat"]]
        act_rows.append(np.asarray([*tick["command"], *wrist, tick["closure"]], np.float32))
        prev = tick["obs"]
    info = {"task": header["sim"].get("task"), "objects": objects, "mechanisms": mechanisms}
    return np.stack(obs_rows), np.stack(act_rows), info


def build_dataset(paths: list[Path], task: str | None = None) -> dict[str, np.ndarray]:
    obs, act, episode, starts, names = [], [], [], [], []
    layout = None
    for path in sorted(paths):
        o, a, info = demo_arrays(path)
        if len(o) == 0 or (task is not None and info.get("task") != task):
            continue
        key = (tuple(info["objects"]), tuple(info["mechanisms"]))
        if layout is None:
            layout = key
        elif key != layout:
            print(f"[dataset] skipping {path.name}: different scene layout "
                  f"(build one dataset per task with --task)")
            continue
        starts.append(sum(len(x) for x in obs))
        episode.append(np.full(len(o), len(names), np.int32))
        obs.append(o)
        act.append(a)
        names.append(path.name)
    if not obs:
        raise ValueError("No usable demos found.")
    return {
        "observations": np.concatenate(obs),
        "actions": np.concatenate(act),
        "episode": np.concatenate(episode),
        "episode_start": np.asarray(starts, np.int64),
        "files": np.asarray(names),
        "objects": np.asarray(layout[0]),
        "mechanisms": np.asarray(layout[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="demo .jsonl file or a folder of them")
    parser.add_argument("-o", "--output", type=Path, default=Path("data/dataset.npz"))
    parser.add_argument("--task", help="only demos of this task")
    args = parser.parse_args()
    paths = sorted(args.source.glob("demo_*.jsonl")) if args.source.is_dir() else [args.source]
    data = build_dataset(paths, args.task)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
    print(f"[dataset] {len(data['episode_start'])} demos, {len(data['observations'])} steps, "
          f"obs {data['observations'].shape[1]}-d, action {data['actions'].shape[1]}-d "
          f"-> {args.output}")


if __name__ == "__main__":
    main()
