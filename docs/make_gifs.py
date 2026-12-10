"""Render the README's GIFs: scripted apple interactions in the tabletop scene.

    python docs/make_gifs.py            # writes docs/media/*.gif

The hand is driven along scripted paths, not by a webcam, but everything
else is the real simulation: the fingers close on the apple through actual
contacts (grasp assist decides when it is held), gravity, slipping and the
task checks all run as in the game, and the overlays are the game's own HUD
pieces (grip meter, task panel).  Needs Pillow (``pip install pillow``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pybullet as pb
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.teleop_loop import _draw_grip, _draw_task  # noqa: E402
from simulation.robot_controller import FLEX_JOINTS, hand_closure  # noqa: E402
from simulation.sim_env import AllegroSimEnv  # noqa: E402

OUT = ROOT / "docs" / "media"
W, H = 600, 380
FPS = 15
_TICKS_PER_FRAME = 60 // FPS          # 60 Hz control, 4 physics steps per tick
_FWD = np.array(pb.getQuaternionFromEuler([0.0, 0.0, np.pi / 2]))
# Palm pose (relative to the apple) from which closing the fingers grasps it.
_GRASP_OFFSET = np.array([-0.03, -0.06, -0.06])


class Director:
    """Drives the sim tick by tick and collects rendered frames."""

    def __init__(self, sim: AllegroSimEnv, caption: str, camera: dict) -> None:
        self.sim = sim
        self.caption = caption
        self.camera = camera
        self.frames: list[Image.Image] = []
        self.palm = sim.palm_position()
        self.closure = 0.0
        self.tick = 0
        self.status = None

    def command(self) -> np.ndarray:
        cmd = np.zeros(16)
        cmd[[12, 13]] = [1.0, 0.3]                  # thumb opposed
        cmd[list(FLEX_JOINTS)] = self.closure
        return cmd

    def step(self) -> None:
        cmd = self.command()
        self.sim.set_joint_angles(cmd)
        self.sim.set_wrist_pose(self.palm, _FWD, blend_steps=4)
        self.sim.update_grasp(hand_closure(cmd))
        for _ in range(4):
            self.sim.step()
        self.status = self.sim.update_task()
        if self.tick % _TICKS_PER_FRAME == 0:
            self.frames.append(self.render())
        self.tick += 1

    def move(self, target, seconds: float, closure: float | None = None) -> None:
        """Ease the palm (and optionally the finger closure) to a target."""
        start, c0 = self.palm.copy(), self.closure
        c1 = c0 if closure is None else closure
        n = max(1, round(seconds * 60))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)                 # smoothstep
            self.palm = start + (np.asarray(target) - start) * s
            self.closure = c0 + (c1 - c0) * s
            self.step()

    def hold(self, seconds: float) -> None:
        for _ in range(round(seconds * 60)):
            self.step()

    def render(self) -> Image.Image:
        cam = self.camera
        view = pb.computeViewMatrixFromYawPitchRoll(cam["target"], cam["distance"],
                                                    cam["yaw"], cam["pitch"], 0, 2)
        proj = pb.computeProjectionMatrixFOV(55, W / H, 0.01, 5)
        _, _, rgb, *_ = pb.getCameraImage(W, H, view, proj, renderer=pb.ER_TINY_RENDERER,
                                          lightDirection=[0.4, -0.6, 1.0], shadow=1)
        img = cv2.cvtColor(np.reshape(rgb, (H, W, 4))[:, :, :3].astype(np.uint8),
                           cv2.COLOR_RGB2BGR)
        # Dark translucent bands behind the HUD text, so it reads against
        # the bright floor (the game's camera window is darker).
        shade = img.copy()
        cv2.rectangle(shade, (0, 0), (W, 118), (20, 20, 20), -1)
        cv2.rectangle(shade, (0, H - 26), (W, H), (20, 20, 20), -1)
        img = cv2.addWeighted(shade, 0.55, img, 0.45, 0)
        if self.status is not None:
            _draw_task(img, self.status)
        grip = self.sim.grip_strength
        if grip is not None:
            _draw_grip(img, grip)
        cv2.putText(img, self.caption, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 2, cv2.LINE_AA)
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    def save(self, name: str) -> Path:
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / name
        # One shared palette keeps the file small and stops colour flicker.
        palette = self.frames[len(self.frames) // 2].quantize(colors=128, method=Image.MEDIANCUT)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in self.frames]
        frames[0].save(path, save_all=True, append_images=frames[1:],
                       duration=1000 // FPS, loop=0, optimize=True)
        return path


def _apple_pos(sim: AllegroSimEnv) -> np.ndarray:
    return np.asarray(pb.getBasePositionAndOrientation(sim.objects.by_name("apple").body_id)[0])


def _grab_apple(d: Director) -> np.ndarray:
    """Reach in behind the apple, close the fingers on it, return the
    apple's offset from the palm while held."""
    grasp_at = _apple_pos(d.sim) + _GRASP_OFFSET
    # Over, down behind it, then straight in.  The thumb sticks out sideways,
    # so a diagonal approach can sweep through the apple, and coming down
    # onto it pins it against the table until the solver squirts it away.
    d.move([grasp_at[0], grasp_at[1] - 0.12, 0.36], 0.7)
    d.move(grasp_at + [0.0, -0.12, 0.0], 0.7)
    d.move(grasp_at, 0.7)
    d.move(grasp_at, 0.6, closure=0.6)
    d.hold(0.2)
    if d.sim.held_object_names != ["apple"]:
        raise RuntimeError("scripted grasp missed the apple")
    return _apple_pos(d.sim) - d.sim.palm_position()


def clip_pick_and_place() -> Path:
    with AllegroSimEnv(gui=False, scene=True, scene_mode="tabletop", task="free") as sim:
        d = Director(sim, "Pick up, carry, set down gently",
                     {"target": [0.08, 0.2, 0.24], "distance": 0.62, "yaw": 130, "pitch": -28})
        d.hold(0.3)
        rest_z = _apple_pos(sim)[2]
        offset = _grab_apple(d)
        lifted = d.palm + [0.0, 0.0, 0.12]
        d.move(lifted, 0.7)
        over = lifted + [0.17, 0.02, 0.0]
        d.move(over, 1.0)
        down = over.copy()
        down[2] = rest_z - offset[2] + 0.003      # apple 3 mm above the table
        d.move(down, 0.9)
        d.move(down, 0.25, closure=0.0)            # open: it settles gently
        d.move(down + [0.0, -0.12, 0.08], 0.8)
        d.hold(0.8)
        return d.save("pick_and_place.gif")


def clip_grip_slip() -> Path:
    with AllegroSimEnv(gui=False, scene=True, scene_mode="tabletop", task="free") as sim:
        d = Director(sim, "Loosen your grip and it slips; squeeze to stop",
                     {"target": [-0.02, 0.19, 0.3], "distance": 0.45, "yaw": 125, "pitch": -12})
        d.hold(0.2)
        _grab_apple(d)
        grab = sim.grasp._grab_closure
        d.move(d.palm + [0.0, 0.0, 0.16], 0.8, closure=grab + 0.1)
        d.hold(0.4)
        d.move(d.palm, 0.3, closure=grab - 0.06)    # a little loose: it creeps
        d.hold(0.9)
        d.move(d.palm, 0.2, closure=grab + 0.1)     # squeeze: it stops
        d.hold(0.9)
        d.move(d.palm, 0.3, closure=grab - 0.14)    # very loose: it slides out
        d.hold(1.4)
        d.move(d.palm, 0.3, closure=0.0)
        d.hold(0.4)
        return d.save("grip_slip.gif")


def clip_bowl_task() -> Path:
    with AllegroSimEnv(gui=False, scene=True, scene_mode="tabletop", task="bowl") as sim:
        d = Director(sim, "Task: apple in the bowl",
                     {"target": [0.01, 0.22, 0.22], "distance": 0.7, "yaw": 140, "pitch": -32})
        d.hold(0.3)
        offset = _grab_apple(d)
        bowl = sim.containers[0].center
        above = bowl - offset + [0.0, 0.0, 0.1]
        d.move(d.palm + [0.0, 0.0, 0.1], 0.6)
        d.move(above, 1.1)
        d.move(above - [0.0, 0.0, 0.05], 0.6)
        d.move(d.palm, 0.25, closure=0.0)
        d.move(d.palm + [0.0, -0.12, 0.08], 0.8)
        for _ in range(180):                       # until the round is won...
            if sim.runner.successes:
                break
            d.step()
        if sim.runner.successes != 1:
            raise RuntimeError("the apple did not count as in the bowl")
        d.hold(1.0)                                # ...then end on the banner
        return d.save("bowl_task.gif")


def main() -> None:
    for make in (clip_pick_and_place, clip_grip_slip, clip_bowl_task):
        path = make()
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
