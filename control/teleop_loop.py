"""Real-time teleoperation loop.

Wires the full pipeline at a fixed control rate:

  Camera -> HandTracker -> retarget() -> AllegroController -> AllegroSimEnv
  HandTracker -> WristPoseMapper (palm position + orientation) -> sim base

With ``interactive_scene`` on, the hand moves around a scene and can grab
things (see simulation/objects.py and simulation/grasp.py).  With
``scene_mode: tabletop`` the objects sit on a table under gravity and a
``task`` (simulation/tasks.py) sets the goal; the HUD shows the round timer,
success count, progress and a grip meter.

Keys (camera window focused): Q quit, R reset / new round, C calibrate depth,
T next task, D start / stop recording a demonstration (data/recorder.py).

Notes:
  - Camera window pinned to top-left; PyBullet GUI spawns to the right.
  - PyBullet disconnect guard: loop exits cleanly if the GUI is closed.
  - Physics is advanced by the REAL time elapsed since the previous loop
    iteration (in whole physics timesteps), so the simulated hand moves at
    real-time speed even when the loop cannot hold target_hz (for example
    when MediaPipe inference is slow).  A fixed 4 sub-steps per loop ran the
    sim in slow motion whenever the loop was slower than 60 Hz.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from control.latency_monitor import LatencyMonitor
from cv.camera import open_camera, read_frame
from cv.hand_tracker import HandTracker
from cv.smoothing import AngleSmoother, HandLandmarkSmoother
from data.recorder import DemoRecorder
from kinematics.retargeting import retarget_all
from kinematics.wrist_pose import WristPoseMapper
from simulation.robot_controller import (
    AllegroController,
    hand_closure,
    retarget_closure,
)
from viz.overlay import draw_hands

# Never advance physics by more than this many timesteps in one loop pass
# (24 * 1/240 s = 0.1 s) so a long stall cannot trigger a huge catch-up burst.
_MAX_SUBSTEPS = 24
_DEFAULT_TIMESTEP = 1.0 / 240.0


@dataclass
class TeleopConfig:
    """All runtime settings for the teleoperation loop."""

    # Camera
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720

    # Hand tracker
    max_num_hands: int = 1
    min_detection_confidence: float = 0.6
    min_tracking_confidence: float = 0.5
    model_asset_path: str = "models/hand_landmarker.task"
    model_asset_url: str = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task"
    )

    # Simulation
    urdf_path: str = "simulation/assets/allegro/allegro_hand_right.urdf"
    gui: bool = True
    gravity: float = 0.0

    # Interactive scene: floor, hovering fruit, movable wrist, grasping.
    interactive_scene: bool = True
    # Physical hand the user controls with ("right" or "left"); the palm
    # normal direction depends on it.
    wrist_hand: str = "right"
    # Objects in the scene (names from simulation/objects.py FRUIT).
    scene_objects: tuple[str, ...] = ("apple",)
    # "tabletop": objects rest on a table under gravity, with tasks.
    # "floating": the original zero-g scene, fruit hovering in the air.
    scene_mode: str = "tabletop"
    # Tabletop task: free, bowl, sort, stack, mechanisms (T cycles in-game).
    task: str = "free"
    # Loosen your grip and held objects slip (squeeze to stop them).
    grip_slip: bool = True
    # Where D saves demonstrations.
    demo_dir: str = "data/sessions"
    # Workspace (metres) covered when the palm crosses the whole camera frame.
    wrist_workspace_x: float = 0.6
    wrist_workspace_z: float = 0.4
    wrist_center_z: float = 0.28
    # Where the palm sits (forward, m) at the calibrated distance: a little
    # forward, over the front of the table.
    wrist_center_y: float = 0.08
    # Depth from apparent palm size: metres per e-fold of palm size, and
    # clamp (+/- m around wrist_center_y).  At 0.5, a palm 1.5x bigger on
    # camera reaches 0.2 m forward.
    wrist_depth_gain: float = 0.5
    wrist_depth_range: float = 0.3
    # Palm size (frame-height units) that maps to depth 0; press C to set it.
    wrist_ref_palm_size: float = 0.2
    # One Euro smoothing: min_cutoff (Hz) = smoothing when still (lower is
    # steadier); beta = how fast it loosens up when you move (higher is
    # snappier).  Depth and rotation are noisier, so they have their own.
    wrist_min_cutoff: float = 1.5
    wrist_beta: float = 6.0
    wrist_depth_min_cutoff: float = 0.8
    wrist_rotation_min_cutoff: float = 1.0
    wrist_rotation_beta: float = 0.6
    # Grasp assist hysteresis on mean finger flexion (rad).
    grasp_close_rad: float = 0.35
    grasp_release_rad: float = 0.22
    # Let go as soon as the fingers open this much (rad of mean flexion) from
    # the tightest grip; lower = hair-trigger release, higher = sticky.
    grasp_release_drop_rad: float = 0.3

    # Control rate. The loop advances physics by real elapsed time, so a lower
    # achieved rate only reduces smoothness, not the speed of the hand.
    target_hz: float = 60.0
    limits_path: str = "kinematics/joint_limits.yaml"

    # Smoothing / dropout handling
    landmark_smoothing_alpha: float = 0.45
    hand_min_score: float = 0.35
    hand_hold_frames: int = 3
    angle_smoothing_alpha: float = 0.35
    angle_deadband_rad: float = 0.015
    angle_max_step_rad: float = 0.22

    # Display
    show_camera: bool = True
    camera_window: str = "Hand Tracking"
    # Show the camera preview like a mirror (matches the first-person sim).
    mirror_preview: bool = True
    handedness_display: str = "mediapipe"

    # Camera window screen position (pixels from top-left of monitor)
    camera_window_x: int = 0
    camera_window_y: int = 30
    # Display size for the camera window (independent of capture resolution)
    display_width: int = 640
    display_height: int = 360

    # Latency logging
    log_latency: bool = True
    latency_window: int = 30


class TeleopLoop:
    """Full teleoperation pipeline."""

    def __init__(self, config: TeleopConfig | None = None) -> None:
        self._cfg = config or TeleopConfig()
        self._capture = None
        self._tracker: HandTracker | None = None
        self._sim: Any | None = None
        self._controller: AllegroController | None = None
        self._monitor: LatencyMonitor | None = None
        self._hand_smoother: HandLandmarkSmoother | None = None
        self._angle_smoother: AngleSmoother | None = None
        self._pb: Any | None = None
        self._wrist: WristPoseMapper | None = None
        self._recorder: DemoRecorder | None = None
        self._pending_events: list[str] = []

    def _setup(self) -> None:
        cfg = self._cfg
        self._validate_config()

        self._tracker = HandTracker(
            max_num_hands=cfg.max_num_hands,
            min_detection_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
            model_asset_path=cfg.model_asset_path,
            model_asset_url=cfg.model_asset_url,
        )
        self._hand_smoother = HandLandmarkSmoother(
            alpha=cfg.landmark_smoothing_alpha,
            min_score=cfg.hand_min_score,
            hold_frames=cfg.hand_hold_frames,
        )
        self._capture = open_camera(
            cfg.camera_index, cfg.frame_width, cfg.frame_height
        )

        self._angle_smoother = AngleSmoother(
            alpha=cfg.angle_smoothing_alpha,
            deadband_rad=cfg.angle_deadband_rad,
            max_step_rad=cfg.angle_max_step_rad,
        )

        self._sim = self._create_sim_backend()

        if cfg.interactive_scene:
            self._wrist = WristPoseMapper(
                workspace_x=cfg.wrist_workspace_x,
                workspace_z=cfg.wrist_workspace_z,
                center=(0.0, cfg.wrist_center_y, cfg.wrist_center_z),
                depth_gain=cfg.wrist_depth_gain,
                depth_range=cfg.wrist_depth_range,
                ref_palm_size=cfg.wrist_ref_palm_size,
                chirality=cfg.wrist_hand,
                min_cutoff=cfg.wrist_min_cutoff,
                beta=cfg.wrist_beta,
                depth_min_cutoff=cfg.wrist_depth_min_cutoff,
                rotation_min_cutoff=cfg.wrist_rotation_min_cutoff,
                rotation_beta=cfg.wrist_rotation_beta,
            )

        self._controller = AllegroController(
            limits_path=cfg.limits_path,
            control_rate_hz=cfg.target_hz,
            urdf_path=cfg.urdf_path,
        )

        if cfg.log_latency:
            self._monitor = LatencyMonitor(window=cfg.latency_window)

        # Pin camera window to the left side of the screen.
        if cfg.show_camera:
            cv2.namedWindow(cfg.camera_window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(cfg.camera_window, cfg.display_width, cfg.display_height)
            cv2.moveWindow(cfg.camera_window, cfg.camera_window_x, cfg.camera_window_y)

    def _teardown(self) -> None:
        self._stop_recording()
        if self._tracker is not None:
            self._tracker.close()
        if self._capture is not None:
            self._capture.release()
        if self._sim is not None:
            self._sim.close()
        cv2.destroyAllWindows()

    def run(self) -> None:
        """Block until the user presses 'q', closes the PyBullet window, or Ctrl+C."""
        cfg = self._cfg
        period = 1.0 / cfg.target_hz
        previous_t = time.perf_counter() - period

        while True:
            t0 = time.perf_counter()
            loop_dt = t0 - previous_t
            previous_t = t0

            # Exit cleanly if the PyBullet GUI was closed by the user.
            if self._pb is not None and cfg.gui and not self._pb.isConnected():
                print("[teleop] PyBullet window closed - stopping.")
                break

            frame, hands, active_hand = self._read_smoothed_hands()
            flat, source_label = self._next_retargeted_command(hands)
            # Measured before smoothing, so letting go reacts quickly.
            fast_closure = retarget_closure(flat)
            flat = self._angle_smoother.update(flat)
            allegro_cmd = self._controller.retargeted_to_allegro(flat)

            # -- 4. Simulate -----------------------------------------
            substeps = self._substeps_for(loop_dt)
            closure = hand_closure(allegro_cmd)
            pose = None
            grasp_update = False
            task_status = None
            touching: list[str] = []
            try:
                self._sim.set_joint_angles(allegro_cmd)
                if self._wrist is not None:
                    pose = self._wrist.update(active_hand)
                    if pose is not None:
                        # Glide to the new target over this pass's physics
                        # steps instead of jumping and waiting (stop-go).
                        self._sim.set_wrist_pose(
                            pose.position, pose.quaternion, blend_steps=substeps,
                        )
                    # No hand in view (e.g. motion blur mid-swing) is not an
                    # open hand: keep holding until the hand is seen again.
                    if source_label == "hand":
                        self._sim.update_grasp(closure, fast_closure)
                        grasp_update = True
                for _ in range(substeps):
                    self._sim.step()
                if self._wrist is not None:
                    task_status = self._sim.update_task()
                    # Every tick, display or not: contact queries touch
                    # PyBullet's collision cache, and data/replay.py makes the
                    # same call so a replay follows the same physics.
                    touching = self._sim.touch_summary()
                if self._recorder is not None:
                    self._recorder.tick(
                        substeps=substeps, command=allegro_cmd,
                        wrist=None if pose is None else (pose.position, pose.quaternion),
                        closure=closure, fast_closure=fast_closure,
                        grasp_update=grasp_update, events=self._pending_events,
                        observation=self._sim.observe(), hand=active_hand,
                    )
                self._pending_events = []
            except self._pb.error:
                print("[teleop] Physics server disconnected - stopping.")
                break

            # -- 5. Display -----------------------------------------
            if cfg.show_camera and frame is not None:
                display = cv2.resize(
                    frame, (cfg.display_width, cfg.display_height)
                )
                # Scale connections to match the smaller display frame.
                display = draw_hands(display, hands, self._tracker.connections)
                if cfg.mirror_preview:
                    display = cv2.flip(display, 1)
                fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
                _draw_hud(
                    display,
                    fps,
                    active_hand,
                    source_label,
                    cfg.handedness_display,
                    held=getattr(self._sim, "held_object_names", []),
                    touching=touching,
                    interactive=self._wrist is not None,
                    task=task_status,
                    grip=getattr(self._sim, "grip_strength", None),
                    recording=self._recorder is not None,
                )
                cv2.imshow(cfg.camera_window, display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                self._handle_key(key, active_hand)

            # -- 6. Timing ------------------------------------------
            elapsed = time.perf_counter() - t0

            if self._monitor is not None:
                self._monitor.record(elapsed)
                if len(self._monitor._samples) == cfg.latency_window:
                    print(f"[teleop] {self._monitor}")

            sleep_for = period - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)
            elif elapsed > period * 3.0:
                print(
                    f"[teleop] severe overrun: {elapsed * 1000:.1f} ms "
                    f"(budget {period * 1000:.1f} ms)"
                )

    def __enter__(self) -> TeleopLoop:
        self._setup()
        return self

    def __exit__(self, *_: object) -> None:
        self._teardown()

    def _substeps_for(self, loop_dt: float) -> int:
        """Number of physics timesteps that cover ``loop_dt`` seconds."""
        timestep = float(getattr(self._sim, "timestep", _DEFAULT_TIMESTEP))
        return max(1, min(_MAX_SUBSTEPS, round(loop_dt / timestep)))

    def _handle_key(self, key: int, active_hand: object | None) -> None:
        if self._wrist is None:
            return
        if key == ord("r"):
            self._sim.reset_objects()
            self._pending_events.append("reset")
            print("[teleop] Scene reset.")
        elif key == ord("c") and active_hand is not None:
            self._wrist.calibrate(active_hand)
            print("[teleop] Depth calibrated: this distance is now the centre.")
        elif key == ord("t") and self._sim.task_name is not None:
            recording = self._recorder is not None
            # One demo per task layout: a new task starts a new file.
            self._stop_recording()
            name = self._sim.next_task()
            print(f"[teleop] Task: {name}")
            if recording:
                self._start_recording()
        elif key == ord("d"):
            if self._recorder is None:
                self._start_recording()
            else:
                self._stop_recording()

    def _start_recording(self) -> None:
        path = DemoRecorder.default_path(self._cfg.demo_dir, self._sim.task_name)
        self._recorder = DemoRecorder(path, self._sim.settings, self._sim.snapshot())
        self._pending_events = []
        print(f"[teleop] Recording demonstration -> {path}")

    def _stop_recording(self) -> None:
        if self._recorder is None:
            return
        status = self._sim.update_task() if self._wrist is not None else None
        self._recorder.close({"successes": status.successes if status else 0})
        print(f"[teleop] Saved {self._recorder.ticks} ticks -> {self._recorder.output_path}")
        self._recorder = None

    def _validate_config(self) -> None:
        if self._cfg.scene_mode not in ("tabletop", "floating"):
            raise ValueError(
                f"Unsupported scene_mode {self._cfg.scene_mode!r}; "
                "expected 'tabletop' or 'floating'."
            )
        if self._cfg.wrist_hand not in ("left", "right"):
            raise ValueError(
                f"Unsupported wrist_hand {self._cfg.wrist_hand!r}; "
                "expected 'left' or 'right'."
            )
        valid_handedness = {"mediapipe", "mirrored"}
        if self._cfg.handedness_display not in valid_handedness:
            raise ValueError(
                f"Unsupported handedness_display {self._cfg.handedness_display!r}; "
                f"expected one of {sorted(valid_handedness)}."
            )

    def _create_sim_backend(self) -> Any:
        cfg = self._cfg
        try:
            import pybullet as pb

            from simulation.sim_env import AllegroSimEnv
        except ImportError as exc:
            raise RuntimeError(
                "The previous-commit visualization uses PyBullet and the "
                "Allegro URDF. Install pybullet to run it."
            ) from exc
        self._pb = pb
        return AllegroSimEnv(
            urdf_path=cfg.urdf_path,
            gui=cfg.gui,
            gravity=cfg.gravity,
            scene=cfg.interactive_scene,
            scene_objects=tuple(cfg.scene_objects),
            grasp_release_drop_rad=cfg.grasp_release_drop_rad,
            grasp_close_rad=cfg.grasp_close_rad,
            grasp_release_rad=cfg.grasp_release_rad,
            scene_mode=cfg.scene_mode,
            task=cfg.task if cfg.scene_mode == "tabletop" else "free",
            grip_slip=cfg.grip_slip,
        )

    def _read_smoothed_hands(
        self,
    ) -> tuple[np.ndarray | None, list[object], object | None]:
        frame = read_frame(self._capture)
        if frame is None:
            print("Warning: empty frame, skipping.")
            return None, [], None
        detected = self._tracker.detect(frame)
        hands = self._hand_smoother.update(detected)
        active_hand = hands[0] if hands else None
        return frame, hands, active_hand

    def _next_retargeted_command(self, hands: list[object]) -> tuple[np.ndarray, str]:
        if hands:
            joint_angles_list = retarget_all(hands[:1])
            return joint_angles_list[0].as_flat_array(), "hand"
        # No hand detected: fall back to an open hand.
        return np.zeros(19, dtype=np.float32), "open"


# ---------------------------------------------------------------------------
# HUD helpers
# ---------------------------------------------------------------------------

def _draw_hud(
    frame: np.ndarray,
    fps: float,
    active_hand: object | None,
    source_label: str,
    handedness_display: str,
    held: list[str] | None = None,
    interactive: bool = False,
    touching: list[str] | None = None,
    task: object | None = None,
    grip: float | None = None,
    recording: bool = False,
) -> None:
    """Burn FPS, hand label, and control status onto the display frame."""
    h, w = frame.shape[:2]
    if task is not None:
        _draw_task(frame, task)
    if grip is not None:
        _draw_grip(frame, grip)
    if recording:
        cv2.circle(frame, (w // 2 - 30, 24), 7, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(frame, "REC", (w // 2 - 18, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2, cv2.LINE_AA)

    # FPS - top left
    cv2.putText(
        frame, f"FPS: {fps:.1f}",
        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 80), 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"CTRL: {source_label}",
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )

    if active_hand is not None:
        handedness = getattr(active_hand, "handedness", "Unknown")
        user_handedness = _display_handedness(handedness, handedness_display)
        if user_handedness == "Left":
            display_label = "LEFT HAND"
            colour = (0, 220, 255)
        elif user_handedness == "Right":
            display_label = "RIGHT HAND"
            colour = (255, 180, 0)
        else:
            display_label = "HAND DETECTED"
            colour = (200, 200, 200)

        (tw, _), _ = cv2.getTextSize(
            display_label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
        )
        cv2.putText(
            frame, display_label,
            (w - tw - 12, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2, cv2.LINE_AA,
        )

        cv2.putText(
            frame, "SIM: ACTIVE",
            (12, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 80), 2, cv2.LINE_AA,
        )
    else:
        cv2.putText(
            frame, "NO HAND DETECTED",
            (12, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 255), 2, cv2.LINE_AA,
        )

    if held:
        cv2.putText(
            frame, "HOLDING: " + ", ".join(held).upper(),
            (12, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 255, 255), 2, cv2.LINE_AA,
        )
    elif touching:
        # Shows which parts are on the fruit, so you can feel out the grasp:
        # a grab needs thumb + a finger, or palm + two fingers.
        cv2.putText(
            frame, "TOUCHING: " + " + ".join(touching),
            (12, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 200, 255), 2, cv2.LINE_AA,
        )

    # Key hints - bottom right
    hint = "Q quit R reset C calib T task D rec" if interactive else "Q to quit"
    (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(
        frame, hint,
        (w - hw - 12, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA,
    )


def _put_right(frame: np.ndarray, text: str, y: int, colour, scale: float = 0.55,
               thickness: int = 1) -> None:
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.putText(frame, text, (frame.shape[1] - tw - 12, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, colour, thickness, cv2.LINE_AA)


def _draw_task(frame: np.ndarray, task: object) -> None:
    """Task panel, top right: title, timer, successes, progress, banner."""
    if task.name != "free":
        _put_right(frame, task.title.upper(), 58, (255, 255, 255), 0.55, 2)
        best = f"  best {task.best_time:.1f}s" if task.best_time is not None else ""
        _put_right(frame, f"{task.elapsed:5.1f}s   done {task.successes}{best}", 82,
                   (0, 255, 200), 0.55, 1)
        if task.progress:
            _put_right(frame, task.progress, 104, (200, 220, 255), 0.5, 1)
    if task.message:
        h, w = frame.shape[:2]
        (tw, th), _ = cv2.getTextSize(task.message, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        x, y = (w - tw) // 2, h // 2
        cv2.rectangle(frame, (x - 10, y - th - 10), (x + tw + 10, y + 10), (0, 0, 0), -1)
        cv2.putText(frame, task.message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 120), 2, cv2.LINE_AA)
    elif task.name != "free":
        _put_right(frame, task.hint, frame.shape[0] - 36, (200, 200, 200), 0.45, 1)


def _draw_grip(frame: np.ndarray, grip: float) -> None:
    """Grip meter under the HOLDING line: green = firm, red = slipping."""
    x, y, bw, bh = 12, 100, 140, 12
    colour = (0, 200, 0) if grip > 0.99 else (0, 200, 255) if grip > 0.5 else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (90, 90, 90), 1)
    cv2.rectangle(frame, (x + 1, y + 1), (x + 1 + int((bw - 2) * grip), y + bh - 1),
                  colour, -1)
    label = "GRIP" if grip > 0.99 else "SLIPPING - squeeze!"
    cv2.putText(frame, label, (x + bw + 8, y + bh - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                colour, 1, cv2.LINE_AA)


def _display_handedness(handedness: str, mode: str) -> str:
    """Return the HUD handedness label.

    MediaPipe's handedness can be interpreted differently depending on whether
    the camera feed is mirrored. The default keeps MediaPipe's anatomical label.
    """
    if mode != "mirrored":
        return handedness
    if handedness == "Left":
        return "Right"
    if handedness == "Right":
        return "Left"
    return handedness