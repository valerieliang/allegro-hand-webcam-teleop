"""PyBullet simulation environment for the Allegro Hand right.

URDF joint structure (verified from joint info output):
  joint_0.0  .. joint_3.0  : finger 0 [spread, mcp, pip, dip]  lo=-0.47..1.61
  joint_4.0  .. joint_7.0  : finger 1 [spread, mcp, pip, dip]
  joint_8.0  .. joint_11.0 : finger 2 [spread, mcp, pip, dip]
  joint_12.0 .. joint_15.0 : thumb    [CMC, MCP_lat, MCP_flex, IP_flex]
  joint_12.0 lower limit = 0.263 (thumb CMC must be >= 0.263, never 0)

Motor control:
  Disable default velocity brake (VELOCITY_CONTROL, force=0) before arming
  position control. Use explicit positionGain/velocityGain, not just force.

  NOTE: in PyBullet POSITION_CONTROL, positionGain / velocityGain are NOT
  physical stiffness/damping in N*m/rad. They are dimensionless constraint
  gains (positionGain is roughly "fraction of the position error corrected
  per step", PyBullet's own default is 0.1). Values above ~1 make the motor
  constraint overshoot: the previous kp=10 / kd=5 made joints stall at about
  0.65 rad for a 1.0 rad command and made the spread joints jitter.
  Verified headless: kp in [0.3, 1.0], kd=1.0, force=10 tracks a 1.0 rad
  target to within 0.003 rad with zero jitter at 60 Hz control / 240 Hz physics.

Interactive scene (``scene=True``):
  The hand base moves with the user's wrist (``set_wrist_pose``).  It stays a
  fixed-base (kinematic) body that is re-posed every physics step, sliding
  toward the target at a capped speed.  A free-floating Allegro base held by
  a constraint was tried first: its tiny finger-link inertias make the
  floating-base solver blow up within ~15 steps, even with nothing in the
  scene.  Fingers are still motor-driven and push objects physically.  A
  floor, hovering fruit (objects.py) and grasp assist (grasp.py) are added.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pybullet as pb
import pybullet_data

_DEFAULT_URDF = Path("simulation/assets/allegro/allegro_hand_right.urdf")
_NUM_JOINTS = 16

SIM_WINDOW_X = 660
SIM_WINDOW_Y = 30

# Palm centre in the Allegro base link frame (from the palm collision AABB).
# This is the point that follows the user's palm centre.
_PALM_CENTER_LINK = np.array([-0.01, 0.0, -0.048])
# Speed caps for the kinematic base, so a tracking jump cannot teleport the
# hand through fruit (or launch it across the room).
_BASE_MAX_SPEED = 3.0         # m/s  (fast hand motion is ~2 m/s)
_BASE_MAX_TURN_RATE = 12.0    # rad/s
# Hand start pose for the scene: palm centre here, palm facing forward (+Y).
_SCENE_START_POS = (0.0, 0.0, 0.28)

# Dimensionless PyBullet motor gains (see module docstring). Do not raise kp
# above ~1.0; it makes the motor constraint unstable.
_KP = 0.3
_KD = 1.0
_MAX_FORCE = 10.0

# Thumb CMC (joint 12) lower limit is 0.263 -- it can never reach 0.
_THUMB_CMC_NEUTRAL = 0.263

# Neutral pose: fingers open, thumb naturally opposed.
# Spread joints (0, 4, 8) at 0; flexion joints at 0; thumb CMC at 0.263.
_NEUTRAL_POSE = np.array([
    0.0, 0.0, 0.0, 0.0,   # finger 0: spread=0, mcp=0, pip=0, dip=0
    0.0, 0.0, 0.0, 0.0,   # finger 1
    0.0, 0.0, 0.0, 0.0,   # finger 2
    _THUMB_CMC_NEUTRAL, 0.0, 0.0, 0.0,  # thumb: CMC=0.263, lat=0, mcp=0, ip=0
], dtype=np.float64)


class AllegroSimEnv:
    """Minimal PyBullet wrapper for the Allegro Hand right."""

    def __init__(
        self,
        urdf_path: str | Path = _DEFAULT_URDF,
        gui: bool = True,
        timestep: float = 1.0 / 240.0,
        gravity: float = 0.0,
        scene: bool = False,
        grasp_close_rad: float = 0.35,
        grasp_release_rad: float = 0.22,
        scene_objects: tuple[str, ...] | list[str] = ("apple",),
    ) -> None:
        self._urdf_path = Path(urdf_path).resolve()
        self._timestep = timestep
        self._gui = gui
        self._scene = scene
        self._base_target: tuple[np.ndarray, np.ndarray] | None = None
        self.objects = None
        self.grasp = None

        mode = pb.GUI if gui else pb.DIRECT
        self._client = pb.connect(mode)

        pb.setAdditionalSearchPath(pybullet_data.getDataPath())
        pb.setGravity(0, 0, -gravity)
        pb.setTimeStep(timestep)

        if gui:
            # Hide the build-up of the scene, then show it all at once.
            pb.configureDebugVisualizer(pb.COV_ENABLE_RENDERING, 0)

        self._hand_id = self._load_hand()
        self._joint_indices = self._collect_revolute_joints()
        self._init_controllers()

        if scene:
            from simulation.grasp import GraspAssist
            from simulation.objects import FloatingObjects, load_floor

            load_floor()
            self.objects = FloatingObjects(names=tuple(scene_objects), gravity=gravity)
            self.grasp = GraspAssist(
                self._hand_id, self.objects,
                close_threshold=grasp_close_rad,
                release_threshold=grasp_release_rad,
            )

        if gui:
            self._configure_gui()
            pb.configureDebugVisualizer(pb.COV_ENABLE_RENDERING, 1)

    def set_joint_angles(self, angles: np.ndarray) -> None:
        """Drive all 16 revolute joints to the given angles (radians).

        Joint order matches URDF enumeration:
          0-3  = finger 0 [spread, mcp, pip, dip]
          4-7  = finger 1
          8-11 = finger 2
          12-15 = thumb [CMC, MCP_lat, MCP_flex, IP_flex]
        """
        if len(angles) != _NUM_JOINTS:
            raise ValueError(f"Expected {_NUM_JOINTS} joint angles, got {len(angles)}.")
        for allegro_idx, joint_idx in enumerate(self._joint_indices):
            pb.setJointMotorControl2(
                self._hand_id, joint_idx,
                pb.POSITION_CONTROL,
                targetPosition=float(angles[allegro_idx]),
                positionGain=_KP,
                velocityGain=_KD,
                force=_MAX_FORCE,
            )

    @property
    def timestep(self) -> float:
        """Physics timestep in seconds."""
        return self._timestep

    @property
    def hand_id(self) -> int:
        return self._hand_id

    def set_wrist_pose(self, position: np.ndarray, quaternion: np.ndarray) -> None:
        """Move the palm centre to ``position`` with base orientation
        ``quaternion`` (x, y, z, w).  Only available with ``scene=True``."""
        if not self._scene:
            raise RuntimeError("set_wrist_pose needs AllegroSimEnv(scene=True).")
        q = np.asarray(quaternion, dtype=np.float64)
        self._base_target = (np.asarray(position, dtype=np.float64), q / np.linalg.norm(q))

    def palm_position(self) -> np.ndarray:
        """World position of the palm centre."""
        pos, orn = pb.getBasePositionAndOrientation(self._hand_id)
        world, _ = pb.multiplyTransforms(pos, orn, self._palm_offset_com(), (0, 0, 0, 1))
        return np.asarray(world)

    def update_grasp(self, closure: float) -> None:
        """Run grasp assist for this control tick (no-op without a scene)."""
        if self.grasp is not None:
            self.grasp.update(closure)

    def reset_objects(self) -> None:
        """Drop whatever is held and send all fruit back to its start spot."""
        if self.grasp is not None:
            self.grasp.release_all()
        if self.objects is not None:
            self.objects.reset()

    @property
    def held_object_names(self) -> list[str]:
        return self.grasp.held_names if self.grasp is not None else []

    def touch_summary(self) -> list[str]:
        """Hand parts touching any free object, e.g. ['palm', 'thumb']."""
        if self.grasp is None:
            return []
        return self.grasp.touching_free_objects()

    def step(self) -> None:
        if self._base_target is not None:
            self._move_base_toward_target()
        if self.objects is not None:
            self.objects.apply_forces(self._timestep)
        pb.stepSimulation()

    def get_joint_angles(self) -> np.ndarray:
        states = pb.getJointStates(self._hand_id, self._joint_indices)
        return np.array([s[0] for s in states], dtype=np.float32)

    def reset(self) -> None:
        for i, joint_idx in enumerate(self._joint_indices):
            pb.resetJointState(self._hand_id, joint_idx, _NEUTRAL_POSE[i])
        self._arm_position_controllers(_NEUTRAL_POSE)

    def close(self) -> None:
        if pb.isConnected(self._client):
            pb.disconnect(self._client)

    def __enter__(self) -> AllegroSimEnv:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _load_hand(self) -> int:
        pb.setAdditionalSearchPath(str(self._urdf_path.parent))
        if not self._scene:
            return pb.loadURDF(
                str(self._urdf_path),
                basePosition=[0.0, 0.0, 0.2],
                baseOrientation=pb.getQuaternionFromEuler([0.0, 0.0, 0.0]),
                useFixedBase=True,
                # self-collision disabled: causes inter-finger impulses that corrupt joint control
            )
        # Palm faces forward (+Y), fingers up: base +X (palm normal) -> +Y.
        orn = pb.getQuaternionFromEuler([0.0, 0.0, np.pi / 2])
        rot = np.asarray(pb.getMatrixFromQuaternion(orn)).reshape(3, 3)
        start = np.asarray(_SCENE_START_POS) - rot @ _PALM_CENTER_LINK
        hand = pb.loadURDF(str(self._urdf_path), basePosition=start.tolist(),
                           baseOrientation=orn, useFixedBase=True)
        for link in range(-1, pb.getNumJoints(hand)):
            pb.changeDynamics(hand, link, lateralFriction=1.5)
        return hand

    def _palm_offset_com(self) -> tuple[float, float, float]:
        """Palm centre expressed in the base's centre-of-mass frame."""
        com_local = np.asarray(pb.getDynamicsInfo(self._hand_id, -1)[3])
        return tuple((_PALM_CENTER_LINK - com_local).tolist())

    def _move_base_toward_target(self) -> None:
        """Slide the kinematic base one physics step toward the wrist target."""
        target_palm, target_q = self._base_target
        _, q = pb.getBasePositionAndOrientation(self._hand_id)
        q = np.asarray(q)
        palm = self.palm_position()

        # Translate the palm, capped at _BASE_MAX_SPEED.
        delta = target_palm - palm
        max_step = _BASE_MAX_SPEED * self._timestep
        dist = float(np.linalg.norm(delta))
        if dist > max_step:
            delta *= max_step / dist
        new_palm = palm + delta

        # Rotate, capped at _BASE_MAX_TURN_RATE (shortest path).
        if float(np.dot(q, target_q)) < 0.0:
            target_q = -target_q
        angle = 2.0 * np.arccos(min(1.0, abs(float(np.dot(q, target_q)))))
        max_turn = _BASE_MAX_TURN_RATE * self._timestep
        t = 1.0 if angle <= max_turn else max_turn / angle
        new_q = _slerp(q, target_q, t)

        # Place the base so that the palm centre lands on new_palm.
        rot = np.asarray(pb.getMatrixFromQuaternion(new_q.tolist())).reshape(3, 3)
        new_com = new_palm - rot @ np.asarray(self._palm_offset_com())
        pb.resetBasePositionAndOrientation(self._hand_id, new_com.tolist(), new_q.tolist())

    def _collect_revolute_joints(self) -> list[int]:
        revolute: list[int] = []
        for i in range(pb.getNumJoints(self._hand_id)):
            info = pb.getJointInfo(self._hand_id, i)
            if info[2] == pb.JOINT_REVOLUTE:
                revolute.append(i)
        if len(revolute) != _NUM_JOINTS:
            raise RuntimeError(
                f"Expected {_NUM_JOINTS} revolute joints, found {len(revolute)}."
            )
        return revolute

    def _init_controllers(self) -> None:
        """Snap to neutral, disable velocity brakes, arm PD controllers."""
        for i, joint_idx in enumerate(self._joint_indices):
            pb.resetJointState(self._hand_id, joint_idx, _NEUTRAL_POSE[i])
        for joint_idx in self._joint_indices:
            pb.setJointMotorControl2(
                self._hand_id, joint_idx,
                pb.VELOCITY_CONTROL, force=0.0,
            )
        self._arm_position_controllers(_NEUTRAL_POSE)

    def _arm_position_controllers(self, targets: np.ndarray) -> None:
        for i, joint_idx in enumerate(self._joint_indices):
            pb.setJointMotorControl2(
                self._hand_id, joint_idx,
                pb.POSITION_CONTROL,
                targetPosition=float(targets[i]),
                positionGain=_KP,
                velocityGain=_KD,
                force=_MAX_FORCE,
            )

    def _configure_gui(self) -> None:
        if self._scene:
            # Over-the-shoulder view from behind the hand (-Y), looking
            # forward: the robot hand reads as your own hand reaching in.
            # Slightly from above and to the thumb side, so the fruit and the
            # thumb wrapping it stay visible instead of hidden behind the palm.
            pb.resetDebugVisualizerCamera(
                cameraDistance=0.7, cameraYaw=-25, cameraPitch=-30,
                cameraTargetPosition=[0.0, 0.15, 0.3],
            )
        else:
            pb.resetDebugVisualizerCamera(
                cameraDistance=0.4, cameraYaw=35, cameraPitch=-20,
                cameraTargetPosition=[0.0, 0.0, 0.2],
            )
        pb.configureDebugVisualizer(pb.COV_ENABLE_MOUSE_PICKING, 0)
        pb.configureDebugVisualizer(pb.COV_ENABLE_GUI, 0)
        if sys.platform == "win32":
            threading.Thread(target=_move_window_windows, daemon=True).start()


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    dot = float(np.clip(np.dot(q0, q1), -1.0, 1.0))
    if dot > 0.9995:
        out = q0 + t * (q1 - q0)
    else:
        theta = np.arccos(dot)
        out = (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)
    return out / np.linalg.norm(out)


def _move_window_windows() -> None:
    """Best-effort: move the PyBullet GUI window next to the camera window.

    Windows only. On macOS / Linux there is no ctypes.windll, and the old
    unguarded version raised an AttributeError traceback in a background
    thread on every launch.
    """
    import ctypes

    time.sleep(1.5)
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(
            None,
            "Bullet Physics ExampleBrowser using OpenGL3+ [btgl] Release build",
        )
        if not hwnd:
            hwnd = user32.FindWindowW(None, "OpenGL 3+")
        if hwnd:
            user32.SetWindowPos(
                hwnd, None, SIM_WINDOW_X, SIM_WINDOW_Y, 0, 0, 0x0001 | 0x0004,
            )
    except (AttributeError, OSError):
        pass
