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

  ``scene_mode="tabletop"`` puts a table under real gravity instead: fruit
  rests on it, and a ``task`` (tasks.py) lays out the round -- a bowl,
  colour baskets, blocks to stack, or jointed mechanisms (mechanisms.py).
  Gravity applies to the whole world; the hand base is kinematic and its
  finger motors hold their pose under it (verified: same 0.01 rad tracking
  as zero-g).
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
# Tabletop reach marker: a shadow on the table under the point in front of
# the palm where the hand closes on things (palm centre + this far along the
# palm normal).  Depth is the hardest thing to judge on screen; the shadow
# shows where on the table you will grab.  It turns green when the hand is
# low enough to close on fruit lying there.
_GRAB_POINT_AHEAD = 0.05
_MARKER_GRAB_HEIGHT = 0.12       # m above the table
_MARKER_FAR = (0.0, 0.0, -5.0)   # parked out of sight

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
        grasp_release_drop_rad: float = 0.3,
        scene_mode: str = "floating",
        task: str = "free",
        grip_slip: bool = True,
    ) -> None:
        if scene_mode not in ("floating", "tabletop"):
            raise ValueError(f"Unknown scene_mode {scene_mode!r}; use 'floating' or 'tabletop'.")
        if scene_mode == "floating" and task != "free":
            raise ValueError("Tasks need scene_mode='tabletop'.")
        if scene_mode == "tabletop" and gravity <= 0.0:
            gravity = 9.81          # a table without gravity is just more floating
        self._urdf_path = Path(urdf_path).resolve()
        # Constructor settings, so a recorded demo can rebuild the same scene.
        self.settings = {
            "timestep": timestep, "gravity": gravity, "scene": scene,
            "scene_mode": scene_mode, "task": task, "scene_objects": list(scene_objects),
            "grasp_close_rad": grasp_close_rad, "grasp_release_rad": grasp_release_rad,
            "grasp_release_drop_rad": grasp_release_drop_rad, "grip_slip": grip_slip,
        }
        self._timestep = timestep
        self._gui = gui
        self._scene = scene
        self._base_target: tuple[np.ndarray, np.ndarray] | None = None
        self._blend_remaining = 1
        self.objects = None
        self.grasp = None
        self.mechanisms = None
        self.containers: list = []
        self.runner = None
        self.scene_mode = scene_mode
        self.surface_z = 0.0
        self.sim_time = 0.0
        self._gravity = gravity
        self._scene_objects = tuple(scene_objects)
        self._props: list[int] = []
        self._marker: int | None = None
        self._marker_low = False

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
            if scene_mode == "tabletop":
                from simulation.props import TABLE_TOP_Z, load_table

                self.surface_z = TABLE_TOP_Z
                load_table(TABLE_TOP_Z)
                self._marker = pb.createMultiBody(0.0, -1, pb.createVisualShape(
                    pb.GEOM_CYLINDER, radius=0.03, length=0.001,
                    rgbaColor=[0.05, 0.05, 0.05, 0.45]), basePosition=_MARKER_FAR)
                self._build_task(task)
            else:
                self.objects = FloatingObjects(names=tuple(scene_objects), gravity=gravity)
            self.grasp = GraspAssist(
                self._hand_id, self.objects, joint_reader=self.get_joint_angles,
                close_threshold=grasp_close_rad,
                release_threshold=grasp_release_rad,
                release_drop=grasp_release_drop_rad,
                mechanisms=self.mechanisms,
                palm_reader=self.palm_position,
                gravity=gravity,
                slip=grip_slip,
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
        if self.grasp is not None:
            # While holding, fingers stop on the fruit's surface.
            angles = self.grasp.limit_command(angles)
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

    def set_wrist_pose(
        self, position: np.ndarray, quaternion: np.ndarray, blend_steps: int = 1,
    ) -> None:
        """Move the palm centre to ``position`` with base orientation
        ``quaternion`` (x, y, z, w).  Only available with ``scene=True``.

        ``blend_steps``: spread the move evenly over this many physics steps.
        Wrist targets arrive at webcam rate (~30 Hz) but physics runs at
        240 Hz; jumping to each target in one step and then waiting made the
        hand (and anything it held) move stop-go.  Pass the number of physics
        steps until the next target for smooth, constant-velocity motion.
        """
        if not self._scene:
            raise RuntimeError("set_wrist_pose needs AllegroSimEnv(scene=True).")
        q = np.asarray(quaternion, dtype=np.float64)
        self._base_target = (np.asarray(position, dtype=np.float64), q / np.linalg.norm(q))
        self._blend_remaining = max(1, int(blend_steps))

    def palm_position(self) -> np.ndarray:
        """World position of the palm centre."""
        pos, orn = pb.getBasePositionAndOrientation(self._hand_id)
        world, _ = pb.multiplyTransforms(pos, orn, self._palm_offset_com(), (0, 0, 0, 1))
        return np.asarray(world)

    def update_grasp(self, closure: float, fast_closure: float | None = None) -> None:
        """Run grasp assist for this control tick (no-op without a scene)."""
        if self.grasp is not None:
            self.grasp.update(closure, fast_closure)

    def reset_objects(self) -> None:
        """Drop whatever is held, send everything back to its start spot and
        (with a task) start a new round."""
        if self.grasp is not None:
            self.grasp.release_all()
            self.grasp.clear_ghosts()
        if self.objects is not None:
            self.objects.reset()
        if self.mechanisms is not None:
            self.mechanisms.reset()
        if self.runner is not None:
            self.runner.start_round(self.sim_time)

    # -- tasks -------------------------------------------------------------

    @property
    def task_name(self) -> str | None:
        return self.runner.task.name if self.runner is not None else None

    def set_task(self, name: str) -> None:
        """Clear the table and lay out task ``name`` (tabletop only)."""
        if self.scene_mode != "tabletop":
            raise RuntimeError("Tasks need scene_mode='tabletop'.")
        self.grasp.release_all()
        self._build_task(name)
        self.grasp.set_scene(self.objects, self.mechanisms)

    def next_task(self) -> str:
        from simulation.tasks import TASK_NAMES

        names = list(TASK_NAMES)
        self.set_task(names[(names.index(self.task_name) + 1) % len(names)])
        return self.task_name

    def update_task(self):
        """Check the goal once per control tick; returns a ``TaskStatus``
        (or None without a task)."""
        if self._marker is not None:
            # Once per control tick: a ray every physics step was ~20x slower.
            self._update_marker()
        if self.runner is None:
            return None
        for name, speed in self.objects.landings:
            if speed < 0.45:
                self.runner.flash(f"Gentle! ({name})", self.sim_time, 1.0)
            elif speed > 0.9:
                self.runner.flash(f"Dropped the {name}", self.sim_time, 1.0)
        self.objects.landings.clear()
        if self.runner.update(self, self.sim_time):
            self.reset_objects()
        return self.runner.status(self.sim_time)

    @property
    def grip_strength(self) -> float | None:
        return self.grasp.grip_strength if self.grasp is not None else None

    def _build_task(self, name: str) -> None:
        from simulation.mechanisms import Mechanisms
        from simulation.objects import FloatingObjects
        from simulation.props import make_basket, make_bowl
        from simulation.tasks import TASKS, TaskRunner

        if name not in TASKS:
            raise ValueError(f"Unknown task {name!r}; choose from {list(TASKS)}.")
        if self.objects is not None:
            self.objects.remove()
        if self.mechanisms is not None:
            self.mechanisms.remove()
        for body in self._props:
            pb.removeBody(body)
        self._props.clear()
        layout = TASKS[name].layout(self._scene_objects)
        self.objects = FloatingObjects(
            names=layout.objects, gravity=self._gravity, mode="tabletop",
            homes=layout.homes, surface_z=self.surface_z,
        )
        self.containers = [make_bowl(xy, self.surface_z, colour) for colour, xy in layout.bowls]
        self.containers += [make_basket(xy, colour, self.surface_z)
                            for colour, xy in layout.baskets]
        self._props = [c.body_id for c in self.containers]
        self.mechanisms = (Mechanisms(layout.mechanisms, self.surface_z)
                           if layout.mechanisms else None)
        self.runner = TaskRunner(name)
        self.runner.start_round(self.sim_time)
        self.settings["task"] = name

    # -- snapshot / observation (demo recording and replay) ---------------

    def observe(self) -> dict:
        """Compact per-tick observation of the robot and the scene."""
        _, orn = pb.getBasePositionAndOrientation(self._hand_id)
        out = {
            "palm": self.palm_position().tolist(),
            "hand_quat": list(orn),
            "joints": self.get_joint_angles().astype(float).tolist(),
            "held": self.held_object_names,
        }
        if self.objects is not None:
            out["objects"] = {
                o.name: [*pb.getBasePositionAndOrientation(o.body_id)[0],
                         *pb.getBasePositionAndOrientation(o.body_id)[1]]
                for o in self.objects.objects
            }
        if self.mechanisms is not None:
            out["mechanisms"] = {m.name: m.position() for m in self.mechanisms.items}
        return out

    def snapshot(self) -> dict:
        """Full restorable state, for the start of a recorded demo."""
        pos, orn = pb.getBasePositionAndOrientation(self._hand_id)
        state: dict = {
            "sim_time": self.sim_time,
            "hand": {
                "base": [list(pos), list(orn)],
                "joints": [list(s[:2]) for s in pb.getJointStates(self._hand_id,
                                                                    self._joint_indices)],
                "target": (None if self._base_target is None else
                           [self._base_target[0].tolist(), self._base_target[1].tolist()]),
            },
        }
        if self.objects is not None:
            state["objects"] = {
                o.name: {
                    "pose": [list(p) for p in pb.getBasePositionAndOrientation(o.body_id)],
                    "vel": [list(v) for v in pb.getBaseVelocity(o.body_id)],
                    "anchor": None if o.anchor is None else o.anchor.tolist(),
                    "falling": o.falling,
                }
                for o in self.objects.objects
            }
            state["objects_time"] = self.objects._time
        if self.mechanisms is not None:
            state["mechanisms"] = {
                m.name: {"q": list(pb.getJointState(m.body_id, m.joint)[:2]),
                         "done": m.done, "pressed": m.pressed, "presses": m.presses}
                for m in self.mechanisms.items
            }
        if self.grasp is not None:
            state["grasp"] = self.grasp.state()
        if self.runner is not None:
            state["task"] = self.runner.state()
        return state

    def restore(self, state: dict) -> None:
        """Inverse of ``snapshot`` (the scene must have the same task)."""
        task = state.get("task")
        if task is not None and task["task"] != self.task_name:
            self.set_task(task["task"])
        self.sim_time = state["sim_time"]
        base_pos, base_orn = state["hand"]["base"]
        pb.resetBasePositionAndOrientation(self._hand_id, base_pos, base_orn)
        for joint_idx, (q, v) in zip(self._joint_indices, state["hand"]["joints"]):
            pb.resetJointState(self._hand_id, joint_idx, q, v)
        target = state["hand"]["target"]
        self._base_target = None if target is None else (np.asarray(target[0]),
                                                         np.asarray(target[1]))
        self._blend_remaining = 1
        if self.objects is not None:
            for name, o in state.get("objects", {}).items():
                obj = self.objects.by_name(name)
                if obj is None:
                    continue
                pb.resetBasePositionAndOrientation(obj.body_id, *o["pose"])
                pb.resetBaseVelocity(obj.body_id, *o["vel"])
                obj.anchor = None if o["anchor"] is None else np.asarray(o["anchor"])
                obj.falling = o["falling"]
                obj.held = False
            self.objects._time = state.get("objects_time", 0.0)
        if self.mechanisms is not None:
            for name, m in state.get("mechanisms", {}).items():
                mech = self.mechanisms.by_name(name)
                if mech is None:
                    continue
                pb.resetJointState(mech.body_id, mech.joint, *m["q"])
                mech.done, mech.pressed, mech.presses = m["done"], m["pressed"], m["presses"]
        if self.grasp is not None and "grasp" in state:
            self.grasp.load_state(state["grasp"])
        if self.runner is not None and task is not None:
            self.runner.load_state(task)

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
        if self.grasp is not None:
            self.grasp.follow(self._timestep)
        if self.objects is not None:
            self.objects.apply_forces(self._timestep)
        if self.mechanisms is not None:
            self.mechanisms.apply(self.grasp.held_mechanism_bodies)
        pb.stepSimulation()
        self.sim_time += self._timestep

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

    def grab_point(self) -> np.ndarray:
        """Point just in front of the palm where the fingers close."""
        _, orn = pb.getBasePositionAndOrientation(self._hand_id)
        normal = np.asarray(pb.getMatrixFromQuaternion(orn)).reshape(3, 3)[:, 0]
        return self.palm_position() + _GRAB_POINT_AHEAD * normal

    def _update_marker(self) -> None:
        from simulation.props import TABLE_X_HALF, TABLE_Y_MAX, TABLE_Y_MIN

        p = self.grab_point()
        over = abs(p[0]) < TABLE_X_HALF and TABLE_Y_MIN < p[1] < TABLE_Y_MAX
        if not over or p[2] < self.surface_z:
            pb.resetBasePositionAndOrientation(self._marker, _MARKER_FAR, (0, 0, 0, 1))
            return
        z = self._surface_below(p)
        pb.resetBasePositionAndOrientation(self._marker, (p[0], p[1], z + 0.0012), (0, 0, 0, 1))
        low = p[2] - z < _MARKER_GRAB_HEIGHT
        if low != self._marker_low:
            self._marker_low = low
            rgba = [0.1, 0.75, 0.2, 0.6] if low else [0.05, 0.05, 0.05, 0.45]
            pb.changeVisualShape(self._marker, -1, rgbaColor=rgba)

    def _surface_below(self, p: np.ndarray) -> float:
        """Height of the first thing under ``p`` that is not the hand or held:
        the table, a basket floor, the top of a fruit.  (Rays do not touch
        contacts, and replay runs the same steps, so this keeps replays exact.)"""
        skip = {self._hand_id} | {o.body_id for o in self.objects.objects if o.held}
        start = np.array(p, dtype=np.float64)
        for _ in range(4):
            hit = pb.rayTest(start.tolist(), [p[0], p[1], self.surface_z - 0.01])[0]
            if hit[0] < 0:
                break
            if hit[0] not in skip:
                return max(float(hit[3][2]), self.surface_z)
            start = np.array([p[0], p[1], hit[3][2] - 1e-4])
        return self.surface_z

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

        # Cover an equal share of the remaining move each step (see
        # set_wrist_pose), capped at _BASE_MAX_SPEED.
        share = 1.0 / self._blend_remaining
        self._blend_remaining = max(1, self._blend_remaining - 1)
        delta = (target_palm - palm) * share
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
        step_angle = angle * share
        t = share if step_angle <= max_turn else max_turn / angle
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
        if self._scene and self.scene_mode == "tabletop":
            # Higher over-the-shoulder view, so the bowl, baskets and lever
            # behind the hand stay visible.
            pb.resetDebugVisualizerCamera(
                cameraDistance=0.75, cameraYaw=-15, cameraPitch=-48,
                cameraTargetPosition=[0.0, 0.2, 0.22],
            )
        elif self._scene:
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
