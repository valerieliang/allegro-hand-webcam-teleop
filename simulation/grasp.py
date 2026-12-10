"""Grasp assist: pick fruit up, carry it in the Allegro hand, let go.

Pure friction grasps are fragile in PyBullet (objects squirt out of a closing
hand, and webcam-tracked fingers are never perfectly steady), so this uses the
usual teleop-sim trick:

  * GRAB when the hand is closing (mean finger flexion above
    ``close_threshold``) AND the object is held the way a real hand holds
    things: a PINCH (thumb opposing at least one finger) or a POWER GRASP
    (palm plus at least two fingers wrapped round it).  Brushing it with
    fingertips, or squashing it with a fist from one side, does not count.
    Contacts are remembered for ``_TOUCH_MEMORY`` control ticks: on a table a
    closing finger nudges the fruit, so thumb and finger often touch it a few
    frames apart rather than at the same instant.  The object must still be
    touching the hand when the grab happens.
  * HOLD: every physics step the object is placed at its grab-time pose
    relative to the palm, and hand-object collisions are off while held.
    The fingers are capped at the pose they had when they closed on it, so
    squeezing harder does not push them through the fruit.  (A soft
    constraint was tried first: fingers squeezing against it made the fruit
    slide ~19 cm around inside the hand while carried.)
  * SLIP when the grip is loose.  The closure at the moment of the grab is
    the "just touching" pose.  Squeeze tighter than that and the hold is
    firm; relax below it and the object starts to slide down out of the hand
    (under gravity) and roll about the palm normal, faster the looser you
    hold it.  Squeeze again and it stops where it is.  Once it has slid
    ``_SLIP_DROP`` it falls out.  ``grip_strength`` (1 firm .. 0 slipping
    freely) drives the HUD grip meter.
  * RELEASE when the fingers open by ``release_drop`` from the tightest grip
    since the grab AND below the grab pose, measured on the fast
    (unsmoothed) finger signal, or when the hand is plainly open (flexion
    below ``release_threshold``).

Mechanism handles (``mechanisms.py``) are grabbed the same way, but instead
of being carried they are dragged along their joint: see
``Mechanism.target_for``.

On release the hand turns "ghost" for that object until they separate, so the
opening fingers do not bat it away.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pybullet as pb

from simulation.objects import FloatingObject, FloatingObjects
from simulation.robot_controller import FLEX_JOINTS

# A hand part counts as touching within this gap.  Webcam-driven fingers are
# never perfectly placed and the solver keeps contacts slightly apart, so
# exact contact alone makes grabs feel random.
_TOUCH_MARGIN = 0.008     # m
_TOUCH_MEMORY = 8         # control ticks (~0.13 s at 60 Hz) a contact counts for
# How much further than the grab pose fingers may close while holding (rad):
# enough to look like a firm squeeze, not enough to sink into the fruit.
_SQUEEZE_MARGIN = 0.06

# Slip model, in rad of mean finger flexion relative to the grab pose.
_SLIP_FIRM = 0.0          # at or above the grab pose: no slip
_SLIP_SPAN = 0.15         # this far below it: slipping at full speed
_SLIP_SPEED = 0.12        # m/s down out of the hand at full slip
_SLIP_SPIN = 2.5          # rad/s roll about the palm normal at full slip
_SLIP_DROP = 0.05         # m slid before it falls out
# Release needs the fingers to open at least this far below the grab pose
# too, so slowly loosening a hard squeeze gives a slip, not a sudden drop.
_RELEASE_BELOW_GRAB = 0.1


@dataclass
class _Held:
    rel_pos: tuple
    rel_orn: tuple
    grip: np.ndarray                                  # joint angles at grab
    last_pos: np.ndarray | None = None
    slipped: float = 0.0                              # metres slid so far


@dataclass
class _HeldMech:
    mech: object                                      # mechanisms.Mechanism
    q0: float
    palm0: np.ndarray
    orn0: np.ndarray
    grip: np.ndarray = field(default_factory=lambda: np.zeros(16))


def _link_groups(hand_id: int) -> dict[int, str]:
    """Map link index -> 'palm' / 'index' / 'middle' / 'ring' / 'thumb'."""
    groups = {-1: "palm"}
    for i in range(pb.getNumJoints(hand_id)):
        name = pb.getJointInfo(hand_id, i)[12].decode()      # e.g. link_13.0
        try:
            joint_no = int(float(name.removeprefix("link_").removesuffix("_tip")))
        except ValueError:
            continue
        groups[i] = ("index", "middle", "ring", "thumb")[min(joint_no // 4, 3)]
    return groups


_FINGERS = frozenset({"index", "middle", "ring"})


def is_grasp(groups: set[str]) -> bool:
    """Pinch (thumb + finger) or power grasp (palm + two fingers)."""
    fingers = len(groups & _FINGERS)
    return ("thumb" in groups and fingers >= 1) or ("palm" in groups and fingers >= 2)


def _quat_axis_angle(axis: np.ndarray, angle: float) -> tuple:
    s = np.sin(angle / 2.0)
    return (float(axis[0] * s), float(axis[1] * s), float(axis[2] * s), float(np.cos(angle / 2.0)))


class GraspAssist:
    """Attach, carry, slip and release objects; drag mechanism handles."""

    def __init__(
        self,
        hand_id: int,
        objects: FloatingObjects,
        joint_reader: Callable[[], np.ndarray],
        close_threshold: float = 0.35,
        release_threshold: float = 0.22,
        release_drop: float = 0.3,
        mechanisms=None,
        palm_reader: Callable[[], np.ndarray] | None = None,
        gravity: float = 0.0,
        slip: bool = True,
    ) -> None:
        if release_threshold >= close_threshold:
            raise ValueError("release_threshold must be below close_threshold.")
        self._hand = hand_id
        self._objects = objects
        self._mechs = mechanisms
        self._read_joints = joint_reader
        self._read_palm = palm_reader
        self._close = close_threshold
        self._release = release_threshold
        self._release_drop = release_drop
        self._gravity = gravity
        self._slip_enabled = slip
        self._peak_grip = 0.0     # tightest fast closure since the grab
        self._grab_closure: float | None = None
        self._looseness = 0.0
        self._groups = _link_groups(hand_id)
        self._held: dict[int, _Held] = {}
        self._held_mechs: dict[int, _HeldMech] = {}
        self._ghosts: set[int] = set()    # just released, not yet separated
        self._mech_ghosts: set[int] = set()
        self._recent: dict[tuple[int, int | None], deque] = {}
        self.slip_drops = 0               # objects that slid right out

    # -- scene ---------------------------------------------------------

    def set_scene(self, objects: FloatingObjects, mechanisms=None) -> None:
        """Swap in new objects / mechanisms (after the old ones were removed)."""
        self._held.clear()
        self._held_mechs.clear()
        self._ghosts.clear()
        self._mech_ghosts.clear()
        self._recent.clear()
        self._objects = objects
        self._mechs = mechanisms
        self._grab_closure = None
        self._looseness = 0.0

    # -- queries -------------------------------------------------------

    @property
    def held_names(self) -> list[str]:
        names = []
        for body in self._held:
            obj = self._objects.by_body(body)
            if obj is not None:
                names.append(obj.name)
        names += [h.mech.name for h in self._held_mechs.values()]
        return names

    @property
    def held_mechanism_bodies(self) -> set[int]:
        return set(self._held_mechs)

    @property
    def holding(self) -> bool:
        return bool(self._held or self._held_mechs)

    @property
    def grip_strength(self) -> float | None:
        """1 = firm, 0 = slipping as fast as it can; None when holding nothing."""
        if not self._held:
            return None
        return 1.0 - self._looseness

    def touching_groups(self, body_id: int, link: int | None = None) -> set[str]:
        """Which parts of the hand currently touch ``body_id`` (or one link)."""
        if link is None:
            near = pb.getClosestPoints(self._hand, body_id, _TOUCH_MARGIN)
        else:
            near = pb.getClosestPoints(self._hand, body_id, _TOUCH_MARGIN, linkIndexB=link)
        return {self._groups[c[3]] for c in near if c[3] in self._groups}

    def _recent_grasp(self, body: int, link: int | None = None) -> bool:
        """Record this tick's contacts; True if the last few ticks together
        make a grasp and the object is touching the hand now."""
        now = self.touching_groups(body, link)
        history = self._recent.setdefault((body, link), deque(maxlen=_TOUCH_MEMORY))
        history.append(now)
        return bool(now) and is_grasp(set().union(*history))

    # -- per control tick ---------------------------------------------

    def update(self, closure: float, fast_closure: float | None = None) -> None:
        """Call once per control tick.

        ``closure``: smoothed ``hand_closure`` of the robot command (grab, slip).
        ``fast_closure``: ``retarget_closure`` of the raw retargeted angles
        (release); defaults to ``closure``.
        """
        self._restore_separated_ghosts()
        fast = closure if fast_closure is None else fast_closure
        if self.holding:
            if self._grab_closure is None:
                self._grab_closure = closure
            self._peak_grip = max(self._peak_grip, fast)
            open_enough = fast < min(self._peak_grip - self._release_drop,
                                     self._grab_closure - _RELEASE_BELOW_GRAB)
            if closure < self._release or open_enough:
                self.release_all()
                return
            below = self._grab_closure - _SLIP_FIRM - closure
            self._looseness = (float(np.clip(below / _SLIP_SPAN, 0.0, 1.0))
                               if self._slip_enabled else 0.0)
        # Contacts are tracked every tick (even while open) for the memory.
        candidates = []
        for obj in self._objects.objects:
            if obj.body_id in self._held or obj.body_id in self._ghosts:
                continue
            if self._recent_grasp(obj.body_id):
                candidates.append(obj)
        mech_candidates = []
        if self._mechs is not None:
            for mech in self._mechs.items:
                if (not mech.grabbable or mech.body_id in self._held_mechs
                        or mech.body_id in self._mech_ghosts):
                    continue
                if self._recent_grasp(mech.body_id, mech.joint):
                    mech_candidates.append(mech)
        if closure < self._close:
            return  # open, or inside the hysteresis band: keep whatever is held
        grabbed = False
        for obj in candidates:
            self._attach(obj)
            grabbed = True
        for mech in mech_candidates:
            self._attach_mech(mech)
            grabbed = True
        if grabbed:
            self._peak_grip = fast
            self._grab_closure = closure
            self._looseness = 0.0

    def limit_command(self, cmd: np.ndarray) -> np.ndarray:
        """Stop flexion joints just past their grab pose while holding."""
        grips = [h.grip for h in self._held.values()]
        grips += [h.grip for h in self._held_mechs.values()]
        if not grips:
            return cmd
        cap = np.min(grips, axis=0) + _SQUEEZE_MARGIN
        out = np.array(cmd, dtype=np.float64)
        idx = list(FLEX_JOINTS)
        out[idx] = np.minimum(out[idx], cap[idx])
        return out

    # -- per physics step ---------------------------------------------

    def follow(self, dt: float) -> None:
        """Carry held objects / drag held handles; call every physics step."""
        if not self.holding:
            return
        hand_pos, hand_orn = pb.getBasePositionAndOrientation(self._hand)
        if self._held_mechs:
            palm = (np.asarray(self._read_palm()) if self._read_palm is not None
                    else np.asarray(hand_pos))
            for held in self._held_mechs.values():
                m = held.mech
                self._mechs.drive(m, m.target_for(held.q0, held.palm0, palm,
                                                  held.orn0, np.asarray(hand_orn)))
        if self._held and self._looseness > 0.0:
            self._slip(hand_orn, dt)
        for body, held in list(self._held.items()):
            pos, orn = pb.multiplyTransforms(hand_pos, hand_orn, held.rel_pos, held.rel_orn)
            pos_arr = np.asarray(pos)
            vel = [0.0, 0.0, 0.0]
            if held.last_pos is not None and dt > 0:
                vel = ((pos_arr - held.last_pos) / dt).tolist()
            pb.resetBasePositionAndOrientation(body, pos, orn)
            # Real velocity, so other fruit it bumps into is pushed properly.
            pb.resetBaseVelocity(body, vel, [0.0, 0.0, 0.0])
            held.last_pos = pos_arr

    def _slip(self, hand_orn, dt: float) -> None:
        """Slide held objects down (world) and roll them in the hand frame."""
        rot = np.asarray(pb.getMatrixFromQuaternion(hand_orn)).reshape(3, 3)
        down_in_hand = rot.T @ np.array([0.0, 0.0, -1.0])
        dist = _SLIP_SPEED * self._looseness * dt
        # Base +X is the palm normal: the object rolls like a wheel between
        # thumb and fingers.
        spin = _quat_axis_angle(np.array([1.0, 0.0, 0.0]), _SLIP_SPIN * self._looseness * dt)
        for body, held in list(self._held.items()):
            if self._gravity > 0.0:
                held.rel_pos = tuple(np.asarray(held.rel_pos) + down_in_hand * dist)
                held.slipped += dist
            _, held.rel_orn = pb.multiplyTransforms((0, 0, 0), spin, (0, 0, 0), held.rel_orn)
            if held.slipped > _SLIP_DROP:
                self._release_object(body)
                self.slip_drops += 1

    def touching_free_objects(self) -> list[str]:
        """Hand parts touching any object that is not held (for the HUD)."""
        parts: set[str] = set()
        for obj in self._objects.objects:
            if obj.body_id not in self._held:
                parts |= self.touching_groups(obj.body_id)
        if self._mechs is not None:
            for m in self._mechs.items:
                if m.body_id not in self._held_mechs:
                    parts |= self.touching_groups(m.body_id, m.joint)
        order = ("thumb", "index", "middle", "ring", "palm")
        return [p for p in order if p in parts]

    # -- grab / release ------------------------------------------------

    def release_all(self) -> None:
        for body in list(self._held):
            self._release_object(body)
        for body, held in list(self._held_mechs.items()):
            self._mech_ghosts.add(body)
            del self._held_mechs[body]
        self._grab_closure = None
        self._looseness = 0.0

    def clear_ghosts(self) -> None:
        """Turn hand collisions back on for everything (after a scene reset
        moved the objects away from the hand)."""
        for body in self._ghosts:
            self._set_hand_collision(body, -1, enabled=True)
        if self._mechs is not None:
            for m in self._mechs.items:
                if m.body_id in self._mech_ghosts:
                    self._set_hand_collision(m.body_id, m.joint, enabled=True)
        self._ghosts.clear()
        self._mech_ghosts.clear()
        self._recent.clear()

    def _release_object(self, body: int) -> None:
        self._ghosts.add(body)          # collisions stay off until apart
        pb.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0])
        obj = self._objects.by_body(body)
        if obj is not None:
            self._objects.release(obj)
        self._held.pop(body, None)
        if not self.holding:
            self._grab_closure = None
            self._looseness = 0.0

    def _restore_separated_ghosts(self) -> None:
        for body in list(self._ghosts):
            # Closest-point queries ignore the collision filter, so this still
            # sees the overlap while collisions are off.
            if not pb.getClosestPoints(self._hand, body, 0.01):
                self._set_hand_collision(body, -1, enabled=True)
                self._ghosts.discard(body)
        for body in list(self._mech_ghosts):
            m = self._mechs.by_body(body) if self._mechs is not None else None
            if m is None:
                self._mech_ghosts.discard(body)
                continue
            if not pb.getClosestPoints(self._hand, body, 0.01, linkIndexB=m.joint):
                self._set_hand_collision(body, m.joint, enabled=True)
                self._mech_ghosts.discard(body)

    def _set_hand_collision(self, body: int, link_b: int, enabled: bool) -> None:
        for link in range(-1, pb.getNumJoints(self._hand)):
            pb.setCollisionFilterPair(self._hand, body, link, link_b, int(enabled))

    def _attach(self, obj: FloatingObject) -> None:
        self._recent.pop((obj.body_id, None), None)
        hand_pos, hand_orn = pb.getBasePositionAndOrientation(self._hand)
        obj_pos, obj_orn = pb.getBasePositionAndOrientation(obj.body_id)
        inv_pos, inv_orn = pb.invertTransform(hand_pos, hand_orn)
        rel_pos, rel_orn = pb.multiplyTransforms(inv_pos, inv_orn, obj_pos, obj_orn)
        self._set_hand_collision(obj.body_id, -1, enabled=False)
        self._ghosts.discard(obj.body_id)
        obj.held = True
        obj.falling = False
        self._held[obj.body_id] = _Held(
            rel_pos=rel_pos, rel_orn=rel_orn,
            grip=np.asarray(self._read_joints(), dtype=np.float64),
        )

    def _attach_mech(self, mech) -> None:
        self._recent.pop((mech.body_id, mech.joint), None)
        _, hand_orn = pb.getBasePositionAndOrientation(self._hand)
        palm = (np.asarray(self._read_palm()) if self._read_palm is not None
                else np.asarray(pb.getBasePositionAndOrientation(self._hand)[0]))
        self._set_hand_collision(mech.body_id, mech.joint, enabled=False)
        self._mech_ghosts.discard(mech.body_id)
        self._held_mechs[mech.body_id] = _HeldMech(
            mech=mech, q0=mech.position(), palm0=palm, orn0=np.asarray(hand_orn),
            grip=np.asarray(self._read_joints(), dtype=np.float64),
        )

    # -- snapshot (demo recording / replay) -----------------------------

    def state(self) -> dict:
        objs = {}
        for body, h in self._held.items():
            obj = self._objects.by_body(body)
            if obj is not None:
                objs[obj.name] = {"rel_pos": list(h.rel_pos), "rel_orn": list(h.rel_orn),
                                  "grip": h.grip.tolist(), "slipped": h.slipped}
        mechs = {h.mech.name: {"q0": h.q0, "palm0": h.palm0.tolist(),
                               "orn0": h.orn0.tolist(), "grip": h.grip.tolist()}
                 for h in self._held_mechs.values()}
        ghost_objs = [o.name for o in self._objects.objects if o.body_id in self._ghosts]
        ghost_mechs = ([m.name for m in self._mechs.items if m.body_id in self._mech_ghosts]
                       if self._mechs is not None else [])
        return {"objects": objs, "mechanisms": mechs, "ghost_objects": ghost_objs,
                "ghost_mechanisms": ghost_mechs, "peak_grip": self._peak_grip,
                "grab_closure": self._grab_closure, "looseness": self._looseness}

    def load_state(self, state: dict) -> None:
        self.release_all()
        for body in list(self._ghosts):
            self._set_hand_collision(body, -1, enabled=True)
        self._ghosts.clear()
        self._mech_ghosts.clear()
        self._recent.clear()
        for name, h in state.get("objects", {}).items():
            obj = self._objects.by_name(name)
            if obj is None:
                continue
            self._set_hand_collision(obj.body_id, -1, enabled=False)
            obj.held = True
            obj.falling = False
            self._held[obj.body_id] = _Held(tuple(h["rel_pos"]), tuple(h["rel_orn"]),
                                            np.asarray(h["grip"]), slipped=h["slipped"])
        for name in state.get("ghost_objects", []):
            obj = self._objects.by_name(name)
            if obj is not None:
                self._set_hand_collision(obj.body_id, -1, enabled=False)
                self._ghosts.add(obj.body_id)
        if self._mechs is not None:
            for name, h in state.get("mechanisms", {}).items():
                m = self._mechs.by_name(name)
                if m is None:
                    continue
                self._set_hand_collision(m.body_id, m.joint, enabled=False)
                self._held_mechs[m.body_id] = _HeldMech(
                    m, h["q0"], np.asarray(h["palm0"]), np.asarray(h["orn0"]),
                    np.asarray(h["grip"]))
            for name in state.get("ghost_mechanisms", []):
                m = self._mechs.by_name(name)
                if m is not None:
                    self._set_hand_collision(m.body_id, m.joint, enabled=False)
                    self._mech_ghosts.add(m.body_id)
        self._peak_grip = state.get("peak_grip", 0.0)
        self._grab_closure = state.get("grab_closure")
        self._looseness = state.get("looseness", 0.0)
