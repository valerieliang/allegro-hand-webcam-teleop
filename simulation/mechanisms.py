"""Things fixed to the world by a joint: a drawer, a lever, a knob, a button.

Each mechanism is one multibody: a static housing (mass 0) plus a single
moving link on a prismatic or revolute joint.  You do not carry them; you
grab the handle and drag it along its track.

  * drawer  (prismatic, axis toward you): grab the bar handle and pull.
  * lever   (revolute about X): grab the ball on top and pull it toward you.
  * knob    (revolute about Y): pinch it and turn your wrist, like a dial.
  * button  (prismatic, spring loaded): push it with your fingers or palm.

How a grabbed handle follows the hand (see ``target_for``): the grab stores
the joint value, the palm position and the hand orientation; every physics
step the hand's motion since then is projected onto the joint (distance
along the axis for a slide, swept angle about the pivot for a lever, wrist
twist about the axis for a knob) and the joint motor drives the link there
with a capped force, so the track, not the hand, decides where it goes.

When nothing holds them, drawer, lever and knob have a little joint friction
(a velocity motor with a small force) so they stay where you leave them but
can still be nudged; the button has a weak position spring back to "out".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pybullet as pb

from simulation.props import TABLE_TOP_Z

_IDENTITY = (0.0, 0.0, 0.0, 1.0)
_DARK = (0.25, 0.25, 0.28, 1.0)
_STEEL = (0.75, 0.75, 0.78, 1.0)
_CABINET = (0.85, 0.78, 0.62, 1.0)
_DRAWER = (0.78, 0.66, 0.48, 1.0)
_RED = (0.9, 0.15, 0.12, 1.0)
_GREEN = (0.2, 0.85, 0.3, 1.0)

# Button travel and the depth that counts as a press (with hysteresis).
_BUTTON_TRAVEL = 0.012
_BUTTON_ON = 0.008
_BUTTON_OFF = 0.004

# Default layout on the table, (x, y) of each housing.  The hand starts at
# (0, 0) facing +Y: drawer on the left, lever on the right, knob and button
# on a panel straight ahead.
DEFAULT_LAYOUT = {
    "drawer": (-0.24, 0.28),
    "lever": (0.24, 0.24),
    "knob": (-0.05, 0.3),
    "button": (0.06, 0.3),
}
MECHANISM_NAMES = ("drawer", "lever", "knob", "button")


@dataclass
class Mechanism:
    name: str
    kind: str
    body_id: int
    joint: int                  # link (= joint) index of the moving part
    lower: float
    upper: float
    goal: float                 # joint value (|value| for the knob) that completes it
    axis: np.ndarray            # joint axis, world frame (housing is never moved)
    pivot: np.ndarray           # joint origin, world frame
    grabbable: bool
    drive_force: float          # max force/torque when dragged by the hand
    idle_force: float           # friction (or, for the button, spring) force
    done: bool = False
    pressed: bool = False
    presses: int = 0

    def position(self) -> float:
        return float(pb.getJointState(self.body_id, self.joint)[0])

    def progress(self) -> float:
        """0 = untouched, 1 = objective reached."""
        q = self.position()
        if self.kind == "knob":
            q = abs(q)
        return float(np.clip(q / self.goal, 0.0, 1.0))

    def target_for(self, q0: float, palm0: np.ndarray, palm: np.ndarray,
                   orn0: np.ndarray, orn: np.ndarray) -> float:
        """Joint value that matches the hand's motion since the grab."""
        if self.kind in ("drawer", "button"):
            q = q0 + float(np.dot(palm - palm0, self.axis))
        elif self.kind == "lever":
            q = q0 + _swept_angle(palm0 - self.pivot, palm - self.pivot, self.axis)
        else:  # knob: wrist twist about the knob axis
            rel = pb.getDifferenceQuaternion(orn0.tolist(), orn.tolist())
            v, w = np.asarray(rel[:3]), rel[3]
            q = q0 + 2.0 * math.atan2(float(np.dot(v, self.axis)), w)
        return float(np.clip(q, self.lower, self.upper))


def _swept_angle(r0: np.ndarray, r1: np.ndarray, axis: np.ndarray) -> float:
    """Signed angle from r0 to r1 about ``axis`` (both projected onto its plane)."""
    a = axis / np.linalg.norm(axis)
    p0 = r0 - np.dot(r0, a) * a
    p1 = r1 - np.dot(r1, a) * a
    if np.linalg.norm(p0) < 1e-6 or np.linalg.norm(p1) < 1e-6:
        return 0.0
    return math.atan2(float(np.dot(np.cross(p0, p1), a)), float(np.dot(p0, p1)))


# ---------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------

def _shape_arrays(parts):
    """parts: list of (geom, size, offset, orn).  size = half extents for a
    box, (radius, length) for a cylinder, radius for a sphere."""
    types, half, radii, lengths, offs, orns = [], [], [], [], [], []
    for geom, size, off, orn in parts:
        types.append(geom)
        offs.append(list(off))
        orns.append(list(orn))
        if geom == pb.GEOM_BOX:
            half.append(list(size)); radii.append(0.0); lengths.append(0.0)
        elif geom == pb.GEOM_CYLINDER:
            half.append([0, 0, 0]); radii.append(size[0]); lengths.append(size[1])
        else:
            half.append([0, 0, 0]); radii.append(size); lengths.append(0.0)
    col = pb.createCollisionShapeArray(
        shapeTypes=types, halfExtents=half, radii=radii, lengths=lengths,
        collisionFramePositions=offs, collisionFrameOrientations=orns)
    vis = pb.createVisualShapeArray(
        shapeTypes=types, halfExtents=half, radii=radii, lengths=lengths,
        visualFramePositions=offs, visualFrameOrientations=orns)
    return col, vis


def _box(half, off=(0, 0, 0)):
    return (pb.GEOM_BOX, half, off, _IDENTITY)


_ALONG_Y = tuple(pb.getQuaternionFromEuler([math.pi / 2, 0, 0]))
_ALONG_X = tuple(pb.getQuaternionFromEuler([0, math.pi / 2, 0]))


def _make(base_parts, base_rgba, position, link_parts, link_rgba, link_pos,
          joint_type, axis, link_mass, extra_visual=None):
    """Static housing + one moving link (+ optional visual-only child)."""
    base_col, base_vis = _shape_arrays(base_parts)
    link_col, link_vis = _shape_arrays(link_parts)
    masses = [link_mass]
    cols, viss = [link_col], [link_vis]
    poss, parents, jtypes, axes = [link_pos], [0], [joint_type], [axis]
    if extra_visual is not None:
        geom, size, off, rgba = extra_visual
        kwargs = {"halfExtents": size} if geom == pb.GEOM_BOX else {"radius": size}
        viss.append(pb.createVisualShape(geom, rgbaColor=rgba, **kwargs))
        cols.append(-1)
        masses.append(1e-3)
        poss.append(off)
        parents.append(1)
        jtypes.append(pb.JOINT_FIXED)
        axes.append((0, 0, 1))
    n = len(masses)
    body = pb.createMultiBody(
        baseMass=0.0, baseCollisionShapeIndex=base_col, baseVisualShapeIndex=base_vis,
        basePosition=list(position),
        linkMasses=masses, linkCollisionShapeIndices=cols, linkVisualShapeIndices=viss,
        linkPositions=poss, linkOrientations=[_IDENTITY] * n,
        linkInertialFramePositions=[(0, 0, 0)] * n,
        linkInertialFrameOrientations=[_IDENTITY] * n,
        linkParentIndices=parents, linkJointTypes=jtypes, linkJointAxis=axes,
    )
    pb.changeVisualShape(body, -1, rgbaColor=base_rgba)
    pb.changeVisualShape(body, 0, rgbaColor=link_rgba)
    pb.changeDynamics(body, 0, lateralFriction=1.5, linearDamping=0.5, angularDamping=0.5,
                      jointDamping=0.05)
    if extra_visual is not None:
        pb.setCollisionFilterGroupMask(body, 1, 0, 0)
    return body


def _build_drawer(xy, z0):
    w, d, h, t = 0.1, 0.08, 0.18, 0.01         # half width, half depth, height, wall
    base = [
        _box((w, d, t / 2), (0, 0, t / 2)),
        _box((w, d, t / 2), (0, 0, h - t / 2)),
        _box((t / 2, d, h / 2), (-w + t / 2, 0, h / 2)),
        _box((t / 2, d, h / 2), (w - t / 2, 0, h / 2)),
        _box((w, t / 2, h / 2), (0, d - t / 2, h / 2)),
    ]
    iw = w - t - 0.004                          # drawer half width
    ih = h / 2 - t - 0.004                      # drawer half height
    depth = 2 * d - t - 0.01
    link = [
        _box((iw + 0.004, 0.006, ih), (0, 0.0, 0)),                     # front panel
        _box((iw, depth / 2, 0.004), (0, depth / 2, -ih + 0.004)),        # floor
        _box((0.004, depth / 2, ih * 0.6), (-iw + 0.004, depth / 2, -ih * 0.4)),
        _box((0.004, depth / 2, ih * 0.6), (iw - 0.004, depth / 2, -ih * 0.4)),
        _box((iw, 0.004, ih * 0.6), (0, depth, -ih * 0.4)),
        _box((0.055, 0.008, 0.008), (0, -0.04, 0.03)),                    # handle bar
        _box((0.006, 0.017, 0.006), (-0.045, -0.022, 0.03)),              # posts
        _box((0.006, 0.017, 0.006), (0.045, -0.022, 0.03)),
    ]
    body = _make(base, _CABINET, (xy[0], xy[1], z0), link, _DRAWER,
                 (0, -d + 0.004, h / 2), pb.JOINT_PRISMATIC, (0, -1, 0), 0.3)
    return body, (0.0, 0.12), 0.1, 40.0, 3.0


def _build_lever(xy, z0):
    base = [_box((0.04, 0.04, 0.02), (0, 0, 0.02)),
            (pb.GEOM_CYLINDER, (0.012, 0.06), (0, 0, 0.045), _ALONG_X)]
    link = [(pb.GEOM_CYLINDER, (0.008, 0.12), (0, 0, 0.06), _IDENTITY),
            (pb.GEOM_SPHERE, 0.026, (0, 0, 0.13), _IDENTITY)]
    body = _make(base, _DARK, (xy[0], xy[1], z0), link, _RED,
                 (0, 0, 0.045), pb.JOINT_REVOLUTE, (1, 0, 0), 0.12)
    return body, (-0.15, 1.0), 0.8, 4.0, 0.4


def _build_panel_part(kind, xy, z0):
    """Knob or button on its own small panel section."""
    hw = 0.055
    base = [_box((hw, 0.02, 0.1), (0, 0, 0.1))]
    if kind == "knob":
        link = [(pb.GEOM_CYLINDER, (0.034, 0.045), (0, -0.0225, 0), _ALONG_Y),
                _box((0.007, 0.022, 0.03), (0, -0.0225, 0))]          # grip ridge
        pointer = (pb.GEOM_BOX, (0.004, 0.002, 0.014), (0, -0.046, 0.016), (1, 1, 1, 1))
        body = _make(base, (0.4, 0.42, 0.45, 1.0), (xy[0], xy[1], z0), link, _DARK,
                     (0, -0.02, 0.14), pb.JOINT_REVOLUTE, (0, 1, 0), 0.08,
                     extra_visual=pointer)
        return body, (-math.pi, math.pi), math.pi / 2, 1.5, 0.15
    link = [(pb.GEOM_CYLINDER, (0.026, 0.024), (0, -0.012, 0), _ALONG_Y)]
    body = _make(base, (0.4, 0.42, 0.45, 1.0), (xy[0], xy[1], z0), link, _RED,
                 (0, -0.02, 0.12), pb.JOINT_PRISMATIC, (0, 1, 0), 0.05)
    return body, (0.0, _BUTTON_TRAVEL), _BUTTON_ON, 0.0, 4.0


_BUILDERS = {
    "drawer": _build_drawer,
    "lever": _build_lever,
    "knob": lambda xy, z0: _build_panel_part("knob", xy, z0),
    "button": lambda xy, z0: _build_panel_part("button", xy, z0),
}


class Mechanisms:
    """Builds the mechanisms and runs their idle friction / springs."""

    def __init__(self, names=MECHANISM_NAMES, surface_z: float = TABLE_TOP_Z,
                 layout: dict[str, tuple[float, float]] | None = None) -> None:
        unknown = [n for n in names if n not in _BUILDERS]
        if unknown:
            raise ValueError(f"Unknown mechanisms {unknown}; choose from {sorted(_BUILDERS)}.")
        layout = {**DEFAULT_LAYOUT, **(layout or {})}
        self.items: list[Mechanism] = []
        for name in names:
            body, (lo, hi), goal, drive, idle = _BUILDERS[name](layout[name], surface_z)
            pb.changeDynamics(body, 0, jointLowerLimit=lo, jointUpperLimit=hi)
            # Disable the default velocity motor; apply() arms the right one.
            pb.setJointMotorControl2(body, 0, pb.VELOCITY_CONTROL, force=0.0)
            state = pb.getLinkState(body, 0, computeForwardKinematics=True)
            info = pb.getJointInfo(body, 0)
            self.items.append(Mechanism(
                name=name, kind=name, body_id=body, joint=0, lower=lo, upper=hi,
                goal=goal, axis=np.asarray(info[13], dtype=np.float64),
                pivot=np.asarray(state[4], dtype=np.float64),
                grabbable=name != "button", drive_force=drive, idle_force=idle,
            ))

    def by_name(self, name: str) -> Mechanism | None:
        for m in self.items:
            if m.name == name:
                return m
        return None

    def by_body(self, body_id: int) -> Mechanism | None:
        for m in self.items:
            if m.body_id == body_id:
                return m
        return None

    def drive(self, mech: Mechanism, target: float) -> None:
        """Pull the moving part toward ``target`` (used while it is held)."""
        pb.setJointMotorControl2(
            mech.body_id, mech.joint, pb.POSITION_CONTROL,
            targetPosition=float(np.clip(target, mech.lower, mech.upper)),
            positionGain=0.3, velocityGain=1.0, force=mech.drive_force,
        )

    def apply(self, held_bodies: set[int]) -> None:
        """Idle friction / button spring; call every physics step."""
        for m in self.items:
            q = m.position()
            if m.kind == "button":
                pb.setJointMotorControl2(m.body_id, m.joint, pb.POSITION_CONTROL,
                                         targetPosition=0.0, positionGain=0.05,
                                         velocityGain=0.5, force=m.idle_force)
                if not m.pressed and q > _BUTTON_ON:
                    m.pressed = True
                    m.presses += 1
                    m.done = True
                    pb.changeVisualShape(m.body_id, 0, rgbaColor=_GREEN)
                elif m.pressed and q < _BUTTON_OFF:
                    m.pressed = False
                    pb.changeVisualShape(m.body_id, 0, rgbaColor=_RED)
                continue
            if m.body_id not in held_bodies:
                pb.setJointMotorControl2(m.body_id, m.joint, pb.VELOCITY_CONTROL,
                                         targetVelocity=0.0, force=m.idle_force)
            if not m.done and m.progress() >= 1.0:
                m.done = True
                if m.kind != "drawer":
                    pb.changeVisualShape(m.body_id, 0, rgbaColor=_GREEN)

    def reset(self) -> None:
        for m in self.items:
            pb.resetJointState(m.body_id, m.joint, 0.0, 0.0)
            m.done = False
            m.pressed = False
            colour = {"lever": _RED, "knob": _DARK, "button": _RED}.get(m.kind, _DRAWER)
            pb.changeVisualShape(m.body_id, 0, rgbaColor=colour)

    def remove(self) -> None:
        for m in self.items:
            pb.removeBody(m.body_id)
        self.items.clear()
