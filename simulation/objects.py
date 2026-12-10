"""Floating, graspable fruit for the Allegro teleop scene.

Every object hovers at an anchor point and bobs gently, held there by a soft
damped spring (applied as an external force each physics step), so the scene
works with zero gravity: you grab fruit "out of the air".

  * Bumped objects drift and then spring back to their anchor.
  * Held objects (see ``grasp.py``) ignore the spring and follow the hand.
  * Released objects coast with damping; where they come to rest becomes
    their new anchor, so you can rearrange the scene or toss things.
  * Objects that leave the play area respawn at their home position.

Fruit is built from primitives (no mesh assets): the main body is a collision
shape, decorations (stems, leaves, banana tips) are visual-only child links so
each part can have its own colour.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pybullet as pb
import pybullet_data

# Soft hover spring (per unit mass): critically-damped-ish, slow and floaty.
_SPRING_K = 25.0
_SPRING_D = 7.0
_BOB_AMPLITUDE = 0.006       # metres (small: a moving target is hard to grab)
_BOB_PERIOD = 4.0            # seconds
_SETTLE_SPEED = 0.04         # m/s: a released object below this re-anchors
_MAX_FREE_SPEED = 1.0        # m/s: a knock can push fruit, never launch it
_PLAY_RADIUS = 1.2           # metres from the origin before respawning
_FLOOR_RESPAWN_Z = -0.2

_IDENTITY = (0.0, 0.0, 0.0, 1.0)


@dataclass
class _Part:
    shape: int
    rgba: tuple[float, float, float, float]
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation: tuple[float, float, float, float] = _IDENTITY
    radius: float = 0.0
    length: float = 0.0
    half_extents: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class FloatingObject:
    """Runtime state for one hovering object."""

    name: str
    body_id: int
    home: np.ndarray
    mass: float
    phase: float
    anchor: np.ndarray | None = None
    held: bool = False


def _visual(part: _Part, framed: bool = False) -> int:
    kwargs: dict = {"rgbaColor": part.rgba, "specularColor": [0.25, 0.25, 0.25]}
    if framed:
        kwargs["visualFramePosition"] = part.position
        kwargs["visualFrameOrientation"] = part.orientation
    if part.shape == pb.GEOM_SPHERE:
        kwargs["radius"] = part.radius
    elif part.shape in (pb.GEOM_CAPSULE, pb.GEOM_CYLINDER):
        kwargs["radius"] = part.radius
        kwargs["length"] = part.length
    elif part.shape == pb.GEOM_BOX:
        kwargs["halfExtents"] = part.half_extents
    return pb.createVisualShape(part.shape, **kwargs)


def _collision(part: _Part, framed: bool = False) -> int:
    kwargs: dict = {}
    if framed:
        kwargs["collisionFramePosition"] = part.position
        kwargs["collisionFrameOrientation"] = part.orientation
    if part.shape == pb.GEOM_SPHERE:
        return pb.createCollisionShape(part.shape, radius=part.radius, **kwargs)
    if part.shape in (pb.GEOM_CAPSULE, pb.GEOM_CYLINDER):
        return pb.createCollisionShape(part.shape, radius=part.radius,
                                       height=part.length, **kwargs)
    return pb.createCollisionShape(part.shape, halfExtents=part.half_extents, **kwargs)


def _build(
    body_parts: list[_Part],
    decorations: list[_Part],
    mass: float,
    position: np.ndarray,
    orientation: tuple[float, float, float, float] = _IDENTITY,
) -> int:
    """Multibody whose base holds the colliding parts, plus decoration links.

    Each colliding body part after the first becomes a fixed child link too,
    so it keeps its own colour and still collides.
    """
    main, *rest = body_parts
    links = [(p, True) for p in rest] + [(p, False) for p in decorations]
    body = pb.createMultiBody(
        baseMass=mass,
        # The base part's own offset/rotation goes into the shape frames; the
        # links carry theirs as joint frames.
        baseCollisionShapeIndex=_collision(main, framed=True),
        baseVisualShapeIndex=_visual(main, framed=True),
        basePosition=position.tolist(),
        baseOrientation=orientation,
        linkMasses=[mass * 0.2 if collides else 1e-3 for _, collides in links],
        linkCollisionShapeIndices=[_collision(p) if c else -1 for p, c in links],
        linkVisualShapeIndices=[_visual(p) for p, _ in links],
        linkPositions=[p.position for p, _ in links],
        linkOrientations=[p.orientation for p, _ in links],
        linkInertialFramePositions=[(0, 0, 0)] * len(links),
        linkInertialFrameOrientations=[_IDENTITY] * len(links),
        linkParentIndices=[0] * len(links),
        linkJointTypes=[pb.JOINT_FIXED] * len(links),
        linkJointAxis=[(0, 0, 1)] * len(links),
    )
    # Decorations never collide with anything.
    for i, (_, collides) in enumerate(links):
        if not collides:
            pb.setCollisionFilterGroupMask(body, i, 0, 0)
    return body


def _quat(roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> tuple:
    return tuple(pb.getQuaternionFromEuler([roll, pitch, yaw]))


# ---------------------------------------------------------------------------
# Fruit recipes: name -> (body parts, decorations, mass)
# ---------------------------------------------------------------------------

_BROWN = (0.35, 0.22, 0.1, 1.0)
_LEAF = (0.2, 0.6, 0.15, 1.0)


def _apple(red: bool = True) -> tuple[list[_Part], list[_Part], float]:
    colour = (0.78, 0.07, 0.08, 1.0) if red else (0.55, 0.8, 0.2, 1.0)
    r = 0.045    # Allegro is ~1.5x a human hand, so fruit is scaled up a bit
    return (
        [_Part(pb.GEOM_SPHERE, colour, radius=r)],
        [
            _Part(pb.GEOM_CYLINDER, _BROWN, (0.0, 0.0, r + 0.006),
                  _quat(0.15, 0.0, 0.0), radius=0.003, length=0.022),
            _Part(pb.GEOM_BOX, _LEAF, (0.012, 0.0, r + 0.01),
                  _quat(0.0, -0.5, 0.0), half_extents=(0.013, 0.006, 0.0012)),
        ],
        0.15,
    )


def _orange() -> tuple[list[_Part], list[_Part], float]:
    r = 0.04
    return (
        [_Part(pb.GEOM_SPHERE, (1.0, 0.5, 0.05, 1.0), radius=r)],
        [_Part(pb.GEOM_CYLINDER, (0.25, 0.45, 0.1, 1.0), (0.0, 0.0, r),
               radius=0.006, length=0.004)],
        0.16,
    )


def _pear() -> tuple[list[_Part], list[_Part], float]:
    colour = (0.75, 0.8, 0.25, 1.0)
    return (
        [
            _Part(pb.GEOM_SPHERE, colour, radius=0.036),
            _Part(pb.GEOM_SPHERE, colour, (0.0, 0.0, 0.04), radius=0.024),
        ],
        [_Part(pb.GEOM_CYLINDER, _BROWN, (0.0, 0.0, 0.07),
               _quat(0.25, 0.0, 0.0), radius=0.003, length=0.022)],
        0.15,
    )


def _banana() -> tuple[list[_Part], list[_Part], float]:
    yellow = (0.98, 0.85, 0.2, 1.0)
    # Three capsules along a gentle arc (bent in the XZ plane).
    segments = []
    # Pitch pi/2 lays a capsule along X; +angle tilts the left end up, -angle
    # the right end, so both ends curl upward.
    for angle, x, z in ((0.45, -0.052, 0.012), (0.0, 0.0, 0.0), (-0.45, 0.052, 0.012)):
        segments.append(_Part(pb.GEOM_CAPSULE, yellow, (x, 0.0, z),
                              _quat(0.0, math.pi / 2 + angle, 0.0),
                              radius=0.017, length=0.05))
    tips = [
        _Part(pb.GEOM_SPHERE, (0.3, 0.22, 0.08, 1.0), (-0.084, 0.0, 0.028), radius=0.008),
        _Part(pb.GEOM_SPHERE, (0.3, 0.22, 0.08, 1.0), (0.084, 0.0, 0.028), radius=0.008),
    ]
    return segments, tips, 0.12


def _plum() -> tuple[list[_Part], list[_Part], float]:
    return (
        [_Part(pb.GEOM_SPHERE, (0.4, 0.1, 0.45, 1.0), radius=0.028)],
        [_Part(pb.GEOM_CYLINDER, _BROWN, (0.0, 0.0, 0.03),
               radius=0.0025, length=0.014)],
        0.07,
    )


def _lemon() -> tuple[list[_Part], list[_Part], float]:
    yellow = (1.0, 0.93, 0.25, 1.0)
    return (
        [_Part(pb.GEOM_CAPSULE, yellow, orientation=_quat(0.0, math.pi / 2, 0.0),
               radius=0.03, length=0.025)],
        [
            _Part(pb.GEOM_SPHERE, yellow, (0.044, 0.0, 0.0), radius=0.008),
            _Part(pb.GEOM_SPHERE, yellow, (-0.044, 0.0, 0.0), radius=0.008),
        ],
        0.1,
    )


# Recipes by name, each with a home position.  The hand starts with its palm
# centre at (0, 0, 0.28) facing +Y (forward); the apple waits straight ahead,
# a short reach away at finger height.  The others sit in an arc beside it.
FRUIT = {
    "apple": (lambda: _apple(True), (0.0, 0.2, 0.34)),
    "orange": (_orange, (-0.2, 0.22, 0.36)),
    "green apple": (lambda: _apple(False), (0.2, 0.22, 0.36)),
    "banana": (_banana, (-0.14, 0.18, 0.18)),
    "pear": (_pear, (0.14, 0.18, 0.17)),
    "plum": (_plum, (-0.3, 0.16, 0.24)),
    "lemon": (_lemon, (0.3, 0.16, 0.24)),
}
DEFAULT_OBJECTS = ("apple",)


class FloatingObjects:
    """Spawns the fruit and keeps it hovering."""

    def __init__(self, names=DEFAULT_OBJECTS, gravity: float = 0.0) -> None:
        unknown = [n for n in names if n not in FRUIT]
        if unknown:
            raise ValueError(f"Unknown objects {unknown}; choose from {sorted(FRUIT)}.")
        self._gravity = gravity
        self._time = 0.0
        self.objects: list[FloatingObject] = []
        for i, name in enumerate(names):
            recipe, home = FRUIT[name]
            parts, decorations, mass = recipe()
            home_arr = np.array(home, dtype=np.float64)
            body = _build(parts, decorations, mass, home_arr,
                          _quat(0.0, 0.0, 0.25 * i))
            pb.changeDynamics(body, -1, lateralFriction=1.2, rollingFriction=0.002,
                              spinningFriction=0.002, linearDamping=0.4,
                              angularDamping=0.6)
            total_mass = sum(pb.getDynamicsInfo(body, link)[0]
                             for link in range(-1, pb.getNumJoints(body)))
            self.objects.append(FloatingObject(
                name=name, body_id=body, home=home_arr, mass=total_mass,
                phase=1.7 * i, anchor=home_arr.copy(),
            ))

    @property
    def body_ids(self) -> list[int]:
        return [o.body_id for o in self.objects]

    def by_body(self, body_id: int) -> FloatingObject | None:
        for obj in self.objects:
            if obj.body_id == body_id:
                return obj
        return None

    def apply_forces(self, dt: float) -> None:
        """Hover spring + gravity compensation; call before every physics step."""
        self._time += dt
        omega = 2.0 * math.pi / _BOB_PERIOD
        for obj in self.objects:
            pos, _ = pb.getBasePositionAndOrientation(obj.body_id)
            pos = np.asarray(pos)
            if (np.linalg.norm(pos) > _PLAY_RADIUS or pos[2] < _FLOOR_RESPAWN_Z) and not obj.held:
                self.respawn(obj)
                continue
            if obj.held:
                continue
            vel, ang = pb.getBaseVelocity(obj.body_id)
            vel = np.asarray(vel)
            speed = float(np.linalg.norm(vel))
            if speed > _MAX_FREE_SPEED:
                vel *= _MAX_FREE_SPEED / speed
                pb.resetBaseVelocity(obj.body_id, vel.tolist(), ang)
            force = np.array([0.0, 0.0, obj.mass * self._gravity])
            if obj.anchor is None:
                # Coasting after release: settle, then hover where it stopped.
                if np.linalg.norm(vel) < _SETTLE_SPEED:
                    obj.anchor = pos.copy()
                    obj.phase = -omega * self._time  # start bobbing from here
            else:
                target = obj.anchor + np.array(
                    [0.0, 0.0, _BOB_AMPLITUDE * math.sin(omega * self._time + obj.phase)]
                )
                force += obj.mass * (_SPRING_K * (target - pos) - _SPRING_D * vel)
            pb.applyExternalForce(obj.body_id, -1, force.tolist(), pos.tolist(),
                                  pb.WORLD_FRAME)

    def release(self, obj: FloatingObject) -> None:
        obj.held = False
        obj.anchor = None

    def respawn(self, obj: FloatingObject) -> None:
        pb.resetBasePositionAndOrientation(obj.body_id, obj.home.tolist(), _IDENTITY)
        pb.resetBaseVelocity(obj.body_id, [0, 0, 0], [0, 0, 0])
        obj.anchor = obj.home.copy()

    def reset(self) -> None:
        """Send every free object back home."""
        for obj in self.objects:
            if not obj.held:
                self.respawn(obj)


def load_floor() -> int:
    """Checkerboard ground plane for depth cues."""
    pb.setAdditionalSearchPath(pybullet_data.getDataPath())
    return pb.loadURDF("plane.urdf", [0, 0, 0], useFixedBase=True)
