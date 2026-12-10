"""Static scenery for the tabletop scene: the table, a bowl and baskets.

Everything here is a fixed (mass 0) body built from box / cylinder
primitives with ``createCollisionShapeArray``, so fruit can land on it, roll
into it and rest inside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pybullet as pb

# Table surface.  The hand starts with its palm centre at z=0.28 and the palm
# reaches 5 cm below that, so at z=0.15 you can lower fruit right down onto
# the top without the palm going through it.
TABLE_TOP_Z = 0.15
TABLE_X_HALF = 0.45
TABLE_Y_MIN = 0.06          # front edge, just ahead of the hand's start pose
TABLE_Y_MAX = 0.52
_TABLE_THICKNESS = 0.03
_WOOD = (0.62, 0.45, 0.28, 1.0)
_LEG = (0.45, 0.32, 0.2, 1.0)

COLOURS = {
    "red": (0.85, 0.2, 0.2, 1.0),
    "green": (0.3, 0.7, 0.25, 1.0),
    "yellow": (0.95, 0.8, 0.2, 1.0),
    "blue": (0.25, 0.45, 0.9, 1.0),
    "white": (0.92, 0.92, 0.9, 1.0),
}


def _static_body(
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    rgba: tuple[float, float, float, float],
    position: tuple[float, float, float],
    cylinders: list[tuple[float, float, tuple[float, float, float]]] | None = None,
) -> int:
    """Fixed body made of boxes ``(half_extents, offset)`` and optional
    cylinders ``(radius, length, offset)`` (axis along Z)."""
    cylinders = cylinders or []
    types = [pb.GEOM_BOX] * len(boxes) + [pb.GEOM_CYLINDER] * len(cylinders)
    half = [list(h) for h, _ in boxes] + [[0, 0, 0]] * len(cylinders)
    radii = [0.0] * len(boxes) + [r for r, _, _ in cylinders]
    lengths = [0.0] * len(boxes) + [ln for _, ln, _ in cylinders]
    offsets = [list(o) for _, o in boxes] + [list(o) for _, _, o in cylinders]
    col = pb.createCollisionShapeArray(
        shapeTypes=types, halfExtents=half, radii=radii, lengths=lengths,
        collisionFramePositions=offsets,
    )
    vis = pb.createVisualShapeArray(
        shapeTypes=types, halfExtents=half, radii=radii, lengths=lengths,
        visualFramePositions=offsets,
    )
    body = pb.createMultiBody(0.0, col, vis, basePosition=list(position))
    pb.changeVisualShape(body, -1, rgbaColor=rgba, specularColor=[0.1, 0.1, 0.1])
    pb.changeDynamics(body, -1, lateralFriction=1.0, rollingFriction=0.01,
                      spinningFriction=0.01, restitution=0.05)
    return body


def load_table(top_z: float = TABLE_TOP_Z) -> int:
    """Wooden table whose top surface is at ``top_z``."""
    cy = (TABLE_Y_MIN + TABLE_Y_MAX) / 2.0
    hy = (TABLE_Y_MAX - TABLE_Y_MIN) / 2.0
    t = _TABLE_THICKNESS / 2.0
    body = _static_body([((TABLE_X_HALF, hy, t), (0.0, 0.0, -t))], _WOOD, (0.0, cy, top_z))
    # Legs are visual only: nothing should ever touch them.
    leg_h = (top_z - _TABLE_THICKNESS) / 2.0
    for sx in (-1, 1):
        for sy in (-1, 1):
            vis = pb.createVisualShape(pb.GEOM_BOX, halfExtents=[0.02, 0.02, leg_h],
                                       rgbaColor=_LEG)
            pb.createMultiBody(0.0, -1, vis, basePosition=[
                sx * (TABLE_X_HALF - 0.04), cy + sy * (hy - 0.04), leg_h])
    return body


@dataclass
class Container:
    """A bowl or basket: fruit inside its walls and at rest counts as placed."""

    name: str
    colour: str
    body_id: int
    center: np.ndarray            # xy of the inside, z of the inner floor
    inner_radius: float           # bowl: radius; basket: half width
    round: bool
    rim_z: float

    def contains(self, pos: np.ndarray) -> bool:
        d = np.asarray(pos[:2]) - self.center[:2]
        inside = (np.hypot(*d) < self.inner_radius if self.round
                  else bool(np.all(np.abs(d) < self.inner_radius)))
        return inside and self.center[2] - 0.01 < pos[2] < self.rim_z + 0.04


def make_bowl(xy: tuple[float, float], surface_z: float = TABLE_TOP_Z,
              colour: str = "white", radius: float = 0.085,
              wall_h: float = 0.035) -> Container:
    """Round bowl: a base disc and a ring of short wall segments."""
    floor_t = 0.006
    wall_t = 0.008
    n = 18
    seg_half = math.pi * (radius + wall_t) / n + 0.002
    boxes = []
    for i in range(n):
        a = 2.0 * math.pi * i / n
        boxes.append(((wall_t / 2, seg_half, wall_h / 2),
                      ((radius + wall_t / 2) * math.cos(a),
                       (radius + wall_t / 2) * math.sin(a), floor_t + wall_h / 2)))
    body = _static_body_rotated(boxes, COLOURS[colour], (xy[0], xy[1], surface_z),
                                n, floor=(radius + wall_t, floor_t))
    return Container("bowl", colour, body,
                     np.array([xy[0], xy[1], surface_z + floor_t]), radius - 0.005,
                     True, surface_z + floor_t + wall_h)


def _static_body_rotated(boxes, rgba, position, n, floor) -> int:
    """Like ``_static_body`` but each wall box is yawed to face the centre."""
    floor_r, floor_t = floor
    types = [pb.GEOM_CYLINDER] + [pb.GEOM_BOX] * n
    half = [[0, 0, 0]] + [list(h) for h, _ in boxes]
    radii = [floor_r] + [0.0] * n
    lengths = [floor_t] + [0.0] * n
    offsets = [[0, 0, floor_t / 2]] + [list(o) for _, o in boxes]
    orns = [[0, 0, 0, 1]] + [
        list(pb.getQuaternionFromEuler([0, 0, 2.0 * math.pi * i / n])) for i in range(n)
    ]
    col = pb.createCollisionShapeArray(
        shapeTypes=types, halfExtents=half, radii=radii, lengths=lengths,
        collisionFramePositions=offsets, collisionFrameOrientations=orns,
    )
    vis = pb.createVisualShapeArray(
        shapeTypes=types, halfExtents=half, radii=radii, lengths=lengths,
        visualFramePositions=offsets, visualFrameOrientations=orns,
    )
    body = pb.createMultiBody(0.0, col, vis, basePosition=list(position))
    pb.changeVisualShape(body, -1, rgbaColor=rgba, specularColor=[0.3, 0.3, 0.3])
    pb.changeDynamics(body, -1, lateralFriction=1.0, rollingFriction=0.02,
                      spinningFriction=0.01, restitution=0.0)
    return body


def make_basket(xy: tuple[float, float], colour: str,
                surface_z: float = TABLE_TOP_Z, half: float = 0.1,
                wall_h: float = 0.04) -> Container:
    """Square open-top basket in one of ``COLOURS``."""
    t = 0.005
    floor_t = 0.006
    z = floor_t + wall_h / 2
    boxes = [
        ((half + t, half + t, floor_t / 2), (0.0, 0.0, floor_t / 2)),
        ((t, half + t, wall_h / 2), (half + t, 0.0, z)),
        ((t, half + t, wall_h / 2), (-half - t, 0.0, z)),
        ((half + t, t, wall_h / 2), (0.0, half + t, z)),
        ((half + t, t, wall_h / 2), (0.0, -half - t, z)),
    ]
    body = _static_body(boxes, COLOURS[colour], (xy[0], xy[1], surface_z))
    return Container(f"{colour} basket", colour, body,
                     np.array([xy[0], xy[1], surface_z + floor_t]), half - 0.005,
                     False, surface_z + floor_t + wall_h)
