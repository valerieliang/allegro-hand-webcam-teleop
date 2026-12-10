"""Estimate a 6-DoF hand base pose from MediaPipe landmarks.

The finger retargeting in ``retargeting.py`` is wrist-relative on purpose, so
it throws away where the hand is and how it is turned.  This module recovers
that part, so the simulated Allegro hand moves and rotates with the user's
wrist.

First-person mapping
--------------------
The PyBullet camera sits behind the robot hand, so the robot hand is "your"
hand seen from behind, reaching into the scene:

    your right            -> world +X (screen right)
    up                    -> world +Z
    toward the webcam     -> world +Y (forward, into the scene)

Holding your palm toward the webcam, the natural "reach" pose, points the
robot palm forward at the object in front of it.

Frames
------
Camera (isotropic): x right in the raw image, y down, z away from the camera.
MediaPipe x and z are normalized by the frame width and y by the frame height,
so x and z are scaled by the aspect ratio first (same as retargeting.py).
The webcam faces the user, so the user's right is the image's -x, and
"toward the webcam" is -z.

Allegro base frame (measured from the URDF): fingers point along +Z, the index
finger sits on +Y, and the palm faces +X (fingers flex toward +X).

Position comes from the palm centre in the image and from the apparent palm
size (depth: a bigger palm is closer to the webcam).  Orientation comes from
the palm plane: finger direction (wrist -> middle MCP), the across-palm
direction (pinky MCP -> index MCP), and their cross product, the palm normal.

Smoothing is a One Euro filter: heavy when the hand is still (no jitter),
light when it moves fast (little lag), instead of a fixed EMA that is always
either laggy or shaky.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from cv.hand_tracker import HandLandmarks
from cv.smoothing import OneEuroScalar

_WRIST, _INDEX_MCP, _MIDDLE_MCP, _RING_MCP, _PINKY_MCP = 0, 5, 9, 13, 17
_PALM_POINTS = (_WRIST, _INDEX_MCP, _MIDDLE_MCP, _RING_MCP, _PINKY_MCP)
# Bones whose lengths barely change as fingers curl; used to estimate depth.
_PALM_BONES = ((0, 5), (0, 9), (0, 17), (5, 17))

# Camera (isotropic) vector -> world vector: (x, y, z) -> (-x, -z, -y).
_CAM_TO_WORLD = np.array(
    [[-1.0, 0.0, 0.0],
     [0.0, 0.0, -1.0],
     [0.0, -1.0, 0.0]],
)

# Allegro base axes as columns: [finger direction, index side, palm normal].
_ROBOT_AXES = np.array(
    [[0.0, 0.0, 1.0],
     [0.0, 1.0, 0.0],
     [1.0, 0.0, 0.0]],
)


@dataclass(frozen=True)
class WristPose:
    """Target pose for the robot hand's palm centre in the sim world."""

    position: np.ndarray    # (3,) metres
    quaternion: np.ndarray  # (4,) x, y, z, w (PyBullet order)


def _iso_points(hand: HandLandmarks) -> np.ndarray:
    """Landmarks as an (21, 3) array in isotropic camera coordinates."""
    a = hand.aspect_ratio
    return np.array([(lm.x * a, lm.y, lm.z * a) for lm in hand.landmarks])


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def palm_size(hand: HandLandmarks) -> float:
    """Mean 3D palm bone length, in frame-height units (grows as hand nears)."""
    pts = _iso_points(hand)
    return float(np.mean([np.linalg.norm(pts[a] - pts[b]) for a, b in _PALM_BONES]))


def palm_rotation(hand: HandLandmarks, chirality: str = "right") -> np.ndarray:
    """3x3 world rotation of the Allegro base that matches the user's palm.

    ``chirality`` is the physical hand the user controls with.  The palm
    normal flips between left and right hands, so it must be known.
    """
    pts = np.array([_CAM_TO_WORLD @ p for p in _iso_points(hand)])
    finger = _unit(pts[_MIDDLE_MCP] - pts[_WRIST])
    across = pts[_INDEX_MCP] - pts[_PINKY_MCP]
    normal = np.cross(across, finger)
    if chirality == "left":
        normal = -normal
    normal = _unit(normal)
    # Re-orthogonalise so the frame is an exact rotation.
    index_side = np.cross(finger, normal)
    human = np.column_stack([finger, index_side, normal])
    # human @ _ROBOT_AXES.T, written out column by column (3x3, no BLAS call).
    return np.column_stack([human @ _ROBOT_AXES[i] for i in range(3)])


def matrix_to_quaternion(m: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (x, y, z, w)."""
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
             (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s,
             (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s,
             (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s,
             0.25 * s, (m[1, 0] - m[0, 1]) / s]
    return _unit(np.array(q, dtype=np.float64))


def quaternion_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    """Angle (rad) of the rotation between two unit quaternions."""
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical interpolation between unit quaternions (shortest path)."""
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        return _unit(q0 + t * (q1 - q0))
    theta = np.arccos(dot)
    return (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)


def _cutoff_alpha(cutoff_hz: float, dt: float) -> float:
    return 1.0 - math.exp(-dt * 2.0 * math.pi * cutoff_hz)


class _OneEuroRotation:
    """One Euro filter on a quaternion, adapting to angular speed."""

    def __init__(self, min_cutoff: float, beta: float, derivative_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self._q: np.ndarray | None = None
        self._speed = 0.0

    def update(self, q: np.ndarray, dt: float) -> np.ndarray:
        if self._q is None or dt <= 0.0:
            self._q = q
            return q
        speed = quaternion_angle(self._q, q) / dt
        self._speed += _cutoff_alpha(self.derivative_cutoff, dt) * (speed - self._speed)
        cutoff = self.min_cutoff + self.beta * self._speed
        self._q = _unit(slerp(self._q, q, _cutoff_alpha(cutoff, dt)))
        return self._q


class WristPoseMapper:
    """Turn tracked hands into a smoothed palm pose in the sim world."""

    def __init__(
        self,
        workspace_x: float = 0.6,
        workspace_z: float = 0.4,
        center: tuple[float, float, float] = (0.0, 0.0, 0.28),
        depth_gain: float = 0.4,
        depth_range: float = 0.25,
        ref_palm_size: float = 0.2,
        chirality: str = "right",
        min_cutoff: float = 1.5,
        beta: float = 6.0,
        depth_min_cutoff: float = 0.8,
        rotation_min_cutoff: float = 1.0,
        rotation_beta: float = 0.6,
    ) -> None:
        if chirality not in ("left", "right"):
            raise ValueError("chirality must be 'left' or 'right'.")
        for name, value in (("min_cutoff", min_cutoff),
                            ("depth_min_cutoff", depth_min_cutoff),
                            ("rotation_min_cutoff", rotation_min_cutoff)):
            if value <= 0.0:
                raise ValueError(f"{name} must be positive.")
        self._workspace_x = workspace_x
        self._workspace_z = workspace_z
        self._center = np.asarray(center, dtype=np.float64)
        self._depth_gain = depth_gain
        self._depth_range = depth_range
        self._ref_palm_size = ref_palm_size
        self._chirality = chirality
        # Depth from palm size is the noisiest axis, so it gets more smoothing.
        self._pos_filters = [
            OneEuroScalar(min_cutoff, beta),
            OneEuroScalar(depth_min_cutoff, beta),
            OneEuroScalar(min_cutoff, beta),
        ]
        self._rot_filter = _OneEuroRotation(rotation_min_cutoff, rotation_beta)
        self._pose: WristPose | None = None
        self._last_t: float | None = None

    @property
    def pose(self) -> WristPose | None:
        """Last smoothed pose, or None before the first hand was seen."""
        return self._pose

    def calibrate(self, hand: HandLandmarks) -> None:
        """Make the hand's current distance from the webcam the depth centre."""
        self._ref_palm_size = palm_size(hand)

    def target(self, hand: HandLandmarks) -> WristPose:
        """Unsmoothed pose for one frame."""
        palm = np.mean([[hand.landmarks[i].x, hand.landmarks[i].y]
                        for i in _PALM_POINTS], axis=0)
        u, v = float(palm[0]), float(palm[1])
        size = max(palm_size(hand), 1e-4)
        # Nearer -> +Y (forward).  Log of the size ratio, so moving toward the
        # webcam reaches as far as moving the same factor away.  The old
        # gain * (1 - ref/size) saturated forward: the full forward reach
        # needed the palm ~2.7x bigger on camera (nearly touching the lens),
        # while pulling back was very sensitive.
        depth = self._depth_gain * math.log(size / self._ref_palm_size)
        depth = float(np.clip(depth, -self._depth_range, self._depth_range))
        position = self._center + np.array([
            (0.5 - u) * self._workspace_x,     # raw image is not mirrored
            depth,
            (0.5 - v) * self._workspace_z,
        ])
        quat = matrix_to_quaternion(palm_rotation(hand, self._chirality))
        return WristPose(position=position, quaternion=quat)

    def update(self, hand: HandLandmarks | None, t: float | None = None) -> WristPose | None:
        """Filter a new observation in; hold the last pose when hand is lost."""
        if hand is None or len(hand.landmarks) < 21:
            return self._pose
        t = time.perf_counter() if t is None else t
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        target = self.target(hand)
        position = np.array([f.update(float(x), dt)
                             for f, x in zip(self._pos_filters, target.position)])
        quat = self._rot_filter.update(target.quaternion, dt)
        self._pose = WristPose(position=position, quaternion=quat)
        return self._pose
