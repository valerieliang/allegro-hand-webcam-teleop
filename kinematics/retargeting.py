"""Retarget human hand landmarks to robot joint angles.

Converts 21 MediaPipe landmarks into per-joint flexion and abduction angles
(radians) suitable for direct consumption by a robot hand controller.

Coordinate convention
---------------------
All landmark positions are made wrist-relative before any angle computation:
landmark[i] -= landmark[0].  This makes the angles invariant to where the
hand sits in the camera frame and to overall hand scale.

MediaPipe landmarks are normalized by the frame width (x, z) and height (y),
so on a 16:9 frame a unit step in x is 1.78x shorter than a unit step in y.
Angles measured directly in that space are distorted, so x and z are scaled
by ``HandLandmarks.aspect_ratio`` (width / height) first, which makes the
coordinates isotropic.

Output format
-------------
A ``JointAngles`` dataclass with one field per finger.  Each finger holds a
``FingerAngles`` with:

  mcp_flexion   -- knuckle bend (+ = curl toward palm)
  pip_flexion   -- middle-joint bend
  dip_flexion   -- tip-joint bend  (index/middle/ring/pinky only)
  mcp_abduction -- lateral spread at knuckle (index/middle/ring/pinky only)

Thumb uses CMC_flexion / MCP_flexion / IP_flexion instead (no DIP, no
abduction field -- thumb opposition is a separate concern).

Angle sign convention
---------------------
All flexion angles are non-negative (0 = fully extended, pi = fully curled).
Abduction is signed: positive = spreading away from the middle finger, for
every finger, regardless of which hand it is.  It is measured inside the palm
plane, so curling a finger does not leak into the abduction value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from cv.hand_tracker import HandLandmarks, Landmark

# ---------------------------------------------------------------------------
# MediaPipe landmark indices
# ---------------------------------------------------------------------------

_WRIST = 0

_FINGER_CHAINS: dict[str, list[int]] = {
    #         MCP  PIP  DIP  TIP
    "index":  [5,  6,   7,   8],
    "middle": [9,  10,  11,  12],
    "ring":   [13, 14,  15,  16],
    "pinky":  [17, 18,  19,  20],
}

# Thumb chain: CMC(1) -> MCP(2) -> IP(3) -> TIP(4)
# We treat the wrist(0)->CMC(1) vector as the "proximal bone" for CMC flexion.
_THUMB_CHAIN: list[int] = [1, 2, 3, 4]


# ---------------------------------------------------------------------------
# Output dataclasses
# ---------------------------------------------------------------------------

@dataclass
class FingerAngles:
    """Joint angles for a single non-thumb finger (radians)."""

    mcp_flexion: float   # knuckle flexion
    pip_flexion: float   # proximal interphalangeal flexion
    dip_flexion: float   # distal interphalangeal flexion
    mcp_abduction: float # lateral spread at MCP (signed)


@dataclass
class ThumbAngles:
    """Joint angles for the thumb (radians)."""

    cmc_flexion: float   # carpometacarpal flexion
    mcp_flexion: float   # metacarpophalangeal flexion
    ip_flexion: float    # interphalangeal flexion


@dataclass
class JointAngles:
    """Full set of retargeted joint angles for one hand."""

    index:  FingerAngles
    middle: FingerAngles
    ring:   FingerAngles
    pinky:  FingerAngles
    thumb:  ThumbAngles

    def as_flat_array(self) -> np.ndarray:
        """Return all angles as a 1-D numpy array (19 values).

        Order: index(4), middle(4), ring(4), pinky(4), thumb(3).
        Useful for passing directly to a controller or logging.
        """
        fingers = [self.index, self.middle, self.ring, self.pinky]
        values: list[float] = []
        for f in fingers:
            values += [f.mcp_flexion, f.pip_flexion, f.dip_flexion, f.mcp_abduction]
        values += [self.thumb.cmc_flexion, self.thumb.mcp_flexion, self.thumb.ip_flexion]
        return np.array(values, dtype=np.float32)

    def as_dict(self) -> dict[str, dict[str, float]]:
        """Return angles as a nested dict, handy for logging / serialisation."""
        fingers = {
            "index": self.index,
            "middle": self.middle,
            "ring": self.ring,
            "pinky": self.pinky,
        }
        result: dict[str, dict[str, float]] = {}
        for name, f in fingers.items():
            result[name] = {
                "mcp_flexion": f.mcp_flexion,
                "pip_flexion": f.pip_flexion,
                "dip_flexion": f.dip_flexion,
                "mcp_abduction": f.mcp_abduction,
            }
        result["thumb"] = {
            "cmc_flexion": self.thumb.cmc_flexion,
            "mcp_flexion": self.thumb.mcp_flexion,
            "ip_flexion": self.thumb.ip_flexion,
        }
        return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def retarget(hand: HandLandmarks) -> JointAngles:
    """Convert one detected hand into robot joint angles (radians).

    Parameters
    ----------
    hand:
        A ``HandLandmarks`` instance from ``HandTracker.detect()``.

    Returns
    -------
    JointAngles
        All finger joint angles in radians, wrist-relative.
    """
    pts = _wrist_relative(hand.landmarks, hand.aspect_ratio)

    finger_angles = {
        name: _finger_flexion_abduction(pts, chain)
        for name, chain in _FINGER_CHAINS.items()
    }

    thumb = _thumb_flexion(pts)

    return JointAngles(
        index=finger_angles["index"],
        middle=finger_angles["middle"],
        ring=finger_angles["ring"],
        pinky=finger_angles["pinky"],
        thumb=thumb,
    )


def retarget_all(hands: list[HandLandmarks]) -> list[JointAngles]:
    """Retarget every detected hand in a frame."""
    return [retarget(h) for h in hands]


# ---------------------------------------------------------------------------
# Internal geometry helpers
# ---------------------------------------------------------------------------

def _wrist_relative(
    landmarks: list[Landmark],
    aspect_ratio: float = 1.0,
) -> np.ndarray:
    """Return an (N, 3) array of landmarks translated so the wrist is origin.

    x and z are multiplied by ``aspect_ratio`` (frame width / height) so all
    three axes share the same scale (units of frame height).  The bone-angle
    computation is invariant to the overall scale after that.
    """
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float64)
    pts -= pts[_WRIST]
    if aspect_ratio > 0.0:
        pts[:, 0] *= aspect_ratio
        pts[:, 2] *= aspect_ratio
    return pts


def _vec(pts: np.ndarray, a: int, b: int) -> np.ndarray:
    """Unit vector from landmark a to landmark b.  Returns zero vector if
    the two points coincide (degenerate detection)."""
    v = pts[b] - pts[a]
    n = np.linalg.norm(v)
    return v / n if n > 1e-7 else np.zeros(3)


def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle in radians between two vectors.  Safe against numerical errors."""
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-7 or n2 < 1e-7:
        return 0.0
    cos_a = np.dot(v1, v2) / (n1 * n2)
    return math.acos(float(np.clip(cos_a, -1.0, 1.0)))


def _palm_axes(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Return unit (forward, lateral) axes spanning the palm plane.

    forward : along the wrist -> middle-MCP direction (within the palm plane).
    lateral : perpendicular to forward, pointing from the index side to the
              pinky side.  Because it is oriented by the landmarks themselves
              it is the same for a left and a right hand, front or back view.
    Returns None for a degenerate hand (collapsed landmarks).
    """
    index_mcp = pts[_FINGER_CHAINS["index"][0]] - pts[_WRIST]
    pinky_mcp = pts[_FINGER_CHAINS["pinky"][0]] - pts[_WRIST]
    middle_mcp = pts[_FINGER_CHAINS["middle"][0]] - pts[_WRIST]

    normal = np.cross(index_mcp, pinky_mcp)
    n_norm = np.linalg.norm(normal)
    if n_norm < 1e-9:
        return None
    normal /= n_norm

    forward = middle_mcp - np.dot(middle_mcp, normal) * normal
    f_norm = np.linalg.norm(forward)
    if f_norm < 1e-9:
        return None
    forward /= f_norm

    lateral = np.cross(normal, forward)
    if np.dot(lateral, pinky_mcp - index_mcp) < 0.0:
        lateral = -lateral
    return forward, lateral


def _bone_palm_angle(
    pts: np.ndarray,
    a: int,
    b: int,
    forward: np.ndarray,
    lateral: np.ndarray,
) -> float:
    """Angle of bone a -> b inside the palm plane, relative to ``forward``.

    Positive means leaning toward the pinky side.  Only the in-plane part of
    the bone is used, so finger curl (which moves the bone out of the plane)
    does not change the result.
    """
    bone = pts[b] - pts[a]
    return math.atan2(float(np.dot(bone, lateral)), float(np.dot(bone, forward)))


def _signed_abduction(
    pts: np.ndarray,
    mcp_idx: int,
    pip_idx: int,
    reference_finger_mcp: int,
    reference_finger_pip: int,
) -> float:
    """Signed MCP abduction relative to the reference (middle) finger.

    Positive = proximal bone leans AWAY from the middle finger; negative =
    leans toward / across it.  This holds for index, ring and pinky alike
    (the old version returned a sign tied to which side of the middle finger
    the finger sat on, so "away" was negative for the index but positive for
    the ring and pinky).  The middle finger is the reference and returns 0.
    """
    if mcp_idx == reference_finger_mcp:
        return 0.0
    axes = _palm_axes(pts)
    if axes is None:
        return 0.0
    forward, lateral = axes

    finger_angle = _bone_palm_angle(pts, mcp_idx, pip_idx, forward, lateral)
    ref_angle = _bone_palm_angle(
        pts, reference_finger_mcp, reference_finger_pip, forward, lateral
    )
    raw = finger_angle - ref_angle
    raw = math.atan2(math.sin(raw), math.cos(raw))  # wrap to (-pi, pi]

    side = math.copysign(
        1.0, float(np.dot(pts[mcp_idx] - pts[reference_finger_mcp], lateral))
    )
    return side * raw


def _finger_flexion_abduction(
    pts: np.ndarray,
    chain: list[int],
) -> FingerAngles:
    """Compute MCP/PIP/DIP flexion and MCP abduction for one finger.

    chain = [MCP, PIP, DIP, TIP] indices into pts.
    """
    mcp, pip, dip, tip = chain

    # Flexion: angle at each joint = angle between the two bones meeting there.
    # Flexion = deviation from straight; 0 = extended, increases as finger curls.
    mcp_flex = _angle_between(
        pts[mcp] - pts[_WRIST], pts[pip] - pts[mcp]
    )
    pip_flex = _angle_between(
        pts[pip] - pts[mcp], pts[dip] - pts[pip]
    )
    dip_flex = _angle_between(
        pts[dip] - pts[pip], pts[tip] - pts[dip]
    )

    # Clamp: floating-point noise can push just past [0, pi]
    mcp_flex = float(np.clip(mcp_flex, 0.0, math.pi))
    pip_flex = float(np.clip(pip_flex, 0.0, math.pi))
    dip_flex = float(np.clip(dip_flex, 0.0, math.pi))

    # Abduction relative to middle finger (the anatomical reference)
    mid_chain = _FINGER_CHAINS["middle"]
    abduction = _signed_abduction(pts, mcp, pip, mid_chain[0], mid_chain[1])

    return FingerAngles(
        mcp_flexion=mcp_flex,
        pip_flexion=pip_flex,
        dip_flexion=dip_flex,
        mcp_abduction=abduction,
    )


def _thumb_flexion(pts: np.ndarray) -> ThumbAngles:
    """Compute CMC, MCP, and IP flexion for the thumb.

    The proximal reference bone for CMC flexion is the wrist -> CMC vector,
    with the palm plane used to keep the angle in the flexion--extension plane.
    """
    cmc, mcp_idx, ip_idx, tip = _THUMB_CHAIN  # indices 1, 2, 3, 4

    cmc_flex = _angle_between(
        pts[cmc] - pts[_WRIST], pts[mcp_idx] - pts[cmc]
    )
    mcp_flex = _angle_between(
        pts[mcp_idx] - pts[cmc], pts[ip_idx] - pts[mcp_idx]
    )
    ip_flex = _angle_between(
        pts[ip_idx] - pts[mcp_idx], pts[tip] - pts[ip_idx]
    )

    cmc_flex = float(np.clip(cmc_flex, 0.0, math.pi))
    mcp_flex = float(np.clip(mcp_flex, 0.0, math.pi))
    ip_flex  = float(np.clip(ip_flex,  0.0, math.pi))

    return ThumbAngles(
        cmc_flexion=cmc_flex,
        mcp_flexion=mcp_flex,
        ip_flexion=ip_flex,
    )