"""Map retargeted human hand angles to Allegro Hand joint commands.

Allegro Hand right -- 16 revolute joints.  Joint limits are read from the
URDF itself (single source of truth); joint_limits.yaml only holds the safety
margin and the per-step velocity cap.  Reference values from the shipped URDF:
-------------------------------------------------------------------
Joints 0-3:   finger 0 (index)  [spread, mcp, pip, dip]
              spread lo=-0.47  hi=0.47
              mcp    lo=-0.196 hi=1.610
              pip    lo=-0.174 hi=1.709
              dip    lo=-0.227 hi=1.618

Joints 4-7:   finger 1 (middle) [spread, mcp, pip, dip]
Joints 8-11:  finger 2 (ring)   [spread, mcp, pip, dip]

Joints 12-15: thumb
              CMC (12): lo=0.263  hi=1.396  -- must always be >= 0.263
              lat (13): lo=-0.105 hi=1.163
              mcp (14): lo=-0.189 hi=1.644
              ip  (15): lo=-0.162 hi=1.719

Spread sign convention (verified in PyBullet with curled fingers): a positive
command spreads the INDEX away from the middle finger but moves the RING
TOWARD the middle finger.  retargeting.py reports abduction as positive =
away from the middle finger for every finger, so the ring sign is flipped here.

NOTE: This URDF has 3 non-thumb fingers (index/middle/ring).
Pinky retarget values (indices 12-15) are unused.

retargeting.py flat array (19 elements)
----------------------------------------
[0]  index  mcp_flexion      [4]  middle mcp_flexion
[1]  index  pip_flexion      [5]  middle pip_flexion
[2]  index  dip_flexion      [6]  middle dip_flexion
[3]  index  mcp_abduction    [7]  middle mcp_abduction
[8]  ring   mcp_flexion      [12] pinky  mcp_flexion  (UNUSED)
[9]  ring   pip_flexion      [13] pinky  pip_flexion  (UNUSED)
[10] ring   dip_flexion      [14] pinky  dip_flexion  (UNUSED)
[11] ring   mcp_abduction    [15] pinky  mcp_abduction (UNUSED)
[16] thumb  cmc_flexion
[17] thumb  mcp_flexion
[18] thumb  ip_flexion
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

# Resolve defaults relative to the repository root, not the current directory,
# so the controller works no matter where the program is launched from.
_ROOT = Path(__file__).resolve().parents[1]
_LIMITS_PATH = _ROOT / "kinematics" / "joint_limits.yaml"
_URDF_PATH = _ROOT / "simulation" / "assets" / "allegro" / "allegro_hand_right.urdf"
_NUM_JOINTS = 16

# Allegro joints whose positive direction is opposite to "away from middle".
# Index (0) and middle (4): + is away.  Ring (8): + is toward the middle.
_SPREAD_SIGN = {0: 1.0, 4: 1.0, 8: -1.0}

# ------------------------------------------------------------------
# Allegro joint -> retarget flat-array index, for joints 0-11.
# Each finger block: [spread, mcp_flex, pip_flex, dip_flex].
# ------------------------------------------------------------------
_FINGER_MAP: list[int] = [
    # finger 0 = index (joints 0-3)
    3,   # joint 0: spread  <- retarget[3]  index mcp_abduction
    0,   # joint 1: mcp     <- retarget[0]  index mcp_flexion
    1,   # joint 2: pip     <- retarget[1]  index pip_flexion
    2,   # joint 3: dip     <- retarget[2]  index dip_flexion
    # finger 1 = middle (joints 4-7)
    7,   # joint 4: spread  <- retarget[7]  middle mcp_abduction
    4,   # joint 5: mcp     <- retarget[4]  middle mcp_flexion
    5,   # joint 6: pip     <- retarget[5]  middle pip_flexion
    6,   # joint 7: dip     <- retarget[6]  middle dip_flexion
    # finger 2 = ring (joints 8-11)
    11,  # joint 8:  spread <- retarget[11] ring mcp_abduction
    8,   # joint 9:  mcp    <- retarget[8]  ring mcp_flexion
    9,   # joint 10: pip    <- retarget[9]  ring pip_flexion
    10,  # joint 11: dip    <- retarget[10] ring dip_flexion
]

# Thumb CMC URDF limits -- CMC must stay in [lo, hi].
_THUMB_CMC_LO  = 0.263
_THUMB_CMC_HI  = 1.396
_THUMB_CMC_MID = (_THUMB_CMC_LO + _THUMB_CMC_HI) / 2.0   # 0.829

# Thumb joint 13 (lateral) URDF range; its midpoint is the centre of the
# CMC-coupled swing below.  (It used to reuse the CMC midpoint, 0.829, which
# is outside the middle of this joint's range.)
_THUMB_LAT_MID = (-0.105 + 1.163) / 2.0                  # 0.529

# Allegro command indices that are flexion joints (not spread / thumb CMC).
FLEX_JOINTS = (1, 2, 3, 5, 6, 7, 9, 10, 11, 14, 15)


def hand_closure(allegro_cmd: np.ndarray) -> float:
    """Mean flexion (rad) of the finger joints: 0 = open, ~1.2 = fist."""
    return float(np.mean(np.asarray(allegro_cmd)[list(FLEX_JOINTS)]))


# The same joints in the 19-element retargeting array (index/middle/ring
# mcp, pip, dip flexion + thumb mcp, ip flexion), so both measures share units.
_RETARGET_FLEX = (0, 1, 2, 4, 5, 6, 8, 9, 10, 17, 18)


def retarget_closure(retargeted: np.ndarray) -> float:
    """``hand_closure`` measured on raw retargeted angles.

    It skips the angle smoother and this controller's per-step velocity cap,
    which together delay a fast hand opening by ~5 frames; release detection
    uses this fast signal so letting go feels immediate.
    """
    return float(np.mean(np.asarray(retargeted)[list(_RETARGET_FLEX)]))


def load_urdf_joint_limits(urdf_path: str | Path = _URDF_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Read lower/upper limits for joint_0.0 .. joint_15.0 from the URDF."""
    root = ET.parse(str(urdf_path)).getroot()
    lo = np.full(_NUM_JOINTS, np.nan)
    hi = np.full(_NUM_JOINTS, np.nan)
    for joint in root.iter("joint"):
        name = joint.get("name", "")
        if joint.get("type") != "revolute" or not name.startswith("joint_"):
            continue
        try:
            idx = int(float(name[len("joint_"):]))
        except ValueError:
            continue
        limit = joint.find("limit")
        if limit is None or not 0 <= idx < _NUM_JOINTS:
            continue
        lo[idx] = float(limit.get("lower"))
        hi[idx] = float(limit.get("upper"))
    if np.isnan(lo).any() or np.isnan(hi).any():
        raise ValueError(f"Could not read all {_NUM_JOINTS} joint limits from {urdf_path}")
    return lo, hi


class AllegroController:
    """Convert retargeted human-hand angles to clamped Allegro joint commands.

    Parameters
    ----------
    limits_path:
        Path to ``kinematics/joint_limits.yaml``.
    control_rate_hz:
        Control loop frequency (informational; the velocity cap is applied
        per control step via ``max_joint_delta_rad``).
    urdf_path:
        Allegro URDF the joint limits are read from.
    """

    def __init__(
        self,
        limits_path: str | Path = _LIMITS_PATH,
        control_rate_hz: float = 60.0,
        urdf_path: str | Path = _URDF_PATH,
    ) -> None:
        with open(limits_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        safety = raw.get("safety", {})
        self._margin = float(safety.get("margin_rad", 0.087))
        self._max_delta = float(safety.get("max_joint_delta_rad", 0.175))

        # Soft limits: URDF hard limits pulled in by the safety margin.
        urdf_lo, urdf_hi = load_urdf_joint_limits(urdf_path)
        self._lo = urdf_lo + self._margin
        self._hi = urdf_hi - self._margin

        self._prev = np.zeros(_NUM_JOINTS, dtype=np.float64)
        # Initialise thumb CMC at midpoint so it starts naturally opposed.
        self._prev[12] = _THUMB_CMC_MID

    @property
    def soft_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Return copies of the (lower, upper) soft joint limits in radians."""
        return self._lo.copy(), self._hi.copy()

    def retargeted_to_allegro(self, retargeted: np.ndarray) -> np.ndarray:
        """Convert a 19-element retargeting flat array to 16 Allegro angles.

        Pipeline:
          1. Reindex retargeting -> Allegro joint order via _FINGER_MAP.
          2. Remap thumb CMC from [0, pi] into URDF range [0.263, 1.396].
          3. Clamp all joints to [min+margin, max-margin].
          4. Velocity cap: limit per-step delta to prevent jerk.

        Parameters
        ----------
        retargeted:
            ``JointAngles.as_flat_array()`` -- 19 float32 values.

        Returns
        -------
        np.ndarray
            Shape (16,) float64, ready for ``AllegroSimEnv.set_joint_angles()``.
        """
        cmd = np.zeros(16, dtype=np.float64)

        # Fingers (joints 0-11).
        for allegro_idx, retarget_idx in enumerate(_FINGER_MAP):
            cmd[allegro_idx] = float(retargeted[retarget_idx])
        for spread_idx, sign in _SPREAD_SIGN.items():
            cmd[spread_idx] *= sign

        # Thumb joint 12: CMC rotation.
        # Human CMC flexion retarget[16] is in [0, pi].
        # Remap into URDF [0.263, 1.396] so thumb stays naturally opposed.
        cmc_human = float(retargeted[16])
        cmc_norm  = cmc_human / math.pi
        cmd[12] = _THUMB_CMC_LO + cmc_norm * (_THUMB_CMC_HI - _THUMB_CMC_LO)

        # Thumb joint 13: lateral spread derived from CMC -- invert for opposition.
        cmd[13] = _THUMB_LAT_MID - (cmd[12] - _THUMB_CMC_MID) * 0.4

        # Thumb joints 14-15: direct from retargeting.
        cmd[14] = float(retargeted[17])
        cmd[15] = float(retargeted[18])

        # Clamp to soft limits.
        clamped = np.clip(cmd, self._lo, self._hi)

        # Velocity cap.
        delta   = np.clip(clamped - self._prev, -self._max_delta, self._max_delta)
        command = np.clip(self._prev + delta, self._lo, self._hi)

        self._prev = command.copy()
        return command

    def reset(self) -> None:
        """Reset to neutral (fingers open, thumb CMC at midpoint)."""
        self._prev[:] = 0.0
        self._prev[12] = _THUMB_CMC_MID