from __future__ import annotations

import numpy as np
import pytest

from cv.hand_tracker import HandLandmarks, Landmark
from kinematics.wrist_pose import (
    WristPoseMapper,
    matrix_to_quaternion,
    palm_rotation,
    palm_size,
)


def _palm(
    cx: float = 0.5,
    cy: float = 0.6,
    scale: float = 0.1,
    index_on_image_right: bool = True,
) -> HandLandmarks:
    """Flat synthetic palm in the image plane, fingers pointing up.

    A right hand with its palm toward the webcam has the index (thumb side)
    on the image's right; flipping that shows the back of a right hand.
    """
    side = 1.0 if index_on_image_right else -1.0
    keys = {
        0: (0.0, 0.0),                  # wrist
        5: (0.5 * side, -1.0),          # index MCP
        9: (0.15 * side, -1.05),        # middle MCP
        13: (-0.2 * side, -1.0),        # ring MCP
        17: (-0.5 * side, -0.9),        # pinky MCP
    }
    pts = []
    for i in range(21):
        dx, dy = keys.get(i, keys[0])
        pts.append(Landmark(x=cx + dx * scale, y=cy + dy * scale, z=0.0))
    return HandLandmarks("Right", 0.9, pts, None, aspect_ratio=1.0)


def test_palm_toward_webcam_points_robot_palm_forward() -> None:
    rot = palm_rotation(_palm(), "right")
    # Allegro base axes: +Z fingers, +Y index side, +X palm normal.
    np.testing.assert_allclose(rot @ [0, 0, 1], [0, 0, 1], atol=0.15)
    np.testing.assert_allclose(rot @ [1, 0, 0], [0, 1, 0], atol=0.15)   # forward
    np.testing.assert_allclose(rot @ [0, 1, 0], [-1, 0, 0], atol=0.15)  # index: your left
    # Proper rotation (det = +1) via the triple product.
    assert np.dot(np.cross(rot[:, 0], rot[:, 1]), rot[:, 2]) == pytest.approx(1.0)


def test_back_of_hand_toward_webcam_turns_palm_back() -> None:
    rot = palm_rotation(_palm(index_on_image_right=False), "right")
    assert (rot @ [1, 0, 0])[1] < -0.9         # palm normal now -Y (toward you)


def test_left_hand_chirality_flips_palm_normal() -> None:
    right = palm_rotation(_palm(), "right") @ [1, 0, 0]
    left = palm_rotation(_palm(), "left") @ [1, 0, 0]
    np.testing.assert_allclose(right, -left, atol=1e-9)


def test_quaternion_round_trip() -> None:
    angle = 0.7
    m = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                  [np.sin(angle), np.cos(angle), 0.0],
                  [0.0, 0.0, 1.0]])
    q = matrix_to_quaternion(m)
    np.testing.assert_allclose(q, [0, 0, np.sin(angle / 2), np.cos(angle / 2)], atol=1e-9)


def test_position_follows_image_and_palm_size() -> None:
    mapper = WristPoseMapper(ref_palm_size=palm_size(_palm(scale=0.1)))
    centre = mapper.target(_palm(cx=0.5, cy=0.6))
    right = mapper.target(_palm(cx=0.7, cy=0.6))
    up = mapper.target(_palm(cx=0.5, cy=0.4))
    near = mapper.target(_palm(scale=0.13))
    far = mapper.target(_palm(scale=0.08))

    # Image right is the user's LEFT (raw webcam frame), so the hand goes -X.
    assert right.position[0] < centre.position[0] - 0.1
    assert up.position[2] > centre.position[2] + 0.05
    assert abs(centre.position[1]) < 1e-9        # calibrated distance -> depth 0
    assert far.position[1] < 0.0 < near.position[1]   # nearer webcam = reach forward


def test_calibrate_recentres_depth() -> None:
    mapper = WristPoseMapper()
    hand = _palm(scale=0.15)
    mapper.calibrate(hand)
    assert abs(mapper.target(hand).position[1]) < 1e-9


def test_update_smooths_and_holds_through_dropouts() -> None:
    mapper = WristPoseMapper()
    assert mapper.update(None) is None
    first = mapper.update(_palm(cx=0.5), t=0.0).position.copy()
    second = mapper.update(_palm(cx=0.7), t=1 / 30).position
    target = mapper.target(_palm(cx=0.7)).position
    assert target[0] < second[0] < first[0]       # partway, not all the way
    held = mapper.update(None)
    np.testing.assert_allclose(held.position, second)


def test_one_euro_is_steady_when_still_and_quick_when_moving() -> None:
    """Small jitter is mostly filtered out; a big fast move is tracked."""
    still = WristPoseMapper()
    still.update(_palm(cx=0.5), t=0.0)
    jittered = still.update(_palm(cx=0.503), t=1 / 30).position[0]
    jitter_target = still.target(_palm(cx=0.503)).position[0]
    base = still.target(_palm(cx=0.5)).position[0]
    jitter_passed = (jittered - base) / (jitter_target - base)

    moving = WristPoseMapper()
    t = 0.0
    moving.update(_palm(cx=0.5), t=t)
    for i in range(1, 6):                     # sweep fast across the frame
        t += 1 / 30
        pose = moving.update(_palm(cx=0.5 + 0.05 * i), t=t)
    move_target = moving.target(_palm(cx=0.75)).position[0]
    lag = abs(pose.position[0] - move_target) / abs(move_target - base)

    assert jitter_passed < 0.4                # most of a 3 px wobble is removed
    assert lag < 0.25                         # within a quarter of a fast sweep


def test_rejects_bad_settings() -> None:
    with pytest.raises(ValueError):
        WristPoseMapper(chirality="both")
    with pytest.raises(ValueError):
        WristPoseMapper(min_cutoff=0.0)


def test_depth_reaches_as_far_forward_as_back() -> None:
    ref = _palm(scale=0.1)
    mapper = WristPoseMapper(ref_palm_size=palm_size(ref), depth_gain=0.5, depth_range=1.0)
    near = mapper.target(_palm(scale=0.15)).position[1]
    far = mapper.target(_palm(scale=0.1 / 1.5)).position[1]
    assert near == pytest.approx(0.5 * np.log(1.5), abs=1e-6)   # ~0.2 m for a 1.5x bigger palm
    assert far == pytest.approx(-near, abs=1e-6)
