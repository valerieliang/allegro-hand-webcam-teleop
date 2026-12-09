from __future__ import annotations

import numpy as np

from cv.hand_tracker import HandLandmarks, Landmark
from kinematics.retargeting import retarget, retarget_all


def _synthetic_open_hand() -> HandLandmarks:
    coords = [
        (0.0, 0.0, 0.0),
        (-0.08, -0.02, 0.0),
        (-0.13, -0.06, 0.0),
        (-0.17, -0.10, 0.0),
        (-0.20, -0.14, 0.0),
        (-0.05, -0.12, 0.0),
        (-0.05, -0.22, 0.0),
        (-0.05, -0.32, 0.0),
        (-0.05, -0.42, 0.0),
        (0.0, -0.13, 0.0),
        (0.0, -0.24, 0.0),
        (0.0, -0.35, 0.0),
        (0.0, -0.46, 0.0),
        (0.05, -0.12, 0.0),
        (0.05, -0.22, 0.0),
        (0.05, -0.32, 0.0),
        (0.05, -0.42, 0.0),
        (0.10, -0.10, 0.0),
        (0.10, -0.19, 0.0),
        (0.10, -0.28, 0.0),
        (0.10, -0.37, 0.0),
    ]
    return HandLandmarks(
        handedness="Right",
        score=0.95,
        landmarks=[Landmark(*point) for point in coords],
        raw_landmarks=None,
    )


def test_retarget_returns_flat_19_angle_array() -> None:
    angles = retarget(_synthetic_open_hand())
    flat = angles.as_flat_array()

    assert flat.shape == (19,)
    assert flat.dtype == np.float32
    assert np.all(np.isfinite(flat))


def test_retarget_all_retains_one_result_per_hand() -> None:
    hand = _synthetic_open_hand()

    results = retarget_all([hand, hand])

    assert len(results) == 2


def _with(hand: HandLandmarks, **moves: tuple[float, float, float]) -> HandLandmarks:
    """Return a copy of ``hand`` with landmark index -> (dx, dy, dz) offsets."""
    points = [Landmark(lm.x, lm.y, lm.z) for lm in hand.landmarks]
    for key, (dx, dy, dz) in moves.items():
        i = int(key.lstrip("p"))
        points[i] = Landmark(points[i].x + dx, points[i].y + dy, points[i].z + dz)
    return HandLandmarks(hand.handedness, hand.score, points, None, hand.aspect_ratio)


def _mirror_x(hand: HandLandmarks) -> HandLandmarks:
    points = [Landmark(-lm.x, lm.y, lm.z) for lm in hand.landmarks]
    return HandLandmarks(hand.handedness, hand.score, points, None, hand.aspect_ratio)


def _abduction(hand: HandLandmarks) -> dict[str, float]:
    angles = retarget(hand)
    return {
        "index": angles.index.mcp_abduction,
        "middle": angles.middle.mcp_abduction,
        "ring": angles.ring.mcp_abduction,
        "pinky": angles.pinky.mcp_abduction,
    }


def test_open_hand_has_no_abduction() -> None:
    for value in _abduction(_synthetic_open_hand()).values():
        assert abs(value) < 1e-6


def test_abduction_positive_means_away_from_middle_for_every_finger() -> None:
    base = _synthetic_open_hand()
    # Lean each proximal bone sideways (PIP landmark), away from the middle finger.
    away = _with(base, p6=(-0.04, 0, 0), p14=(0.04, 0, 0), p18=(0.04, 0, 0))
    toward = _with(base, p6=(0.03, 0, 0), p14=(-0.03, 0, 0))

    for hand in (away, _mirror_x(away)):
        values = _abduction(hand)
        assert values["index"] > 0.2
        assert values["ring"] > 0.2
        assert values["pinky"] > 0.2
        assert values["middle"] == 0.0

    for hand in (toward, _mirror_x(toward)):
        values = _abduction(hand)
        assert values["index"] < -0.1
        assert values["ring"] < -0.1


def test_curling_a_finger_does_not_change_its_abduction() -> None:
    base = _synthetic_open_hand()
    # Curl the ring finger toward the camera: PIP moves out of the palm plane.
    curled = _with(base, p14=(0, 0.05, -0.06), p15=(0, 0.12, -0.14), p16=(0, 0.2, -0.2))

    assert abs(_abduction(curled)["ring"]) < 0.05


def test_angles_do_not_depend_on_frame_aspect_ratio() -> None:
    base = _synthetic_open_hand()
    bent = _with(
        base,
        p6=(-0.03, 0.02, -0.02), p7=(-0.06, 0.05, -0.06), p8=(-0.07, 0.10, -0.1),
        p3=(0.02, 0.03, 0.04),
    )
    reference = retarget(bent).as_flat_array()

    # Re-express the same physical hand in a 16:9 frame's normalized coordinates:
    # x and z are divided by the frame width, y by the frame height.
    aspect = 16.0 / 9.0
    squashed = HandLandmarks(
        bent.handedness,
        bent.score,
        [Landmark(lm.x / aspect, lm.y, lm.z / aspect) for lm in bent.landmarks],
        None,
        aspect,
    )
    np.testing.assert_allclose(retarget(squashed).as_flat_array(), reference, atol=1e-5)

    # Without the aspect correction the angles are measurably distorted.
    uncorrected = HandLandmarks(
        bent.handedness, bent.score, squashed.landmarks, None, 1.0
    )
    assert np.max(np.abs(retarget(uncorrected).as_flat_array() - reference)) > 0.05
