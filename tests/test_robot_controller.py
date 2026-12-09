from __future__ import annotations

import numpy as np

from simulation.robot_controller import AllegroController


def test_controller_returns_16_joint_command() -> None:
    controller = AllegroController()

    command = controller.retargeted_to_allegro(np.zeros(19, dtype=np.float32))

    assert command.shape == (16,)
    assert np.all(np.isfinite(command))


def test_controller_caps_per_step_delta() -> None:
    controller = AllegroController()
    first = controller.retargeted_to_allegro(np.zeros(19, dtype=np.float32))
    second = controller.retargeted_to_allegro(np.ones(19, dtype=np.float32) * 3.0)

    assert np.max(np.abs(second - first)) <= 0.175 + 1e-9


def _flat(**overrides: float) -> np.ndarray:
    flat = np.zeros(19, dtype=np.float32)
    for index, value in overrides.items():
        flat[int(index.lstrip("i"))] = value
    return flat


def test_soft_limits_come_from_urdf_and_are_inside_it() -> None:
    from simulation.robot_controller import load_urdf_joint_limits

    urdf_lo, urdf_hi = load_urdf_joint_limits()
    lo, hi = AllegroController().soft_limits

    assert np.all(lo > urdf_lo) and np.all(hi < urdf_hi)
    # The old Shadow-hand limits capped the thumb IP joint at about 0.26 rad.
    assert hi[15] > 1.5
    # ...and the finger spread joints at about 0.26 rad.
    assert hi[0] > 0.35 and lo[0] < -0.35


def test_thumb_ip_can_curl_fully() -> None:
    controller = AllegroController()
    command = np.zeros(16)
    for _ in range(40):
        command = controller.retargeted_to_allegro(_flat(i18=1.5))

    assert command[15] > 1.4


def test_spread_sign_is_away_from_middle_for_index_and_ring() -> None:
    # retargeting reports abduction as +away-from-middle. In the Allegro URDF a
    # positive spread command moves the index away from the middle finger but
    # moves the ring TOWARD it, so the ring command must be negated.
    controller = AllegroController()
    command = controller.retargeted_to_allegro(_flat(i3=0.15, i11=0.15))

    assert command[0] == np.float64(np.float32(0.15))
    assert command[8] == -np.float64(np.float32(0.15))
