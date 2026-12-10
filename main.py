"""Entry point: webcam hand tracking -> retargeting -> Allegro Hand simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from control.teleop_loop import TeleopConfig, TeleopLoop

# Resolve everything relative to this file so the program works from any
# working directory (it used to require running from the repository root).
ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.yaml"

# Config values that are file paths; relative ones are anchored at ROOT.
_PATH_FIELDS = ("model_asset_path", "urdf_path", "limits_path", "demo_dir")


def load_config(path: Path = CONFIG_PATH) -> TeleopConfig:
    """Load application config from YAML, falling back to defaults."""
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    # Only pass keys that TeleopConfig actually accepts.
    valid_fields = TeleopConfig.__dataclass_fields__.keys()
    filtered = {k: v for k, v in raw.items() if k in valid_fields}

    config = TeleopConfig(**filtered)

    # Anchor relative paths (including the dataclass defaults) at ROOT.
    for key in _PATH_FIELDS:
        value = getattr(config, key)
        if value and not Path(value).is_absolute():
            setattr(config, key, str(ROOT / value))

    return config


def main() -> None:
    """Load config and start the teleoperation loop."""
    try:
        config = load_config()
        with TeleopLoop(config) as loop:
            loop.run()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
