"""JSONL recording: raw hand landmarks, and full teleop demonstrations.

``LandmarkRecorder`` appends timestamped MediaPipe detections.

``DemoRecorder`` records a teleoperation demonstration that can be replayed
in the simulator (``data/replay.py``) and turned into an imitation-learning
dataset (``data/dataset.py``).  File layout, one JSON object per line:

  {"type": "header", "version": 1, "created": ..., "sim": {...env settings...},
   "initial_state": {...AllegroSimEnv.snapshot()...}}
  {"type": "tick", ...}   one per control-loop pass, see ``DemoRecorder.tick``
  {"type": "footer", "ticks": N, "successes": K}

A tick holds the ACTION the loop applied (Allegro joint command, wrist
target, grasp closures, physics sub-steps, key events such as a scene reset)
and the OBSERVATION after it (hand pose, measured joint angles, object poses,
mechanism positions, what is held), plus the raw hand landmarks.  Replaying
the actions from the initial state reproduces the run.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO

from cv.hand_tracker import HandLandmarks

DEMO_VERSION = 1


class LandmarkRecorder:
    """Append timestamped hand landmark detections to a JSONL file."""

    def __init__(self, output_path: str | Path) -> None:
        self.output_path = Path(output_path)
        self._file: TextIO | None = None

    def open(self) -> None:
        """Open the output file, creating parent directories as needed."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.output_path.open("a", encoding="utf-8")

    def record(self, hands: list[HandLandmarks]) -> None:
        """Write one frame of hand detections to the JSONL file."""
        if self._file is None:
            raise RuntimeError("Recorder is not open.")

        payload = {
            "timestamp": time.time(),
            "hands": [_hand_payload(hand) for hand in hands],
        }
        self._file.write(json.dumps(payload) + "\n")
        self._file.flush()

    def close(self) -> None:
        """Close the output file if it is open."""
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> LandmarkRecorder:
        """Open and return this recorder for context manager use."""
        self.open()
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """Close the recorder when leaving a context manager."""
        self.close()


def _hand_payload(hand: Any) -> dict:
    return {
        "handedness": hand.handedness,
        "score": hand.score,
        "landmarks": [
            {"x": landmark.x, "y": landmark.y, "z": landmark.z}
            for landmark in hand.landmarks
        ],
    }


def _round(values, ndigits: int = 6) -> list:
    return [round(float(v), ndigits) for v in values]


class DemoRecorder:
    """Write one teleop demonstration (header, ticks, footer) to JSONL."""

    def __init__(self, output_path: str | Path, sim_settings: dict, initial_state: dict) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO | None = self.output_path.open("w", encoding="utf-8")
        self.ticks = 0
        self._write({
            "type": "header", "version": DEMO_VERSION, "created": time.time(),
            "sim": sim_settings, "initial_state": initial_state,
        })

    @staticmethod
    def default_path(directory: str | Path = "data/sessions", task: str | None = None) -> Path:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        return Path(directory) / f"demo_{task or 'scene'}_{stamp}.jsonl"

    def tick(
        self,
        *,
        substeps: int,
        command,
        wrist: tuple | None,
        closure: float,
        fast_closure: float,
        grasp_update: bool,
        events: list[str],
        observation: dict,
        hand: Any | None = None,
        wall_time: float | None = None,
    ) -> None:
        """Record one control tick: the action applied, then the result."""
        record = {
            "type": "tick",
            "t": round(float(wall_time if wall_time is not None else time.time()), 4),
            "events": list(events),
            "substeps": int(substeps),
            "command": _round(command),
            "wrist": None if wrist is None else [_round(wrist[0]), _round(wrist[1])],
            "closure": round(float(closure), 6),
            "fast_closure": round(float(fast_closure), 6),
            "grasp_update": bool(grasp_update),
            "obs": observation,
            "hand": None if hand is None else _hand_payload(hand),
        }
        self._write(record)
        self.ticks += 1

    def close(self, summary: dict | None = None) -> None:
        if self._file is None:
            return
        self._write({"type": "footer", "ticks": self.ticks, **(summary or {})})
        self._file.close()
        self._file = None

    def _write(self, record: dict) -> None:
        assert self._file is not None
        self._file.write(json.dumps(record) + "\n")

    def __enter__(self) -> DemoRecorder:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def load_demo(path: str | Path) -> tuple[dict, list[dict], dict | None]:
    """Read a demo file: (header, ticks, footer or None if cut short)."""
    header, ticks, footer = None, [], None
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                break                       # truncated last line (crash mid-write)
            kind = record.get("type")
            if kind == "header":
                header = record
            elif kind == "tick":
                ticks.append(record)
            elif kind == "footer":
                footer = record
    if header is None:
        raise ValueError(f"{path} has no demo header.")
    return header, ticks, footer
