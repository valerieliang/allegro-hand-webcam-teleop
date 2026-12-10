"""Place-it tasks for the tabletop scene, with a timer and a success count.

A task says what to put on the table (``layout``) and when a round is won
(``check``).  ``TaskRunner`` times each round on simulation time (so a
replayed demo times out the same), counts successes, keeps the best time,
and starts a fresh round a moment after each success.

Tasks:
  free        just the configured scene objects, no goal
  bowl        put the apple in the bowl
  sort        put each fruit in the basket of its colour
  stack       stack the three blocks into a tower
  mechanisms  open the drawer, pull the lever, turn the knob, press the button
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pybullet as pb

from simulation.objects import BLOCK_HALF

# An object must stay put (in place, not held, nearly still) this long to count.
_SETTLE_S = 0.5
# Pause after a success before the next round starts.
_CELEBRATE_S = 1.5


@dataclass
class Layout:
    objects: tuple[str, ...] = ()
    homes: dict[str, tuple[float, float]] = field(default_factory=dict)
    bowls: list[tuple[str, tuple[float, float]]] = field(default_factory=list)
    baskets: list[tuple[str, tuple[float, float]]] = field(default_factory=list)
    mechanisms: tuple[str, ...] = ()


class Task:
    name = "free"
    title = "Free play"
    hint = "Pick things up and set them down"

    def layout(self, scene_objects: tuple[str, ...]) -> Layout:
        return Layout(objects=tuple(scene_objects))

    def check(self, world) -> tuple[bool, str]:
        """(round won?, short progress text).  ``world`` is the sim env."""
        return False, ""


class BowlTask(Task):
    name = "bowl"
    title = "Apple in the bowl"
    hint = "Put the apple in the bowl"

    def layout(self, scene_objects):
        return Layout(objects=("apple",), homes={"apple": (-0.12, 0.2)},
                      bowls=[("white", (0.14, 0.27))])

    def check(self, world):
        apple = world.objects.by_name("apple")
        bowl = world.containers[0]
        pos = _pos(apple.body_id)
        inside = bowl.contains(pos)
        return inside and world.objects.is_resting(apple), "in bowl" if inside else ""


class SortTask(Task):
    name = "sort"
    title = "Sort by colour"
    hint = "Each fruit into the basket of its colour"

    def layout(self, scene_objects):
        return Layout(
            objects=("apple", "banana", "green apple", "lemon"),
            homes={"apple": (-0.21, 0.15), "banana": (-0.07, 0.15),
                   "green apple": (0.07, 0.15), "lemon": (0.21, 0.15)},
            # Baskets are 20 cm inside: the banana is 19 cm long.
            baskets=[("red", (-0.23, 0.34)), ("yellow", (0.0, 0.34)),
                     ("green", (0.23, 0.34))],
        )

    def check(self, world):
        placed = 0
        for obj in world.objects.objects:
            pos = _pos(obj.body_id)
            for basket in world.containers:
                if (basket.colour == obj.colour and basket.contains(pos)
                        and world.objects.is_resting(obj)):
                    placed += 1
                    break
        total = len(world.objects.objects)
        return placed == total, f"{placed}/{total} sorted"


class StackTask(Task):
    name = "stack"
    title = "Stack the blocks"
    hint = "Build a tower of all three blocks"

    def layout(self, scene_objects):
        return Layout(objects=("red block", "green block", "blue block"),
                      homes={"red block": (-0.16, 0.18), "green block": (0.0, 0.24),
                             "blue block": (0.16, 0.18)})

    def check(self, world):
        objs = world.objects.objects
        height = tower_height([_pos(o.body_id) for o in objs], world.surface_z)
        settled = all(world.objects.is_resting(o) for o in objs)
        return height == len(objs) and settled, f"tower {height}/{len(objs)}"


class MechanismTask(Task):
    name = "mechanisms"
    title = "Drawer, lever, knob, button"
    hint = "Open the drawer, pull the lever, turn the knob, press the button"

    def layout(self, scene_objects):
        return Layout(mechanisms=("drawer", "lever", "knob", "button"))

    def check(self, world):
        items = world.mechanisms.items
        done = sum(m.done for m in items)
        text = " ".join(f"{m.name}{'+' if m.done else '-'}" for m in items)
        return done == len(items), text


TASKS: dict[str, Task] = {t.name: t for t in
                          (Task(), BowlTask(), SortTask(), StackTask(), MechanismTask())}
TASK_NAMES = tuple(TASKS)


def tower_height(positions: list[np.ndarray], surface_z: float,
                 half: float = BLOCK_HALF) -> int:
    """Blocks in the tallest stack that starts on the table."""
    pts = sorted((np.asarray(p) for p in positions), key=lambda p: p[2])
    best = 0
    for base in pts:
        if abs(base[2] - (surface_z + half)) > 0.012:
            continue
        height, top = 1, base
        for p in pts:
            if (abs(p[2] - (top[2] + 2 * half)) < 0.015
                    and np.linalg.norm(p[:2] - top[:2]) < half):
                height, top = height + 1, p
        best = max(best, height)
    return best


def _pos(body: int) -> np.ndarray:
    return np.asarray(pb.getBasePositionAndOrientation(body)[0])


@dataclass
class TaskStatus:
    name: str
    title: str
    hint: str
    elapsed: float
    successes: int
    best_time: float | None
    progress: str
    message: str


class TaskRunner:
    """Times rounds of one task and counts successes."""

    def __init__(self, task: str = "free") -> None:
        if task not in TASKS:
            raise ValueError(f"Unknown task {task!r}; choose from {list(TASKS)}.")
        self.task = TASKS[task]
        self.successes = 0
        self.best_time: float | None = None
        self.round_start = 0.0
        self._won_since: float | None = None
        self._reset_at: float | None = None
        self._message = ""
        self._message_until = 0.0
        self._progress = ""

    def start_round(self, now: float) -> None:
        self.round_start = now
        self._won_since = None
        self._reset_at = None

    def flash(self, text: str, now: float, seconds: float = 1.5) -> None:
        self._message = text
        self._message_until = now + seconds

    def update(self, world, now: float) -> bool:
        """Check the goal; returns True when the scene should be reset for a
        new round (the caller resets, then calls ``start_round``)."""
        if self._reset_at is not None:
            return now >= self._reset_at
        won, self._progress = self.task.check(world)
        if not won:
            self._won_since = None
            return False
        if self._won_since is None:
            self._won_since = now
        if now - self._won_since >= _SETTLE_S:
            took = self._won_since - self.round_start
            self.successes += 1
            if self.best_time is None or took < self.best_time:
                self.best_time = took
            self.flash(f"SUCCESS! {took:.1f} s", now, _CELEBRATE_S)
            self._reset_at = now + _CELEBRATE_S
        return False

    def status(self, now: float) -> TaskStatus:
        end = self._won_since if self._reset_at is not None else now
        return TaskStatus(
            name=self.task.name, title=self.task.title, hint=self.task.hint,
            elapsed=max(0.0, end - self.round_start), successes=self.successes,
            best_time=self.best_time, progress=self._progress,
            message=self._message if now < self._message_until else "",
        )

    def state(self) -> dict:
        return {"task": self.task.name, "successes": self.successes,
                "best_time": self.best_time, "round_start": self.round_start}

    def load_state(self, state: dict) -> None:
        self.successes = state["successes"]
        self.best_time = state["best_time"]
        self.round_start = state["round_start"]
        self._won_since = None
        self._reset_at = None
