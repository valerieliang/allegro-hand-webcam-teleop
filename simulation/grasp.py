"""Grasp assist: lock fruit to the Allegro palm once it is really grasped.

Pure friction grasps are fragile in PyBullet (objects squirt out of a closing
hand, and webcam-tracked fingers are never perfectly steady), so this uses the
usual teleop-sim trick:

  * GRAB when the hand is closing (mean finger flexion above
    ``close_threshold``) AND the object is held the way a real hand holds
    things: a PINCH (thumb opposing at least one finger) or a POWER GRASP
    (palm plus at least two fingers wrapped round it).  Brushing it with
    fingertips, or squashing it with a fist from one side, does not count.
    A fixed constraint then attaches the object to the palm, keeping its
    current relative pose, so it stays exactly where the fingers closed on it.
  * RELEASE when the hand opens again (flexion below ``release_threshold``).
    The gap between the two thresholds is hysteresis, so a jittery hand does
    not drop and re-grab every frame.

On release the hand turns "ghost" for that object until they separate: a held
object always sits slightly inside the closed fingers, and letting the solver
resolve that overlap fires the object off like a bar of soap.
"""

from __future__ import annotations

import pybullet as pb

from simulation.objects import FloatingObject, FloatingObjects

_HOLD_FORCE = 40.0   # N: strong enough to carry fruit, weak enough to stay stable
# A hand part counts as touching within this gap.  Webcam-driven fingers are
# never perfectly placed and the solver keeps contacts slightly apart, so
# exact contact alone makes grabs feel random.
_TOUCH_MARGIN = 0.008   # m


def _link_groups(hand_id: int) -> dict[int, str]:
    """Map link index -> 'palm' / 'index' / 'middle' / 'ring' / 'thumb'."""
    groups = {-1: "palm"}
    for i in range(pb.getNumJoints(hand_id)):
        name = pb.getJointInfo(hand_id, i)[12].decode()      # e.g. link_13.0
        try:
            joint_no = int(float(name.removeprefix("link_").removesuffix("_tip")))
        except ValueError:
            continue
        groups[i] = ("index", "middle", "ring", "thumb")[min(joint_no // 4, 3)]
    return groups


_FINGERS = frozenset({"index", "middle", "ring"})


def is_grasp(groups: set[str]) -> bool:
    """Pinch (thumb + finger) or power grasp (palm + two fingers)."""
    fingers = len(groups & _FINGERS)
    return ("thumb" in groups and fingers >= 1) or ("palm" in groups and fingers >= 2)


class GraspAssist:
    """Attach / detach objects to the hand based on contacts and closure."""

    def __init__(
        self,
        hand_id: int,
        objects: FloatingObjects,
        close_threshold: float = 0.35,
        release_threshold: float = 0.22,
    ) -> None:
        if release_threshold >= close_threshold:
            raise ValueError("release_threshold must be below close_threshold.")
        self._hand = hand_id
        self._objects = objects
        self._close = close_threshold
        self._release = release_threshold
        self._groups = _link_groups(hand_id)
        self._held: dict[int, int] = {}   # object body id -> constraint id
        self._ghosts: set[int] = set()    # just released, not yet separated

    @property
    def held_names(self) -> list[str]:
        names = []
        for body in self._held:
            obj = self._objects.by_body(body)
            if obj is not None:
                names.append(obj.name)
        return names

    def touching_groups(self, body_id: int) -> set[str]:
        """Which parts of the hand currently touch ``body_id``."""
        near = pb.getClosestPoints(self._hand, body_id, _TOUCH_MARGIN)
        return {self._groups[c[3]] for c in near if c[3] in self._groups}

    def update(self, closure: float) -> None:
        """Call once per control tick with the current ``hand_closure``."""
        self._restore_separated_ghosts()
        if closure < self._release:
            self.release_all()
            return
        if closure < self._close:
            return  # inside the hysteresis band: keep whatever is held
        for obj in self._objects.objects:
            if obj.body_id in self._held or obj.body_id in self._ghosts:
                continue
            if is_grasp(self.touching_groups(obj.body_id)):
                self._attach(obj)

    def touching_free_objects(self) -> list[str]:
        """Hand parts touching any object that is not held (for the HUD)."""
        parts: set[str] = set()
        for obj in self._objects.objects:
            if obj.body_id not in self._held:
                parts |= self.touching_groups(obj.body_id)
        order = ("thumb", "index", "middle", "ring", "palm")
        return [p for p in order if p in parts]

    def release_all(self) -> None:
        for body, cid in list(self._held.items()):
            pb.removeConstraint(cid)
            self._set_hand_collision(body, enabled=False)
            self._ghosts.add(body)
            pb.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0])
            obj = self._objects.by_body(body)
            if obj is not None:
                self._objects.release(obj)
        self._held.clear()

    def _restore_separated_ghosts(self) -> None:
        for body in list(self._ghosts):
            # Closest-point queries ignore the collision filter, so this still
            # sees the overlap while collisions are off.
            if not pb.getClosestPoints(self._hand, body, 0.01):
                self._set_hand_collision(body, enabled=True)
                self._ghosts.discard(body)

    def _set_hand_collision(self, body: int, enabled: bool) -> None:
        for link in range(-1, pb.getNumJoints(self._hand)):
            pb.setCollisionFilterPair(self._hand, body, link, -1, int(enabled))

    def _attach(self, obj: FloatingObject) -> None:
        hand_pos, hand_orn = pb.getBasePositionAndOrientation(self._hand)
        obj_pos, obj_orn = pb.getBasePositionAndOrientation(obj.body_id)
        inv_pos, inv_orn = pb.invertTransform(hand_pos, hand_orn)
        rel_pos, rel_orn = pb.multiplyTransforms(inv_pos, inv_orn, obj_pos, obj_orn)
        cid = pb.createConstraint(
            self._hand, -1, obj.body_id, -1, pb.JOINT_FIXED, [0, 0, 0],
            parentFramePosition=rel_pos, childFramePosition=[0, 0, 0],
            parentFrameOrientation=rel_orn,
        )
        pb.changeConstraint(cid, maxForce=_HOLD_FORCE)
        obj.held = True
        self._held[obj.body_id] = cid
