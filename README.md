# Vision-Guided Robot Control

Real-time webcam hand-tracking control for an Allegro Hand simulation.

<p align="center">
  <img src="docs/media/pick_and_place.gif" width="600" alt="The robot hand picks an apple up off a table, carries it and sets it down gently">
</p>
<p align="center">
  <img src="docs/media/grip_slip.gif" width="49%" alt="Loosening the grip makes the apple slide in the hand; squeezing stops it">
  <img src="docs/media/bowl_task.gif" width="49%" alt="Bowl task: the apple is placed in the bowl and the round is won">
</p>

<sub>Pick up and set down &middot; a loose grip slips &middot; the bowl task.
These clips use scripted hand motion instead of a webcam; everything else
(contact grasping, gravity, slip, task checks, HUD) is the real simulation.
Regenerate them with `python docs/make_gifs.py` (needs Pillow).</sub>

The active pipeline is:

```text
webcam hand landmarks -> smoothing -> retargeted hand angles -> Allegro controller -> PyBullet Allegro URDF visualization
```

## Setup

Python 3.10 is recommended on macOS. The visualization is the PyBullet GUI
loading `simulation/assets/allegro/allegro_hand_right.urdf`, matching the
previous commit's black Allegro hand view.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

If `pybullet` fails through pip on macOS, use Conda for that dependency:

```bash
conda create -n robot-control python=3.10 -y
conda activate robot-control
conda install -c conda-forge pybullet -y
python -m pip install opencv-python pyyaml numpy mediapipe pytest ruff
```

## Run

```bash
python main.py
```

Keys (camera window focused):

| Key | Action |
| --- | --- |
| `q` | quit (closing the PyBullet GUI also stops the loop) |
| `r` | send everything back to its starting spot (starts a new task round) |
| `c` | calibrate depth: your hand's current distance becomes the centre |
| `t` | next task (tabletop scene) |
| `d` | start / stop recording a demonstration |

## Grabbing fruit

With `interactive_scene: true` (the default) the hand follows your wrist and an
apple sits on a table in front of it (`scene_mode: tabletop`; set
`scene_mode: floating` for the original zero-g scene where fruit hovers). The view is over your shoulder: the robot hand is
your hand seen from behind, reaching into the scene.

- **Start pose:** palm toward the webcam, fingers up. That points the robot
  palm at the apple. Press `c` once at a comfortable distance.
- **Move** your hand left, right, up and down; the robot hand follows. The
  camera preview is mirrored so it moves the same way.
- **Reach** by moving your hand toward the webcam; pull back to retreat.
- **Turn your wrist** and the robot hand turns with it.
- **Grab** by closing your hand around the apple, the way you would a real one:
  a pinch (thumb against a finger) or a full-hand grip (palm plus two fingers).
  The HUD shows `TOUCHING: thumb + index ...` so you can feel out the grasp,
  then `HOLDING: APPLE`. Brushing it with fingertips does not pick it up.
- **Carry** it anywhere: your fingers stay wrapped on its surface, however
  hard you squeeze.
- **Grip matters:** the pose your fingers had when they closed on the apple
  is "just touching". Relax below it and the apple starts sliding down out
  of your hand and rolling between thumb and fingers (the HUD grip meter goes
  amber, then red: `SLIPPING - squeeze!`); squeeze again and it stops. Let
  it slide about 5 cm and it falls out. Turn this off with `grip_slip: false`.
- **Set it down** by lowering it onto the table and opening your hand. Lower
  it all the way first: the HUD says `Gentle!` for a soft landing and
  `Dropped the apple` if it fell more than a few centimetres. Things that
  fall off the table come back after a moment; `r` puts everything back.

Want more to grab? List them in `config.yaml`:

```yaml
scene_objects: [apple, orange, banana, pear, plum, lemon, green apple]
```

If the hand feels laggy, raise `wrist_beta`; if it jitters when still, lower
`wrist_min_cutoff`. `grasp_release_drop_rad` sets how far your fingers must open from your
tightest grip to let go: lower it if letting go feels sluggish,
raise it if the apple slips out while you carry it. If tracking briefly loses
your hand (motion blur), the apple stays held until your hand is seen again.
`grasp_close_rad` /
`grasp_release_rad` set how far you
must close or open your hand to grab or let go. Control with your right hand,
or set `wrist_hand: left`.

## Tasks

In the tabletop scene, `task` in `config.yaml` (or `t` in game) picks a goal.
The HUD shows the task, a round timer, how many rounds you have won, your
best time and progress. A round is won when everything has been in place,
let go and still for half a second; after a moment the next round starts.

| Task | Goal |
| --- | --- |
| `free` | no goal: `scene_objects` on the table to play with |
| `bowl` | put the apple in the bowl |
| `sort` | red, yellow and green fruit into the basket of their colour |
| `stack` | stack the three blocks into a tower |
| `mechanisms` | open the drawer, pull the lever toward you, turn the knob a quarter turn, press the button |

Mechanisms are fixed to the world by a joint, so you drag them along their
track instead of carrying them. Grab the drawer's bar handle and pull back;
grab the ball on the lever and pull it toward you; pinch the knob and turn
your wrist like a dial; push the button with your fingers or palm. Each turns
green (or stays open) once done.

## Recording demonstrations

Press `d` to start recording and `d` again to stop. Each recording is saved
to `data/sessions/demo_<task>_<time>.jsonl` with the scene's start state and,
for every control tick, the robot command, wrist target, grasp signals, your
hand landmarks, and the result (hand pose, finger angles, object poses,
mechanism positions). Switching task mid-recording starts a new file.

Replay one in the simulator (`--headless` to just check it; it reports how
far the replayed objects end from the recording, normally under a millimetre):

```bash
python -m data.replay data/sessions/demo_bowl_20261210_141500.jsonl
python -m data.replay data/sessions/demo_bowl_20261210_141500.jsonl --speed 0.5
```

Build an imitation-learning dataset (one per task, since each task has its
own objects). Observations are joint angles, palm pose and object poses;
actions are the joint command, wrist target and grasp closure:

```bash
python -m data.dataset data/sessions --task bowl -o data/bowl.npz
```

## Handedness Display

If left/right labels look swapped because your camera preview is mirrored, set:

```yaml
handedness_display: mirrored
```

The default is:

```yaml
handedness_display: mediapipe
```

## Smoothing

The hand was shaky because raw MediaPipe landmarks were previously passed
directly into retargeting. Current smoothing knobs in `config.yaml`:

```yaml
landmark_smoothing_alpha: 0.45
hand_hold_frames: 3
angle_smoothing_alpha: 0.35
angle_deadband_rad: 0.015
angle_max_step_rad: 0.22
```

Lower alpha values are smoother but laggier. Higher values are more responsive
but shakier.

## Tests

```bash
python -m pytest
```
