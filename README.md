# Vision-Guided Robot Control

Real-time webcam hand-tracking control for an Allegro Hand simulation.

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
| `r` | send all fruit back to its starting spot |
| `c` | calibrate depth: your hand's current distance becomes the centre |

## Grabbing fruit

With `interactive_scene: true` (the default) the hand follows your wrist and an
apple floats in front of it. The view is over your shoulder: the robot hand is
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
- **Let go** by opening your hand. The apple floats where you left it; press
  `r` to put it back.

Want more to grab? List them in `config.yaml`:

```yaml
scene_objects: [apple, orange, banana, pear, plum, lemon, green apple]
```

If the hand feels laggy, raise `wrist_beta`; if it jitters when still, lower
`wrist_min_cutoff`. `grasp_close_rad` / `grasp_release_rad` set how far you
must close or open your hand to grab or let go. Control with your right hand,
or set `wrist_hand: left`.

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
