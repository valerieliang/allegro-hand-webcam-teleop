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

Press `q` in the camera window to exit. Closing the PyBullet GUI also stops the
loop.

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
