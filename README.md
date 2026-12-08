# Hand Gesture Recognition System

A computer vision mini-project (academic year 2023–24) that identifies selected static, single-hand gestures from a webcam and displays their predicted labels in real time. The original results show peace and thumbs up gestures.

## Technology stack

- Python, OpenCV, MediaPipe Hands
- TensorFlow / Keras, NumPy

## How it works

```text
Webcam → mirrored RGB frame → MediaPipe hand landmarks
       → pretrained Keras gesture classifier → label overlay
```

MediaPipe detects 21 hand landmarks. The classifier receives two-dimensional coordinates in the same convention used in the original code screenshots, predicts a class, and overlays the label and hand skeleton. Press Q or Esc to exit.

## Getting started (Windows)

Use 64-bit Python 3.10 or 3.11. From the repository folder in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Obtain the original `mp_hand_gesture` model and `gesture.names` labels and place them in `models/`. They are **not included** in the report or this repository. See [model setup](models/README.md).

```powershell
.\.venv\Scripts\python.exe hand_gesture_detection.py
```

For a different webcam, add `--camera 1`. The dependency versions are suggested for compatibility with legacy Keras SavedModel loading and MediaPipe Solutions; they have not been tested with the original model in this environment.

## Repository structure

```text
hand_gesture_detection.py   Reconstructed webcam inference code
requirements.txt           Python dependencies
models/README.md            Required model and class labels
.gitignore                  Local environments and model files
```

## Scope and limitations

The report's narrative describes a MATLAB/PCA and Euclidean-distance ASL approach, while its actual code screenshots use Python, MediaPipe and a pretrained Keras model. This repository reconstructs the latter. The report also mentions approximately 98% accuracy under favorable conditions, but no evaluation data or reproducible benchmark is available; this figure is not claimed for the Python implementation. The demonstrated gestures do not establish full ASL translation capability.

The original model, class-label file, complete dataset and training code were not supplied. Only syntax and command-line checks have been performed on the reconstructed script; webcam inference has not been verified. Minor improvements include camera error handling, configurable paths and reliable cleanup.

## Credits

Academic group project, Department of Computer Science & Engineering (AI & ML), M.H. Saboo Siddik College of Engineering, University of Mumbai. See the original report for team and supervisor attribution. No new license is assigned because rights to the original code and model have not been established.
