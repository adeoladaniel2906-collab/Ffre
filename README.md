# ORACLE

**An open research platform for turning observations of the physical world into structured, testable, predictive models.**

ORACLE is a modular world-understanding and simulation system. It is designed to connect visual observations, object tracking, spatial state estimation, physical reasoning, simulation, and prediction evaluation through explicit, inspectable data contracts.

> Research software, not a claim of general intelligence. Every estimate should carry provenance, units, and uncertainty where available.

## What ORACLE is intended to become

1. **Perception:** ingest images and video and produce timestamped observations.
2. **Tracking:** associate observations over time and maintain persistent object identities.
3. **World state:** represent objects, geometry, coordinate frames, and relationships.
4. **Dynamics:** estimate motion and physical parameters from observations.
5. **Simulation:** run explicit models forward in time.
6. **Evaluation:** compare predictions with later observations and quantify error.
7. **Experimentation:** generate repeatable experiments and preserve their inputs, parameters, and results.

## Engineering principles

- Modular boundaries and versioned data contracts.
- Deterministic core logic wherever possible.
- Explicit SI units and coordinate-frame conventions.
- No silent conversion of unknown values into facts.
- Reproducible experiments with recorded configuration.
- Tests for mathematical invariants and failure cases.
- Optional heavyweight computer-vision dependencies, never required for core data models.

## Current status

The implemented foundation includes validated world-state contracts, optional video ingestion, HSV and YOLO-style ONNX detection, streaming tracking, image-plane and world-space kinematics, pinhole camera projection, multi-view intrinsic camera calibration, known-landmark camera-pose estimation, explicit-depth back-projection, deterministic motion and collision simulation, and prediction evaluation. The core remains dependency-free; OpenCV, NumPy, and ONNX Runtime are optional. Model weights and class labels must be supplied separately. Monocular depth recovery, robust crowded-scene tracking, and multi-body rigid-body physics remain future work.

## Development

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -e ".[dev]"
pytest
oracle --help
```

Install optional video support:

```bash
python -m pip install -e ".[vision]"
oracle video inspect path/to/video.mp4
```

## Project layout

```text
src/oracle/
  models.py       # Core typed world-state contracts
  video.py        # Optional OpenCV video ingestion
  camera.py       # Pinhole projection and calibrated frame transforms
  camera_calibration.py # Optional known-landmark extrinsic estimation
  camera_calibration_intrinsics.py # Multi-view intrinsic calibration
  perception.py   # Detector contract and HSV baseline
  onnx_yolo.py    # Optional YOLOv8-style ONNX detector
  pipeline.py     # Streaming video-to-track pipeline
  tracking.py     # Baseline multi-object association
  image_motion.py # Image-plane kinematics
  kinematics.py   # World-space kinematics
  dynamics.py     # Deterministic motion and sphere simulation
  contacts.py     # Sphere-plane contact mechanics
  evaluation.py   # Prediction error metrics
  cli.py          # Command-line interface
tests/
docs/
  architecture.md
```

## Safety and scope

ORACLE analyzes supplied media and structured observations. It does not infer identity, intent, or sensitive personal attributes. It does not execute untrusted code or upload user media by default.

## License

MIT. See [LICENSE](LICENSE).


## Visual perception baseline

ORACLE exposes a detector protocol and an optional HSV colour-region detector in `oracle.perception`. The baseline accepts uint8 BGR frames, returns bounding-box observations, and reports contour fill ratio as a geometric confidence score. It is intended for controlled, high-contrast footage and synthetic experiments; it is not a general-purpose semantic object recognizer. Install the optional dependencies with `pip install -e '.[vision]'`.


## Video perception and tracking

Run the controlled-colour baseline against a video with:

```bash
oracle video track-color path/to/video.mp4 --hsv-lower 0 120 70 --hsv-upper 10 255 255 --label red-marker --min-area 100 --stride 2
```

The command streams one JSON record per processed frame, followed by a summary containing the detector settings and frame stride for reproducibility. HSV bounds use OpenCV's HSV scale (H 0–179, S/V 0–255). The default interval targets a range of reds; tune it for the lighting and target colour in the recording. This is a measurement baseline, not generic object recognition.


The pipeline also reports image-plane object centers, velocity, and acceleration in pixels and seconds. The first observation for a track has no velocity estimate, and acceleration appears after consecutive velocity estimates. These values are deliberately not presented as metres or world-space physics without camera calibration and scene-scale recovery.


For calibrated setups, `RigidTransform3D` maps camera-local 3D points into a world coordinate frame and back. It validates a proper orthonormal rotation and metric translation. This is a pose transform, not an automatic camera-pose estimator; calibration data must come from a measured or calibrated setup.


The physics baseline also includes a fixed-step sphere-versus-plane experiment through `simulate_sphere_plane`. It combines constant-acceleration integration, penetration correction, and a frictionless restitution impulse, returning the sampled states and contact events. Use small time steps: this baseline does not implement continuous collision detection or rotational dynamics.


`back_project_observation` converts a tracked bounding-box center into a metric `ObjectState` when camera intrinsics, camera pose, and measured optical depth are supplied. This is the explicit bridge from image detections to world coordinates; without depth and calibration, ORACLE keeps observations in pixel space rather than inventing 3D positions.


For objects reconstructed in metric world coordinates, `WorldKinematicsEstimator` derives velocity and acceleration from timestamped `WorldState` snapshots. It supports irregular observation intervals, preserves coordinate-frame labels, and resets history when an object disappears from a snapshot. It does not derive metric motion directly from raw pixels.


Run the built-in bouncing-sphere experiment without extra dependencies:

```bash
oracle simulate bounce --height 2 --radius 0.1 --restitution 0.8 --duration 2
```

The command returns the complete sampled metric states, contact events, model assumptions, run parameters, and a summary as JSON. The parameter record makes the experiment reproducible. Tune the step size for the scene; the solver is discrete and does not provide continuous collision detection.


`oracle inspect world.json` validates the complete document against ORACLE's `WorldState` and `ObjectState` contracts, including timestamps, finite 3D vectors, unique IDs, and a shared coordinate frame. Optional velocity, acceleration, confidence, coordinate frame, and metadata fields are supported.


Compare predictions with later observations using two validated world-state files:

```bash
oracle evaluate predicted.json observed.json
```

The report includes matched-object count, mean position error, RMSE, maximum error, and unmatched IDs. Comparisons are rejected when timestamps or coordinate frames do not agree. A runnable fixture pair is included in `examples/`:

```bash
oracle inspect examples/predicted_world.json
oracle evaluate examples/predicted_world.json examples/observed_world.json
```


Generate a future world-state snapshot from an input file:

```bash
oracle predict examples/predicted_world.json --target-time 2
```

The default acceleration is zero. Supply `--default-acceleration AX AY AZ` when an object lacks an explicit acceleration. The output includes the model assumptions, target time, default acceleration parameters, and a new world-state snapshot; the input file is never modified.


## Model-backed object detection

For a compatible YOLOv8/YOLO11 ONNX export, install the optional runtime and image dependencies:

```bash
python -m pip install -e ".[vision,onnx]"
```

Then provide the ONNX model path and its class names explicitly:

```python
from oracle.onnx_yolo import YOLOv8ONNXDetector
from oracle.pipeline import analyze_video

detector = YOLOv8ONNXDetector("model.onnx", ("person", "ball", "cup"))
for frame_result in analyze_video("clip.mp4", detector, stride=2):
    print(frame_result.observation, frame_result.tracks)
```

The adapter expects raw YOLOv8-style output with four box values plus one score per class. It performs letterboxing, coordinate restoration, confidence filtering, and class-wise non-maximum suppression. ORACLE does not bundle model weights, infer class names, or claim support for every YOLO export variant.


The same adapter is available from the CLI when a compatible ONNX model and JSON class-name array are available:

```bash
oracle video track-onnx path/to/video.mp4 model.onnx --classes classes.json --stride 2
```

`classes.json` must be a JSON array in the exact class-index order used during training/export. The command uses the same streaming tracking and image-motion pipeline as the colour baseline. Its final summary records the model path, class order, input size, thresholds, and stride.


World-state JSON documents follow the versioned contract in `schemas/world-state.v1.schema.json`. `schema_version` may be omitted for legacy v1 documents or set to `1`; unknown versions are rejected by the CLI. Runtime validation additionally enforces unique object IDs, matching snapshot timestamps, and a shared coordinate frame, which JSON Schema cannot express across array items.


### Estimating camera pose from known landmarks

When camera intrinsics are already calibrated and several scene landmarks have known world coordinates, ORACLE can estimate camera extrinsics with OpenCV RANSAC:

```python
from oracle.camera_calibration import estimate_camera_pose

estimate = estimate_camera_pose(
    object_points_world_m,
    image_points_px,
    camera_model,
    distortion_coefficients=intrinsic_result.distortion_coefficients,
)
print(estimate.camera_to_world, estimate.reprojection_rmse_px)
```

This estimates pose only. It does not estimate focal length or lens distortion; pass the coefficients from intrinsic calibration to account for lens distortion. If omitted, zero distortion is assumed. The 3D landmark coordinates must be known in metres.


The contact library also includes a frictionless sphere-sphere impulse solver with inverse-mass penetration correction. It conserves linear momentum for isolated pair collisions and supports a configurable restitution coefficient. Rotational motion, friction, and a general multi-body constraint solver are not implemented.


The dynamics module can also simulate an isolated pair of spheres with `simulate_sphere_pair`. It returns both timestamped trajectories and pair-contact events, using the same constant-acceleration model and inverse-mass contact solver. This is still a two-body translational experiment, not a general multi-body engine.


Run a two-sphere collision experiment from the CLI:

```bash
oracle simulate pair --a-position 0 0 0 --a-velocity 1 0 0 --b-position 1.5 0 0 --b-velocity -1 0 0 --a-radius 0.5 --b-radius 0.5 --restitution 1 --duration 0.4 --step 0.1
```

The command records both trajectories, pair-contact impulses, and all initial parameters in JSON. The shared acceleration defaults to zero; set `--acceleration AX AY AZ` to apply a constant acceleration to both spheres.


## Project policies

- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [MIT license](LICENSE)


## Intrinsic camera calibration

Calibrate a pinhole camera from several views of a target with known 3D point coordinates and measured image-corner coordinates:

```python
from oracle.camera_calibration_intrinsics import calibrate_camera_intrinsics

result = calibrate_camera_intrinsics(
    object_points_m,  # one sequence of metric 3D target points per view
    image_points_px,  # matching measured pixel points per view
    image_size_px=(1920, 1080),
)
print(result.camera.intrinsics)
print(result.distortion_coefficients)
print(result.reprojection_rmse_px)
```

Use at least three views with six or more matching points per view, and move/rotate the calibration target between views. The result includes focal lengths, principal point, distortion coefficients, and reprojection error. The current `CameraModel` is an ideal pinhole model: distortion coefficients are reported separately and are not automatically applied to projections or back-projections. Install OpenCV support with `pip install -e '.[vision]'`.


### Distortion-aware camera geometry

The optional `oracle.camera_distortion` adapter applies calibration distortion coefficients explicitly. Use `project_distorted` to model lens distortion, or `back_project_distorted` / `back_project_distorted_observation` to undistort measured pixels before metric back-projection. Pass the coefficients returned by `calibrate_camera_intrinsics`; do not silently discard them. These functions require the optional vision dependencies. The core `CameraModel` remains an ideal pinhole model, and depth must still be supplied as an explicit measurement.
