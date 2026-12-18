# ORACLE architecture

## Mission

ORACLE turns media-derived observations into explicit world-state estimates, runs models against those estimates, and evaluates predictions against subsequent evidence.

The system is intentionally layered. Perception is not allowed to silently define physical truth; it produces observations. Tracking proposes identity continuity. State estimation converts measurements into estimates with provenance. Dynamics and simulation consume those estimates and state their assumptions.

## Planned data flow

```text
Images / Video / Sensor Data
          |
          v
   Ingestion Adapters
          |
          v
   Perception Adapters -----> Detection Evidence
          |                         |
          v                         v
     Tracking <--------------- Association
          |
          v
   State Estimation
          |
          v
     World State
          |
          +-----------> Dynamics Estimation
          |                    |
          v                    v
      Simulator <--------- Model Parameters
          |
          v
   Predictions / Events
          |
          v
   Evaluation against later observations
```

## Architectural boundaries

### Core domain

Dependency-free Python types for observations, tracked objects, world states, predictions, coordinate frames, and physical quantities. Domain objects validate basic invariants at construction.

### Adapters

Media decoding, image processing, object detectors, and sensor integrations live behind adapters. Optional dependencies must not leak into the core package.

### Video ingestion

The optional OpenCV adapter reports stream metadata and yields decoded frames with their original frame indices, timestamps, and dimensions. A configurable stride reduces downstream processing without changing source timing. The adapter decodes sequentially and releases its capture on completion or failure. Install video support with `pip install -e ".[vision]"`. Decoder-reported FPS and frame counts are metadata, not guaranteed ground truth for variable-frame-rate or damaged files. Frame extraction is not object detection or scene understanding.

### Tracking and estimation

The current centroid tracker performs deterministic, one-to-one, label-gated nearest-centroid association with a configurable distance gate and missed-frame lifetime. It is a baseline, not a robust identity tracker: occlusion, crossing trajectories, camera motion, and crowded scenes require stronger association and motion models.

Estimation derives position, velocity, and uncertainty while preserving the source observations and coordinate frame.

### Camera geometry

The pinhole camera model projects camera-frame metric points into continuous pixel coordinates and back-projects pixels when optical depth is known. Intrinsic calibration estimates focal lengths, principal point, and lens distortion from multiple views of a target with known metric geometry. Extrinsic pose estimation remains a separate operation using known world landmarks. A pixel alone does not determine metric depth.

### Contact mechanics

The first contact primitive resolves a sphere against an infinite static plane using a frictionless normal impulse and positional penetration correction. It is not a general rigid-body engine and does not yet model angular velocity, friction, multiple simultaneous contacts, or continuous collision detection.

### Dynamics and simulation

Each model must declare assumptions, units, integration method, and supported operating conditions. The first physical model is constant-acceleration motion with deterministic numerical tests.

### Evaluation

Predictions are stored separately from observations. Evaluation reports error metrics and must not rewrite the original evidence.

## Coordinate and unit conventions

- SI units are the default for physical quantities.
- Image coordinates are pixels with origin at the top-left, x increasing rightward and y increasing downward.
- World coordinates use a right-handed Cartesian frame.
- Every spatial estimate identifies its coordinate frame.
- Time is represented as seconds from the start of an experiment unless an adapter explicitly records an absolute clock.
- Unknown scale must remain unknown. Pixel coordinates must not be presented as metres without calibration.

## Reliability principles

- Validate inputs at boundaries.
- Preserve raw observations and derived estimates separately.
- Make transformations reproducible.
- Record model names, versions, parameters, and assumptions.
- Test invariants, numerical edge cases, and failure paths.
- Prefer deterministic baselines before learned models.
- Never claim a physical quantity is measured when it is only inferred.

## Implemented foundation

The current implementation provides validated domain contracts, optional video decoding, an HSV detector, streaming perception and centroid tracking, image-plane and world-space kinematics, pinhole projection with calibrated rigid transforms, explicit-depth observation back-projection, deterministic motion prediction, fixed-step sphere-plane simulation, coordinate-frame-aware evaluation, and CLI experiments. It deliberately does not claim general semantic video understanding, automatic calibration, monocular depth recovery, or general-purpose rigid-body simulation.


## Perception boundary

Perception implementations consume decoded BGR frames and emit `ObjectObservation` values in pixel coordinates. The dependency-free `Detector` protocol keeps model-backed detectors replaceable. The initial optional HSV baseline uses configured colour bounds, external contours, a minimum area gate, and contour fill ratio. That score describes geometry only; it is not a calibrated probability or semantic identity. Detector output can feed the existing `FrameObservation` and tracker contracts. General object recognition, automatic semantic recognition and monocular 3D reconstruction remain separate future capabilities.


## Streaming perception pipeline

`oracle.pipeline` composes the video decoder, a `Detector`, frame-level observation validation, and the centroid tracker. It streams one `ProcessedFrame` at a time rather than retaining an entire video in memory. Every decoded frame, including frames with zero detections, reaches the tracker so missed-frame and expiration rules remain meaningful. The `video track-color` CLI exposes the HSV baseline and emits newline-delimited JSON observations plus a final aggregate summary.


## Image-plane kinematics

`ImageKinematicsEstimator` derives per-track center, velocity, and acceleration from timestamped track observations. Units remain px, px/s, and px/s². It skips temporarily missed tracks and uses elapsed observation time on reacquisition. These measurements must not be interpreted as world-space physical quantities until camera calibration, perspective handling, and scene scale are available.


## Coordinate-frame transforms

`RigidTransform3D` maps camera-local points into the world frame using a proper orthonormal 3x3 rotation and a translation in metres. The inverse uses the rotation transpose. It rejects non-finite values, non-orthonormal matrices, and reflections. This provides a deterministic coordinate-frame conversion once extrinsics are known. `CameraModel.project_world` and `back_project_world` compose this pose with pinhole projection and depth-based back-projection. The system does not estimate scene scale or depth from ordinary monocular footage.


## Coupled sphere-plane simulation

`simulate_sphere_plane` composes the constant-acceleration integrator with the static-plane contact solver. Each fixed time step advances the sphere, resolves penetration and normal velocity, then records the resulting state and any contact event. The solver is frictionless and translational; discrete sampling can miss fast collisions at large time steps. Continuous collision detection, angular motion, and multi-body contacts are not claimed.


## Observation-to-world conversion

`back_project_observation` uses the center of a tracked bounding box, calibrated pinhole intrinsics, a known camera-to-world pose, and an explicit optical-depth measurement to produce an `ObjectState` in metres. The function preserves the detector label and confidence and requires a caller-provided persistent object ID. It does not estimate depth from box size or claim monocular metric reconstruction.


## World-space kinematics

`WorldKinematicsEstimator` consumes strictly increasing `WorldState` snapshots and computes per-object velocity and acceleration using elapsed timestamps. It refuses coordinate-frame changes within a track and discards history for objects absent from a snapshot, so reacquisition starts without fabricated velocity. The estimator operates only on metric positions already expressed in a consistent coordinate frame.


Prediction evaluation compares only shared object IDs at the same timestamp and in the same coordinate frame. Unmatched IDs are reported explicitly; coordinate-frame mismatches are rejected rather than producing numerically plausible but physically meaningless errors.


The CLI exposes the sphere-plane baseline as `oracle simulate bounce`. It runs without the optional vision extra and emits the full sampled trajectory and contact-event records as JSON, making the deterministic physics core directly inspectable.


A `WorldState` is a single-frame snapshot: every contained object must share the snapshot timestamp and coordinate frame. Camera-relative detections must be transformed before they are combined with world-frame objects or passed to world-space dynamics.


The `oracle inspect` command constructs validated domain objects from JSON rather than checking only top-level keys. It therefore enforces object-level vector, timestamp, identity, and shared-frame invariants at the CLI boundary.


The `oracle evaluate` command loads both files through the same domain validation path as `oracle inspect`, then emits position-error metrics and unmatched IDs. It refuses to compare snapshots with incompatible timestamps or coordinate frames.


The `oracle predict` command advances each object in a validated world snapshot with the constant-acceleration model. It emits a new timestamped snapshot, model name, and assumptions without modifying the source document. The target timestamp must be later than the source snapshot, including when the world contains no objects.


## Model-backed detector adapter

`YOLOv8ONNXDetector` is an optional adapter for raw YOLOv8/YOLO11-style ONNX detection heads. It expects one batch of `4 + class_count` channels (center-x, center-y, width, height, and class scores), uses letterbox preprocessing, restores boxes to original image coordinates, filters by confidence, and applies deterministic class-wise NMS. Class names and model weights are explicit inputs. The adapter does not claim compatibility with exports that include an objectness channel, end-to-end NMS outputs, segmentation heads, or arbitrary ONNX layouts. Install `onnxruntime` alongside the `vision` extra to use it.


The CLI's `oracle video track-onnx` command accepts a model path and a JSON array of class names, then routes decoded frames through the same streaming detector, tracker, and image-kinematics pipeline used by the HSV baseline. ONNX Runtime is loaded only when this command or the detector is actually used.


## World-state schema versioning

The external JSON contract is defined in `schemas/world-state.v1.schema.json`. CLI inputs may omit `schema_version` for legacy v1 compatibility or declare version `1`; unsupported versions are rejected. Domain constructors enforce cross-object invariants such as unique IDs, common timestamps, and a common coordinate frame that are not expressible in the schema alone.


## Camera extrinsic estimation

`estimate_camera_pose` uses OpenCV PnP RANSAC to estimate a camera-to-world rigid transform from known metric 3D landmarks and corresponding image pixels. Intrinsics remain caller-supplied. Optional distortion coefficients from intrinsic calibration are applied during both RANSAC and reprojection evaluation; if omitted, zero distortion is assumed. The estimate reports inlier count and reprojection RMSE, and fails when too few reliable correspondences remain. It does not solve monocular scale or automatically calibrate the intrinsic matrix.


## Sphere-sphere contact

`resolve_sphere_sphere_contact` handles pairwise spherical contact using inverse-mass-weighted positional correction and a frictionless normal impulse. For isolated pair interactions it conserves linear momentum and applies restitution. It is a primitive, not a complete multi-body solver: no friction, spin, angular inertia, persistent contact manifold, or iterative constraint resolution is included.


`simulate_sphere_pair` advances two objects with a shared constant-acceleration model and resolves pair contacts at each fixed step. It requires distinct IDs, matching initial timestamps, and a shared coordinate frame. It records both trajectories and collision impulses, but does not handle a third body or rotational dynamics.


The CLI exposes this pair experiment as `oracle simulate pair`, emitting both sampled trajectories and the run parameters. It remains a two-sphere translational simulation; adding more bodies would require a broad-phase collision stage and iterative contact constraint solver rather than simply repeating pair calls in arbitrary order.


## Intrinsic camera calibration

`calibrate_camera_intrinsics` estimates pinhole intrinsics and lens-distortion coefficients from multiple views of corresponding metric 3D target points and measured image pixels. Each view must contain at least six correspondences, and at least three views are required. OpenCV performs the calibration; the adapter validates dimensions, correspondence counts, finite values, and image bounds before calling it. The result reports reprojection RMSE and preserves distortion coefficients separately. The current `CameraModel` remains an ideal pinhole model and does not apply lens-distortion correction, so callers must not discard or assume correction from those coefficients.


## Lens-distortion-aware projection

The optional `oracle.camera_distortion` adapter uses calibrated OpenCV distortion coefficients for forward projection and inverse pixel correction. Callers must pass coefficients explicitly, typically from `calibrate_camera_intrinsics`. The adapter provides distortion-aware observation back-projection into a known world frame, but still requires explicit optical depth and a known camera pose. This keeps lens correction separate from the dependency-free ideal pinhole model and prevents a calibration result from being mistaken for automatic depth recovery.
