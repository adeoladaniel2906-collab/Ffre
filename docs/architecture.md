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

### Tracking and estimation

Tracking associates detections across frames. Estimation derives position, velocity, and uncertainty while preserving the source observations and coordinate frame.

### Dynamics and simulation

Each model must declare assumptions, units, integration method, and supported operating conditions. The first physical model will be constant-acceleration motion with deterministic numerical tests.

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

## Initial implementation

The first slice provides immutable domain contracts and a small CLI. It deliberately does not pretend to perform visual detection or physical reconstruction yet. Those capabilities will be implemented as independently testable stages.
