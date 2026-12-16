# Contributing to ORACLE

ORACLE is an experimental, modular research codebase. Contributions should preserve explicit contracts and avoid claiming capabilities that have not been measured.

## Development setup

Use Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
ruff check .
```

For video, image perception, camera-pose estimation, and ONNX detection:

```bash
python -m pip install -e ".[dev,vision,onnx]"
pytest
ruff check .
```

The standard test suite must remain runnable without NumPy, OpenCV, or ONNX Runtime. Tests requiring optional dependencies should skip cleanly when those dependencies are absent.

## Engineering rules

- Keep the deterministic core independent of heavyweight computer-vision packages.
- Use metres, seconds, pixels, and explicit coordinate-frame names.
- Preserve source timestamps and frame indices.
- Reject incompatible timestamps and coordinate frames instead of silently comparing them.
- Make assumptions, confidence semantics, and model limitations explicit.
- Prefer synthetic fixtures and deterministic tests over bundled media or large model weights.
- Do not commit credentials, private media, downloaded model weights, or generated datasets without a clear licensing and provenance review.
- New detector implementations should satisfy the `Detector` protocol and return validated `ObjectObservation` values.
- Changes to public data contracts require schema and documentation updates.

## Pull requests

Include the problem being solved, the design boundary, tests run, and known limitations. A green test suite is necessary but does not by itself prove real-world model accuracy.
