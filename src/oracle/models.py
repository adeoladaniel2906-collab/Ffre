"""Core, dependency-free data contracts for ORACLE.

Coordinates use right-handed Cartesian frames and SI units by convention.
The core deliberately avoids computer-vision dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any


Vector3 = tuple[float, float, float]


def _validate_vector(name: str, value: Vector3) -> None:
    if len(value) != 3:
        raise ValueError(f"{name} must contain exactly three coordinates")
    if not all(isfinite(component) for component in value):
        raise ValueError(f"{name} coordinates must be finite")


@dataclass(frozen=True, slots=True)
class BoundingBox2D:
    """Image-space box in pixel coordinates, using [x_min, y_min, x_max, y_max]."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        values = (self.x_min, self.y_min, self.x_max, self.y_max)
        if not all(isfinite(value) for value in values):
            raise ValueError("Bounding-box coordinates must be finite")
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("Bounding box must have positive width and height")

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2)


@dataclass(frozen=True, slots=True)
class ObjectObservation:
    """A detector's observation of one object in one frame."""

    label: str
    confidence: float
    bbox: BoundingBox2D
    detector_id: str | None = None

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("Observation label cannot be empty")
        if not isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Confidence must be finite and between 0 and 1")


@dataclass(frozen=True, slots=True)
class FrameObservation:
    """Observations extracted from a single media frame."""

    timestamp_s: float
    frame_index: int
    width_px: int
    height_px: int
    objects: tuple[ObjectObservation, ...] = ()

    def __post_init__(self) -> None:
        if not isfinite(self.timestamp_s) or self.timestamp_s < 0:
            raise ValueError("Timestamp must be finite and non-negative")
        if self.frame_index < 0:
            raise ValueError("Frame index must be non-negative")
        if self.width_px <= 0 or self.height_px <= 0:
            raise ValueError("Frame dimensions must be positive")
        for item in self.objects:
            if item.bbox.x_min < 0 or item.bbox.y_min < 0:
                raise ValueError("Bounding box cannot begin outside the frame")
            if item.bbox.x_max > self.width_px or item.bbox.y_max > self.height_px:
                raise ValueError("Bounding box cannot exceed frame dimensions")


@dataclass(frozen=True, slots=True)
class ObjectState:
    """Estimated physical state for a persistent object at a given time.

    Position is in metres, velocity in metres/second, and acceleration in
    metres/second squared, expressed in the declared coordinate frame.
    """

    object_id: str
    label: str
    timestamp_s: float
    position_m: Vector3
    velocity_mps: Vector3 | None = None
    acceleration_mps2: Vector3 | None = None
    confidence: float = 1.0
    coordinate_frame: str = "world"

    def __post_init__(self) -> None:
        if not self.object_id.strip() or not self.label.strip():
            raise ValueError("Object ID and label cannot be empty")
        if not isfinite(self.timestamp_s) or self.timestamp_s < 0:
            raise ValueError("Timestamp must be finite and non-negative")
        _validate_vector("position_m", self.position_m)
        if self.velocity_mps is not None:
            _validate_vector("velocity_mps", self.velocity_mps)
        if self.acceleration_mps2 is not None:
            _validate_vector("acceleration_mps2", self.acceleration_mps2)
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be finite and between 0 and 1")
        if not self.coordinate_frame.strip():
            raise ValueError("Coordinate frame cannot be empty")


@dataclass(frozen=True, slots=True)
class WorldState:
    """Immutable snapshot of the modeled environment."""

    timestamp_s: float
    objects: tuple[ObjectState, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isfinite(self.timestamp_s) or self.timestamp_s < 0:
            raise ValueError("Timestamp must be finite and non-negative")
        ids = [obj.object_id for obj in self.objects]
        if len(ids) != len(set(ids)):
            raise ValueError("Object IDs must be unique within a world state")
        if any(obj.timestamp_s != self.timestamp_s for obj in self.objects):
            raise ValueError("All object states must match the world-state timestamp")
        coordinate_frames = {obj.coordinate_frame for obj in self.objects}
        if len(coordinate_frames) > 1:
            raise ValueError("All objects in a world state must share one coordinate frame")


@dataclass(frozen=True, slots=True)
class MotionPrediction:
    """Predicted position at a future time, with explicit model provenance."""

    object_id: str
    source_timestamp_s: float
    target_timestamp_s: float
    predicted_position_m: Vector3
    model_name: str
    assumptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.target_timestamp_s <= self.source_timestamp_s:
            raise ValueError("Prediction target must be later than source time")
        _validate_vector("predicted_position_m", self.predicted_position_m)
        if not self.model_name.strip():
            raise ValueError("Prediction model name cannot be empty")
