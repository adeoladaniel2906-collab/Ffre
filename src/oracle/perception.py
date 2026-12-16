"""Optional, explainable image-space perception baselines.

The HSV detector finds connected regions inside a configured colour interval.
It is useful for controlled footage and synthetic experiments, not semantic
object recognition. NumPy and OpenCV are imported only when detection runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Protocol, runtime_checkable

from oracle.models import ObjectObservation


@runtime_checkable
class Detector(Protocol):
    """Common interface for detectors that consume one decoded BGR frame."""

    def detect(self, image: Any) -> tuple[ObjectObservation, ...]:
        """Return image-space observations for the supplied frame."""


@dataclass(frozen=True, slots=True)
class HSVRange:
    """Inclusive OpenCV HSV bounds (H: 0..179, S/V: 0..255)."""

    lower: tuple[int, int, int]
    upper: tuple[int, int, int]

    def __post_init__(self) -> None:
        if len(self.lower) != 3 or len(self.upper) != 3:
            raise ValueError("HSV bounds must contain exactly three values")
        limits = (180, 256, 256)
        for low, high, limit in zip(self.lower, self.upper, limits, strict=True):
            if not 0 <= low < limit or not 0 <= high < limit:
                raise ValueError("HSV values are outside OpenCV's valid ranges")
            if low > high:
                raise ValueError("Each HSV lower bound must be <= its upper bound")


@dataclass(frozen=True, slots=True)
class HSVColorDetector:
    """Detect connected colour regions using a fixed HSV interval.

    Confidence is the contour's fill ratio inside its axis-aligned bounding box.
    This is a geometric quality score, not a probability of semantic identity.
    """

    hsv_range: HSVRange
    label: str = "coloured-object"
    min_area_px: float = 100.0
    min_confidence: float = 0.0

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("Detector label cannot be empty")
        if not isfinite(self.min_area_px) or self.min_area_px <= 0:
            raise ValueError("Minimum contour area must be finite and positive")
        if not isfinite(self.min_confidence) or not 0 <= self.min_confidence <= 1:
            raise ValueError("Minimum confidence must be between 0 and 1")

    def detect(self, image: Any) -> tuple[ObjectObservation, ...]:
        """Find qualifying connected regions in a uint8 BGR image."""
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError(
                "Colour detection requires the optional vision dependencies. "
                "Install with: pip install -e '.[vision]'"
            ) from exc

        frame = np.asarray(image)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image")
        if frame.shape[0] <= 0 or frame.shape[1] <= 0:
            raise ValueError("Image dimensions must be positive")
        if frame.dtype != np.uint8:
            raise ValueError("Expected an 8-bit unsigned BGR image")

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.asarray(self.hsv_range.lower, dtype=np.uint8),
            np.asarray(self.hsv_range.upper, dtype=np.uint8),
        )
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        height, width = frame.shape[:2]
        found: list[ObjectObservation] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area_px:
                continue
            x, y, box_width, box_height = cv2.boundingRect(contour)
            if box_width <= 0 or box_height <= 0:
                continue
            confidence = min(1.0, area / float(box_width * box_height))
            if confidence < self.min_confidence:
                continue
            from oracle.models import BoundingBox2D

            found.append(
                ObjectObservation(
                    label=self.label,
                    confidence=confidence,
                    bbox=BoundingBox2D(
                        float(x),
                        float(y),
                        float(x + box_width),
                        float(y + box_height),
                    ),
                )
            )

        found.sort(key=lambda item: (item.bbox.y_min, item.bbox.x_min))
        return tuple(found)
