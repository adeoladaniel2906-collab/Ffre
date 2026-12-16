from __future__ import annotations

import pytest

from oracle.models import BoundingBox2D, ObjectObservation
from oracle.perception import Detector, HSVColorDetector, HSVRange


def _vision_libraries():
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    return np, cv2


def test_detector_protocol_accepts_a_simple_detector() -> None:
    class StubDetector:
        def detect(self, image: object) -> tuple[ObjectObservation, ...]:
            return (
                ObjectObservation("target", 1.0, BoundingBox2D(1, 2, 5, 8)),
            )

    detector: Detector = StubDetector()
    assert detector.detect(object())[0].label == "target"


def test_hsv_detector_finds_a_red_region_and_reports_pixel_bounds() -> None:
    np, _ = _vision_libraries()
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    image[20:50, 30:70] = (0, 0, 255)
    detector = HSVColorDetector(
        HSVRange((0, 200, 200), (10, 255, 255)),
        label="red-marker",
        min_area_px=100,
    )

    observations = detector.detect(image)

    assert len(observations) == 1
    item = observations[0]
    assert item.label == "red-marker"
    assert item.bbox == BoundingBox2D(30, 20, 70, 50)
    assert 0 < item.confidence <= 1


def test_detector_filters_regions_below_minimum_area() -> None:
    np, _ = _vision_libraries()
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    image[5:10, 5:10] = (0, 0, 255)
    detector = HSVColorDetector(
        HSVRange((0, 200, 200), (10, 255, 255)),
        min_area_px=100,
    )
    assert detector.detect(image) == ()


def test_detector_rejects_unsupported_image_shapes_and_types() -> None:
    np, _ = _vision_libraries()
    images = (
        np.zeros((20, 20), dtype=np.uint8),
        np.zeros((20, 20, 4), dtype=np.uint8),
        np.zeros((20, 20, 3), dtype=np.float32),
    )
    detector = HSVColorDetector(HSVRange((0, 0, 0), (179, 255, 255)))
    for image in images:
        with pytest.raises(ValueError):
            detector.detect(image)


def test_detector_rejects_invalid_hsv_ranges() -> None:
    with pytest.raises(ValueError, match="lower bound"):
        HSVRange((20, 0, 0), (10, 255, 255))


def test_detector_rejects_invalid_area_and_confidence() -> None:
    bounds = HSVRange((0, 0, 0), (179, 255, 255))
    with pytest.raises(ValueError, match="area"):
        HSVColorDetector(bounds, min_area_px=0)
    with pytest.raises(ValueError, match="confidence"):
        HSVColorDetector(bounds, min_confidence=1.1)
