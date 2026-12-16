from __future__ import annotations

from dataclasses import dataclass

import pytest

from oracle.models import BoundingBox2D, ObjectObservation
from oracle.perception import Detector
from oracle.pipeline import analyze_frames
from oracle.tracking import CentroidTracker, TrackConfig
from oracle.video import VideoFrame


@dataclass
class FakeImage:
    marker: int


class MovingMarkerDetector:
    def detect(self, image: FakeImage) -> tuple[ObjectObservation, ...]:
        x = float(image.marker)
        return (ObjectObservation("marker", 0.9, BoundingBox2D(x, 5, x + 10, 15)),)


def frames() -> list[VideoFrame]:
    return [
        VideoFrame(i, i / 30, 100, 50, FakeImage(x))
        for i, x in enumerate((10, 12, 14))
    ]


def test_pipeline_connects_frame_detection_and_tracking() -> None:
    results = list(analyze_frames(frames(), MovingMarkerDetector()))

    assert len(results) == 3
    assert [item.observation.frame_index for item in results] == [0, 1, 2]
    assert [len(item.observation.objects) for item in results] == [1, 1, 1]
    ids = [item.tracks[0].track_id for item in results]
    assert ids == ["track-000001"] * 3
    assert results[-1].tracks[0].bbox == BoundingBox2D(14, 5, 24, 15)
    assert results[0].motion[0].velocity_px_s is None
    assert results[1].motion[0].velocity_px_s == (2 * 30, 0)
    assert results[2].motion[0].velocity_px_s == (2 * 30, 0)


def test_pipeline_preserves_empty_detection_frames_for_track_lifecycle() -> None:
    class IntermittentDetector:
        def detect(self, image: FakeImage) -> tuple[ObjectObservation, ...]:
            if image.marker == 12:
                return ()
            return MovingMarkerDetector().detect(image)

    tracker = CentroidTracker(TrackConfig(max_missed_frames=1))
    results = list(analyze_frames(frames(), IntermittentDetector(), tracker))
    assert results[1].observation.objects == ()
    assert results[1].tracks[0].missed_frames == 1
    assert results[2].tracks[0].track_id == results[0].tracks[0].track_id
    assert results[2].tracks[0].missed_frames == 0


def test_pipeline_rejects_detection_outside_frame_bounds() -> None:
    class BadDetector:
        def detect(self, image: FakeImage) -> tuple[ObjectObservation, ...]:
            return (ObjectObservation("bad", 1, BoundingBox2D(90, 5, 110, 15)),)

    with pytest.raises(ValueError, match="exceed frame"):
        list(analyze_frames(frames()[:1], BadDetector()))


def test_pipeline_accepts_protocol_implementation() -> None:
    assert isinstance(MovingMarkerDetector(), Detector)
