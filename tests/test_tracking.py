import pytest

from oracle.models import BoundingBox2D, FrameObservation, ObjectObservation
from oracle.tracking import CentroidTracker, TrackConfig


def detection(x: float, label: str = "ball") -> ObjectObservation:
    return ObjectObservation(label, 0.9, BoundingBox2D(x, 10, x + 10, 20))


def frame(index: int, *objects: ObjectObservation) -> FrameObservation:
    return FrameObservation(float(index), index, 200, 100, tuple(objects))


def test_track_id_persists_for_nearby_detection() -> None:
    tracker = CentroidTracker()
    first = tracker.update(frame(0, detection(10)))
    second = tracker.update(frame(1, detection(15)))
    assert first[0].track_id == second[0].track_id
    assert second[0].bbox == BoundingBox2D(15, 10, 25, 20)


def test_distant_detection_starts_new_track() -> None:
    tracker = CentroidTracker(TrackConfig(max_center_distance_px=20))
    first = tracker.update(frame(0, detection(0)))
    second = tracker.update(frame(1, detection(100)))
    assert len(second) == 2
    assert first[0].track_id != second[1].track_id


def test_track_survives_configured_missed_frames() -> None:
    tracker = CentroidTracker(TrackConfig(max_missed_frames=1))
    first = tracker.update(frame(0, detection(10)))
    missed = tracker.update(frame(1))
    assert missed[0].track_id == first[0].track_id
    assert missed[0].missed_frames == 1
    recovered = tracker.update(frame(2, detection(12)))
    assert recovered[0].track_id == first[0].track_id
    assert recovered[0].missed_frames == 0


def test_track_expires_after_missed_frame_limit() -> None:
    tracker = CentroidTracker(TrackConfig(max_missed_frames=1))
    tracker.update(frame(0, detection(10)))
    tracker.update(frame(1))
    expired = tracker.update(frame(2))
    assert expired == ()


def test_different_labels_are_not_associated() -> None:
    tracker = CentroidTracker()
    tracker.update(frame(0, detection(10, "ball")))
    tracks = tracker.update(frame(1, detection(10, "cup")))
    assert len(tracks) == 2
    assert {item.label for item in tracks} == {"ball", "cup"}


def test_frames_must_be_monotonic() -> None:
    tracker = CentroidTracker()
    tracker.update(frame(2, detection(10)))
    with pytest.raises(ValueError, match="increase strictly"):
        tracker.update(frame(1, detection(10)))
