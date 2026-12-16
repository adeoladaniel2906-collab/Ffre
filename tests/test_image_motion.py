from oracle.models import BoundingBox2D
from oracle.tracking import TrackSnapshot
from oracle.image_motion import ImageKinematicsEstimator


def track(x: float, timestamp: float, missed: int = 0) -> TrackSnapshot:
    return TrackSnapshot(
        track_id="track-000001",
        label="ball",
        bbox=BoundingBox2D(x, 10, x + 10, 20),
        last_timestamp_s=timestamp,
        last_frame_index=int(timestamp * 30),
        missed_frames=missed,
    )


def test_first_observation_has_no_velocity_or_acceleration() -> None:
    estimator = ImageKinematicsEstimator()
    result = estimator.update((track(0, 0),))
    assert result[0].center_px == (5, 15)
    assert result[0].velocity_px_s is None
    assert result[0].acceleration_px_s2 is None


def test_constant_image_velocity_has_zero_acceleration() -> None:
    estimator = ImageKinematicsEstimator()
    estimator.update((track(0, 0),))
    second = estimator.update((track(10, 1),))[0]
    third = estimator.update((track(20, 2),))[0]
    assert second.velocity_px_s == (10, 0)
    assert third.velocity_px_s == (10, 0)
    assert third.acceleration_px_s2 == (0, 0)


def test_acceleration_is_estimated_from_velocity_change() -> None:
    estimator = ImageKinematicsEstimator()
    estimator.update((track(0, 0),))
    estimator.update((track(10, 1),))
    result = estimator.update((track(30, 2),))[0]
    assert result.velocity_px_s == (20, 0)
    assert result.acceleration_px_s2 == (10, 0)


def test_missed_track_is_omitted_and_reacquisition_uses_elapsed_time() -> None:
    estimator = ImageKinematicsEstimator()
    estimator.update((track(0, 0),))
    assert estimator.update((track(0, 0, missed=1),)) == ()
    result = estimator.update((track(30, 3),))[0]
    assert result.velocity_px_s == (10, 0)


def test_track_timestamps_must_increase() -> None:
    estimator = ImageKinematicsEstimator()
    estimator.update((track(0, 2),))
    import pytest

    with pytest.raises(ValueError, match="timestamps"):
        estimator.update((track(10, 2),))


def test_expired_tracks_are_removed_from_estimator_history() -> None:
    estimator = ImageKinematicsEstimator()
    estimator.update((track(0, 0),))
    assert len(estimator._history) == 1
    estimator.update(())
    assert estimator._history == {}


def test_duplicate_track_ids_are_rejected() -> None:
    import pytest

    estimator = ImageKinematicsEstimator()
    with pytest.raises(ValueError, match="unique"):
        estimator.update((track(0, 0), track(10, 0)))
