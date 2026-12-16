import pytest

from oracle.kinematics import WorldKinematicsEstimator
from oracle.models import ObjectState, WorldState


def snapshot(timestamp: float, x: float | None) -> WorldState:
    objects = ()
    if x is not None:
        objects = (ObjectState("ball", "ball", timestamp, (x, 0.0, 0.0)),)
    return WorldState(timestamp, objects)


def test_first_world_observation_has_no_derived_motion() -> None:
    result = WorldKinematicsEstimator().update(snapshot(0.0, 0.0))
    assert result.objects[0].velocity_mps is None
    assert result.objects[0].acceleration_mps2 is None


def test_constant_world_velocity_produces_zero_acceleration() -> None:
    estimator = WorldKinematicsEstimator()
    estimator.update(snapshot(0.0, 0.0))
    second = estimator.update(snapshot(1.0, 2.0))
    third = estimator.update(snapshot(2.0, 4.0))
    assert second.objects[0].velocity_mps == (2.0, 0.0, 0.0)
    assert third.objects[0].velocity_mps == (2.0, 0.0, 0.0)
    assert third.objects[0].acceleration_mps2 == (0.0, 0.0, 0.0)


def test_world_acceleration_uses_irregular_observation_intervals() -> None:
    estimator = WorldKinematicsEstimator()
    estimator.update(snapshot(0.0, 0.0))
    estimator.update(snapshot(1.0, 1.0))
    result = estimator.update(snapshot(3.0, 9.0))
    assert result.objects[0].velocity_mps == (4.0, 0.0, 0.0)
    assert result.objects[0].acceleration_mps2 == (1.5, 0.0, 0.0)


def test_absent_object_restarts_its_motion_history() -> None:
    estimator = WorldKinematicsEstimator()
    estimator.update(snapshot(0.0, 0.0))
    estimator.update(snapshot(1.0, None))
    reacquired = estimator.update(snapshot(2.0, 20.0))
    assert reacquired.objects[0].velocity_mps is None


def test_world_snapshot_timestamps_must_increase() -> None:
    estimator = WorldKinematicsEstimator()
    estimator.update(snapshot(1.0, 0.0))
    with pytest.raises(ValueError, match="increase strictly"):
        estimator.update(snapshot(1.0, 1.0))


def test_object_coordinate_frame_cannot_change() -> None:
    estimator = WorldKinematicsEstimator()
    first = WorldState(0.0, (ObjectState("ball", "ball", 0.0, (0, 0, 0)),))
    second = WorldState(
        1.0,
        (ObjectState("ball", "ball", 1.0, (1, 0, 0), coordinate_frame="camera"),),
    )
    estimator.update(first)
    with pytest.raises(ValueError, match="coordinate frame"):
        estimator.update(second)
