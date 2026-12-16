import pytest

from oracle.models import (
    BoundingBox2D,
    FrameObservation,
    MotionPrediction,
    ObjectObservation,
    ObjectState,
    WorldState,
)


def make_object(timestamp: float = 1.0, object_id: str = "ball") -> ObjectState:
    return ObjectState(
        object_id=object_id,
        label="ball",
        timestamp_s=timestamp,
        position_m=(0.0, 1.0, 0.0),
        velocity_mps=(0.0, -2.0, 0.0),
    )


def test_bounding_box_geometry() -> None:
    box = BoundingBox2D(10, 20, 50, 80)
    assert box.width == 40
    assert box.height == 60
    assert box.center == (30, 50)


def test_bounding_box_rejects_zero_area() -> None:
    with pytest.raises(ValueError, match="positive width"):
        BoundingBox2D(1, 1, 1, 5)


def test_observation_confidence_is_bounded() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        ObjectObservation("ball", 1.1, BoundingBox2D(0, 0, 2, 2))


def test_frame_rejects_box_outside_image() -> None:
    observation = ObjectObservation("ball", 0.9, BoundingBox2D(0, 0, 20, 20))
    with pytest.raises(ValueError, match="exceed frame"):
        FrameObservation(0.0, 0, 10, 10, (observation,))


def test_world_state_requires_matching_timestamps() -> None:
    with pytest.raises(ValueError, match="match the world-state timestamp"):
        WorldState(2.0, (make_object(timestamp=1.0),))


def test_world_state_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="unique"):
        WorldState(1.0, (make_object(), make_object()))


def test_object_state_rejects_non_finite_position() -> None:
    with pytest.raises(ValueError, match="finite"):
        ObjectState("x", "ball", 1.0, (0.0, float("nan"), 0.0))


def test_prediction_requires_future_target() -> None:
    with pytest.raises(ValueError, match="later than source"):
        MotionPrediction("ball", 2.0, 2.0, (0.0, 0.0, 0.0), "constant_velocity")


def test_world_state_rejects_mixed_coordinate_frames() -> None:
    camera_object = ObjectState(
        "camera-object",
        "ball",
        1.0,
        (0.0, 1.0, 0.0),
        coordinate_frame="camera",
    )
    with pytest.raises(ValueError, match="share one coordinate frame"):
        WorldState(1.0, (make_object(), camera_object))
