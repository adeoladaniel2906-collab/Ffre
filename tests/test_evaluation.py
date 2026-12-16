import pytest

from oracle.evaluation import evaluate_positions
from oracle.models import ObjectState


def state(object_id: str, position: tuple[float, float, float]) -> ObjectState:
    return ObjectState(object_id, "object", 2.0, position)


def test_position_metrics() -> None:
    predicted = (state("a", (1.0, 0.0, 0.0)), state("b", (0.0, 2.0, 0.0)))
    observed = (state("a", (0.0, 0.0, 0.0)), state("b", (0.0, 0.0, 0.0)))
    report = evaluate_positions(predicted, observed)
    assert report.matched_objects == 2
    assert report.mean_error_m == pytest.approx(1.5)
    assert report.rmse_m == pytest.approx((2.5) ** 0.5)
    assert report.max_error_m == pytest.approx(2.0)


def test_unmatched_ids_are_reported() -> None:
    predicted = (state("predicted-only", (0, 0, 0)),)
    observed = (state("observed-only", (0, 0, 0)),)
    report = evaluate_positions(predicted, observed)
    assert report.matched_objects == 0
    assert report.unmatched_prediction_ids == ("predicted-only",)
    assert report.unmatched_observation_ids == ("observed-only",)


def test_evaluation_rejects_different_timestamps() -> None:
    predicted = (state("a", (0, 0, 0)),)
    observed = (ObjectState("a", "object", 3.0, (0, 0, 0)),)
    with pytest.raises(ValueError, match="share a timestamp"):
        evaluate_positions(predicted, observed)


def test_evaluation_rejects_mismatched_coordinate_frames() -> None:
    predicted = (state("a", (1.0, 0.0, 0.0)),)
    observed = (
        ObjectState("a", "object", 2.0, (1.0, 0.0, 0.0), coordinate_frame="camera"),
    )
    with pytest.raises(ValueError, match="Coordinate frame mismatch"):
        evaluate_positions(predicted, observed)
