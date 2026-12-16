"""Metrics for comparing predicted and observed object positions."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

from oracle.models import ObjectState


@dataclass(frozen=True, slots=True)
class PositionErrorReport:
    matched_objects: int
    mean_error_m: float
    rmse_m: float
    max_error_m: float
    unmatched_prediction_ids: tuple[str, ...]
    unmatched_observation_ids: tuple[str, ...]


def evaluate_positions(
    predicted: tuple[ObjectState, ...],
    observed: tuple[ObjectState, ...],
) -> PositionErrorReport:
    """Compare positions for shared object IDs at one evaluation timestamp.

    Inputs must describe the same timestamp. Objects absent from either side
    are reported separately and are not silently treated as zero-error matches.
    """
    predicted_by_id = {item.object_id: item for item in predicted}
    observed_by_id = {item.object_id: item for item in observed}
    if len(predicted_by_id) != len(predicted):
        raise ValueError("Predicted object IDs must be unique")
    if len(observed_by_id) != len(observed):
        raise ValueError("Observed object IDs must be unique")

    if predicted and observed:
        predicted_times = {item.timestamp_s for item in predicted}
        observed_times = {item.timestamp_s for item in observed}
        if len(predicted_times) != 1 or len(observed_times) != 1:
            raise ValueError("Each input collection must contain one timestamp")
        if predicted_times != observed_times:
            raise ValueError("Predictions and observations must share a timestamp")

    shared_ids = sorted(predicted_by_id.keys() & observed_by_id.keys())
    for object_id in shared_ids:
        if (
            predicted_by_id[object_id].coordinate_frame
            != observed_by_id[object_id].coordinate_frame
        ):
            raise ValueError(
                f"Coordinate frame mismatch for object {object_id!r}"
            )
    errors = [
        sqrt(sum(
            (predicted_by_id[key].position_m[i] - observed_by_id[key].position_m[i]) ** 2
            for i in range(3)
        ))
        for key in shared_ids
    ]

    if errors:
        mean_error = sum(errors) / len(errors)
        rmse = sqrt(sum(error * error for error in errors) / len(errors))
        maximum = max(errors)
    else:
        mean_error = rmse = maximum = 0.0

    return PositionErrorReport(
        matched_objects=len(shared_ids),
        mean_error_m=mean_error,
        rmse_m=rmse,
        max_error_m=maximum,
        unmatched_prediction_ids=tuple(sorted(predicted_by_id.keys() - observed_by_id.keys())),
        unmatched_observation_ids=tuple(sorted(observed_by_id.keys() - predicted_by_id.keys())),
    )
