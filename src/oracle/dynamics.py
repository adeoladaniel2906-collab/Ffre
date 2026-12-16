"""Deterministic baseline motion models."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from oracle.models import MotionPrediction, ObjectState


Vector3 = tuple[float, float, float]


def _finite_vector(value: Vector3, name: str) -> None:
    if len(value) != 3 or not all(isfinite(v) for v in value):
        raise ValueError(f"{name} must contain three finite values")


@dataclass(frozen=True, slots=True)
class ConstantAccelerationModel:
    """Newtonian point-motion baseline in a single Cartesian coordinate frame."""

    default_acceleration_mps2: Vector3 = (0.0, 0.0, 0.0)
    name: str = "constant_acceleration"

    def __post_init__(self) -> None:
        _finite_vector(self.default_acceleration_mps2, "default_acceleration_mps2")
        if not self.name.strip():
            raise ValueError("Model name cannot be empty")

    def predict(self, state: ObjectState, target_timestamp_s: float) -> MotionPrediction:
        """Predict position at target time without mutating the source state."""
        if not isfinite(target_timestamp_s) or target_timestamp_s <= state.timestamp_s:
            raise ValueError("Target timestamp must be finite and later than state timestamp")

        dt = target_timestamp_s - state.timestamp_s
        velocity = state.velocity_mps or (0.0, 0.0, 0.0)
        acceleration = state.acceleration_mps2 or self.default_acceleration_mps2
        position = tuple(
            state.position_m[i] + velocity[i] * dt + 0.5 * acceleration[i] * dt * dt
            for i in range(3)
        )
        return MotionPrediction(
            object_id=state.object_id,
            source_timestamp_s=state.timestamp_s,
            target_timestamp_s=target_timestamp_s,
            predicted_position_m=position,  # type: ignore[arg-type]
            model_name=self.name,
            assumptions=(
                "Acceleration is constant over the prediction interval.",
                "Motion is represented in the source coordinate frame.",
                "No collisions or external state changes occur during prediction.",
            ),
        )

    def advance(self, state: ObjectState, target_timestamp_s: float) -> ObjectState:
        """Advance an object state and return the resulting position and velocity."""
        prediction = self.predict(state, target_timestamp_s)
        dt = target_timestamp_s - state.timestamp_s
        velocity = state.velocity_mps or (0.0, 0.0, 0.0)
        acceleration = state.acceleration_mps2 or self.default_acceleration_mps2
        next_velocity = tuple(velocity[i] + acceleration[i] * dt for i in range(3))
        return ObjectState(
            object_id=state.object_id,
            label=state.label,
            timestamp_s=target_timestamp_s,
            position_m=prediction.predicted_position_m,
            velocity_mps=next_velocity,  # type: ignore[arg-type]
            acceleration_mps2=acceleration,
            confidence=state.confidence,
            coordinate_frame=state.coordinate_frame,
        )


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """A sampled trajectory generated from an initial state."""

    states: tuple[ObjectState, ...]
    model_name: str


def simulate(
    initial_state: ObjectState,
    duration_s: float,
    step_s: float,
    model: ConstantAccelerationModel | None = None,
) -> SimulationResult:
    """Generate a deterministic trajectory including the initial state.

    The duration must be an exact multiple of the step within floating-point
    tolerance. This avoids silently returning a shorter or longer simulation.
    """
    if not isfinite(duration_s) or duration_s < 0:
        raise ValueError("Duration must be finite and non-negative")
    if not isfinite(step_s) or step_s <= 0:
        raise ValueError("Step must be finite and positive")
    steps_float = duration_s / step_s
    steps = round(steps_float)
    if abs(steps_float - steps) > 1e-9:
        raise ValueError("Duration must be an exact multiple of step")

    selected_model = model or ConstantAccelerationModel()
    states = [initial_state]
    current = initial_state
    for index in range(1, steps + 1):
        current = selected_model.advance(
            current,
            initial_state.timestamp_s + index * step_s,
        )
        states.append(current)
    return SimulationResult(tuple(states), selected_model.name)
