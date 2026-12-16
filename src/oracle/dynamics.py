"""Deterministic baseline motion models."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from oracle.contacts import (
    Plane,
    resolve_sphere_plane_contact,
    resolve_sphere_sphere_contact,
)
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


@dataclass(frozen=True, slots=True)
class SphereContactEvent:
    timestamp_s: float
    penetration_corrected_m: float
    normal_impulse_mps: float


@dataclass(frozen=True, slots=True)
class SpherePlaneSimulationResult:
    states: tuple[ObjectState, ...]
    contact_events: tuple[SphereContactEvent, ...]
    model_name: str


def simulate_sphere_plane(
    initial_state: ObjectState,
    radius_m: float,
    plane: Plane,
    duration_s: float,
    step_s: float,
    restitution: float = 0.0,
    model: ConstantAccelerationModel | None = None,
) -> SpherePlaneSimulationResult:
    """Simulate a sphere under constant acceleration against one static plane.

    This is a discrete fixed-step baseline. Contact is resolved at sampled
    positions; continuous collision detection and rotational dynamics are not
    modeled, so users must choose a sufficiently small step for their scene.
    """
    if not isfinite(duration_s) or duration_s < 0:
        raise ValueError("Duration must be finite and non-negative")
    if not isfinite(step_s) or step_s <= 0:
        raise ValueError("Step must be finite and positive")
    if not isfinite(radius_m) or radius_m <= 0:
        raise ValueError("Sphere radius must be finite and positive")
    if not isfinite(restitution) or not 0.0 <= restitution <= 1.0:
        raise ValueError("Restitution must be between 0 and 1")
    steps_float = duration_s / step_s
    steps = round(steps_float)
    if abs(steps_float - steps) > 1e-9:
        raise ValueError("Duration must be an exact multiple of step")

    selected_model = model or ConstantAccelerationModel()
    states = [initial_state]
    events: list[SphereContactEvent] = []
    current = initial_state
    for index in range(1, steps + 1):
        timestamp = initial_state.timestamp_s + index * step_s
        advanced = selected_model.advance(current, timestamp)
        contact = resolve_sphere_plane_contact(
            advanced.position_m,
            advanced.velocity_mps or (0.0, 0.0, 0.0),
            radius_m,
            plane,
            restitution,
        )
        if contact.collided:
            events.append(
                SphereContactEvent(
                    timestamp_s=timestamp,
                    penetration_corrected_m=contact.penetration_corrected_m,
                    normal_impulse_mps=contact.normal_impulse_mps,
                )
            )
        current = ObjectState(
            object_id=advanced.object_id,
            label=advanced.label,
            timestamp_s=timestamp,
            position_m=contact.position_m,
            velocity_mps=contact.velocity_mps,
            acceleration_mps2=advanced.acceleration_mps2,
            confidence=advanced.confidence,
            coordinate_frame=advanced.coordinate_frame,
        )
        states.append(current)
    return SpherePlaneSimulationResult(
        states=tuple(states),
        contact_events=tuple(events),
        model_name=selected_model.name,
    )


@dataclass(frozen=True, slots=True)
class SpherePairContactEvent:
    timestamp_s: float
    penetration_corrected_m: float
    normal_impulse_kg_mps: float


@dataclass(frozen=True, slots=True)
class SpherePairSimulationResult:
    states_a: tuple[ObjectState, ...]
    states_b: tuple[ObjectState, ...]
    contact_events: tuple[SpherePairContactEvent, ...]
    model_name: str


def simulate_sphere_pair(
    initial_a: ObjectState,
    radius_a_m: float,
    mass_a_kg: float,
    initial_b: ObjectState,
    radius_b_m: float,
    mass_b_kg: float,
    duration_s: float,
    step_s: float,
    restitution: float = 0.0,
    model: ConstantAccelerationModel | None = None,
) -> SpherePairSimulationResult:
    """Simulate two translating spheres with a fixed-step pair contact solver.

    Both objects share one constant-acceleration model and coordinate frame.
    Contact is frictionless and ignores rotation, angular inertia, and other
    bodies. The step must divide the duration exactly.
    """
    if initial_a.object_id == initial_b.object_id:
        raise ValueError("Sphere object IDs must be distinct")
    if initial_a.timestamp_s != initial_b.timestamp_s:
        raise ValueError("Initial sphere timestamps must match")
    if initial_a.coordinate_frame != initial_b.coordinate_frame:
        raise ValueError("Initial spheres must share a coordinate frame")
    if not isfinite(duration_s) or duration_s < 0:
        raise ValueError("Duration must be finite and non-negative")
    if not isfinite(step_s) or step_s <= 0:
        raise ValueError("Step must be finite and positive")
    if not isfinite(radius_a_m) or radius_a_m <= 0:
        raise ValueError("Sphere A radius must be finite and positive")
    if not isfinite(radius_b_m) or radius_b_m <= 0:
        raise ValueError("Sphere B radius must be finite and positive")
    if not isfinite(mass_a_kg) or mass_a_kg <= 0:
        raise ValueError("Sphere A mass must be finite and positive")
    if not isfinite(mass_b_kg) or mass_b_kg <= 0:
        raise ValueError("Sphere B mass must be finite and positive")
    if not isfinite(restitution) or not 0.0 <= restitution <= 1.0:
        raise ValueError("Restitution must be between 0 and 1")

    steps_float = duration_s / step_s
    steps = round(steps_float)
    if abs(steps_float - steps) > 1e-9:
        raise ValueError("Duration must be an exact multiple of step")

    selected_model = model or ConstantAccelerationModel()
    states_a = [initial_a]
    states_b = [initial_b]
    events: list[SpherePairContactEvent] = []
    current_a = initial_a
    current_b = initial_b

    for index in range(1, steps + 1):
        timestamp = initial_a.timestamp_s + index * step_s
        advanced_a = selected_model.advance(current_a, timestamp)
        advanced_b = selected_model.advance(current_b, timestamp)
        contact = resolve_sphere_sphere_contact(
            advanced_a.position_m,
            advanced_a.velocity_mps or (0.0, 0.0, 0.0),
            radius_a_m,
            mass_a_kg,
            advanced_b.position_m,
            advanced_b.velocity_mps or (0.0, 0.0, 0.0),
            radius_b_m,
            mass_b_kg,
            restitution,
        )
        if (
            contact.collided
            and (
                contact.penetration_corrected_m > 0
                or contact.normal_impulse_kg_mps > 0
            )
        ):
            events.append(
                SpherePairContactEvent(
                    timestamp_s=timestamp,
                    penetration_corrected_m=contact.penetration_corrected_m,
                    normal_impulse_kg_mps=contact.normal_impulse_kg_mps,
                )
            )

        current_a = ObjectState(
            object_id=advanced_a.object_id,
            label=advanced_a.label,
            timestamp_s=timestamp,
            position_m=contact.position_a_m,
            velocity_mps=contact.velocity_a_mps,
            acceleration_mps2=advanced_a.acceleration_mps2,
            confidence=advanced_a.confidence,
            coordinate_frame=advanced_a.coordinate_frame,
        )
        current_b = ObjectState(
            object_id=advanced_b.object_id,
            label=advanced_b.label,
            timestamp_s=timestamp,
            position_m=contact.position_b_m,
            velocity_mps=contact.velocity_b_mps,
            acceleration_mps2=advanced_b.acceleration_mps2,
            confidence=advanced_b.confidence,
            coordinate_frame=advanced_b.coordinate_frame,
        )
        states_a.append(current_a)
        states_b.append(current_b)

    return SpherePairSimulationResult(
        states_a=tuple(states_a),
        states_b=tuple(states_b),
        contact_events=tuple(events),
        model_name=selected_model.name,
    )
