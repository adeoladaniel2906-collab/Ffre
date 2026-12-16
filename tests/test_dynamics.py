import pytest

from oracle.contacts import Plane
from oracle.dynamics import (
    ConstantAccelerationModel,
    simulate,
    simulate_sphere_pair,
    simulate_sphere_plane,
)
from oracle.models import ObjectState


def test_constant_velocity_prediction() -> None:
    state = ObjectState("ball", "ball", 0.0, (0.0, 0.0, 0.0), (2.0, 0.0, 0.0))
    prediction = ConstantAccelerationModel().predict(state, 3.0)
    assert prediction.predicted_position_m == (6.0, 0.0, 0.0)


def test_constant_acceleration_prediction() -> None:
    state = ObjectState(
        "ball", "ball", 0.0, (0.0, 10.0, 0.0),
        (0.0, 0.0, 0.0), (0.0, -9.81, 0.0),
    )
    prediction = ConstantAccelerationModel().predict(state, 2.0)
    assert prediction.predicted_position_m == pytest.approx((0.0, -9.62, 0.0))


def test_advance_updates_velocity_and_time() -> None:
    state = ObjectState("ball", "ball", 1.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    result = ConstantAccelerationModel((0.0, -10.0, 0.0)).advance(state, 2.0)
    assert result.timestamp_s == 2.0
    assert result.position_m == pytest.approx((1.0, -5.0, 0.0))
    assert result.velocity_mps == pytest.approx((1.0, -10.0, 0.0))


def test_simulation_includes_initial_and_final_states() -> None:
    initial = ObjectState("ball", "ball", 0.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    result = simulate(initial, duration_s=2.0, step_s=0.5)
    assert len(result.states) == 5
    assert result.states[-1].timestamp_s == 2.0
    assert result.states[-1].position_m == pytest.approx((2.0, 0.0, 0.0))


def test_simulation_rejects_non_integral_step_count() -> None:
    initial = ObjectState("ball", "ball", 0.0, (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="exact multiple"):
        simulate(initial, duration_s=1.0, step_s=0.3)


def test_prediction_rejects_past_timestamp() -> None:
    initial = ObjectState("ball", "ball", 1.0, (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="later"):
        ConstantAccelerationModel().predict(initial, 0.0)


def test_sphere_plane_simulation_records_bounce_and_continues_motion() -> None:
    initial = ObjectState(
        "ball",
        "ball",
        0.0,
        (0.0, 0.5, 0.0),
        (0.0, -2.0, 0.0),
        (0.0, -9.81, 0.0),
    )
    result = simulate_sphere_plane(
        initial,
        radius_m=0.5,
        plane=Plane((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        duration_s=0.2,
        step_s=0.1,
        restitution=1.0,
    )
    assert len(result.states) == 3
    assert len(result.contact_events) == 1
    assert result.contact_events[0].timestamp_s == pytest.approx(0.1)
    assert result.states[1].position_m[1] == pytest.approx(0.5)
    assert result.states[1].velocity_mps[1] > 0
    assert result.states[-1].position_m[1] > result.states[1].position_m[1]


def test_sphere_plane_simulation_rejects_non_integral_steps() -> None:
    initial = ObjectState("ball", "ball", 0.0, (0.0, 1.0, 0.0))
    plane = Plane((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    with pytest.raises(ValueError, match="exact multiple"):
        simulate_sphere_plane(initial, 0.5, plane, 1.0, 0.3)


def test_sphere_plane_simulation_validates_parameters_even_without_steps() -> None:
    initial = ObjectState("ball", "ball", 0.0, (0.0, 1.0, 0.0))
    plane = Plane((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    with pytest.raises(ValueError, match="radius"):
        simulate_sphere_plane(initial, 0.0, plane, 0.0, 0.1)
    with pytest.raises(ValueError, match="Restitution"):
        simulate_sphere_plane(initial, 0.5, plane, 0.0, 0.1, restitution=2.0)


def test_two_sphere_simulation_records_elastic_collision() -> None:
    sphere_a = ObjectState(
        "a", "sphere", 0.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    )
    sphere_b = ObjectState(
        "b", "sphere", 0.0, (1.5, 0.0, 0.0), (-1.0, 0.0, 0.0)
    )
    result = simulate_sphere_pair(
        sphere_a,
        0.5,
        1.0,
        sphere_b,
        0.5,
        1.0,
        duration_s=0.4,
        step_s=0.1,
        restitution=1.0,
    )
    assert len(result.states_a) == 5
    assert len(result.states_b) == 5
    assert len(result.contact_events) == 1
    assert result.states_a[3].velocity_mps == pytest.approx((-1.0, 0.0, 0.0))
    assert result.states_b[3].velocity_mps == pytest.approx((1.0, 0.0, 0.0))


def test_two_sphere_simulation_rejects_mixed_coordinate_frames() -> None:
    sphere_a = ObjectState("a", "sphere", 0.0, (0.0, 0.0, 0.0))
    sphere_b = ObjectState(
        "b",
        "sphere",
        0.0,
        (1.0, 0.0, 0.0),
        coordinate_frame="camera",
    )
    with pytest.raises(ValueError, match="coordinate frame"):
        simulate_sphere_pair(
            sphere_a, 0.5, 1.0, sphere_b, 0.5, 1.0, 1.0, 0.1
        )


def test_two_sphere_simulation_validates_even_without_steps() -> None:
    sphere_a = ObjectState("a", "sphere", 0.0, (0.0, 0.0, 0.0))
    sphere_b = ObjectState("b", "sphere", 0.0, (1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="mass"):
        simulate_sphere_pair(
            sphere_a, 0.5, 0.0, sphere_b, 0.5, 1.0, 0.0, 0.1
        )
