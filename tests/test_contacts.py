import pytest

from oracle.contacts import (
    Plane,
    resolve_sphere_plane_contact,
    resolve_sphere_sphere_contact,
)


def floor() -> Plane:
    return Plane(point_m=(0.0, 0.0, 0.0), normal=(0.0, 1.0, 0.0))


def test_sphere_bounces_with_restitution() -> None:
    result = resolve_sphere_plane_contact(
        position_m=(0.0, 0.5, 0.0),
        velocity_mps=(2.0, -4.0, 0.0),
        radius_m=1.0,
        plane=floor(),
        restitution=0.5,
    )
    assert result.collided
    assert result.position_m == pytest.approx((0.0, 1.0, 0.0))
    assert result.velocity_mps == pytest.approx((2.0, 2.0, 0.0))


def test_contact_does_not_change_tangential_velocity() -> None:
    result = resolve_sphere_plane_contact(
        (0.0, 0.8, 0.0), (3.0, -2.0, 5.0), 1.0, floor(), 0.0
    )
    assert result.velocity_mps == pytest.approx((3.0, 0.0, 5.0))


def test_separated_sphere_is_unchanged() -> None:
    position = (0.0, 2.0, 0.0)
    velocity = (0.0, -1.0, 0.0)
    result = resolve_sphere_plane_contact(position, velocity, 1.0, floor())
    assert not result.collided
    assert result.position_m == position
    assert result.velocity_mps == velocity


def test_overlapping_but_separating_sphere_is_position_corrected() -> None:
    result = resolve_sphere_plane_contact(
        (0.0, 0.5, 0.0), (0.0, 2.0, 0.0), 1.0, floor(), 0.8
    )
    assert result.collided
    assert result.velocity_mps == (0.0, 2.0, 0.0)
    assert result.position_m == pytest.approx((0.0, 1.0, 0.0))
    assert result.normal_impulse_mps == 0.0


def test_plane_requires_unit_normal() -> None:
    with pytest.raises(ValueError, match="unit vector"):
        Plane((0.0, 0.0, 0.0), (0.0, 2.0, 0.0))


def test_invalid_restitution_is_rejected() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        resolve_sphere_plane_contact((0, 1, 0), (0, -1, 0), 1, floor(), 1.2)


def test_equal_mass_spheres_exchange_velocity_in_elastic_collision() -> None:
    result = resolve_sphere_sphere_contact(
        position_a_m=(0.0, 0.0, 0.0),
        velocity_a_mps=(1.0, 0.0, 0.0),
        radius_a_m=0.5,
        mass_a_kg=1.0,
        position_b_m=(0.9, 0.0, 0.0),
        velocity_b_mps=(-1.0, 0.0, 0.0),
        radius_b_m=0.5,
        mass_b_kg=1.0,
        restitution=1.0,
    )
    assert result.collided
    assert result.velocity_a_mps == pytest.approx((-1.0, 0.0, 0.0))
    assert result.velocity_b_mps == pytest.approx((1.0, 0.0, 0.0))
    assert result.position_a_m[0] == pytest.approx(-0.05)
    assert result.position_b_m[0] == pytest.approx(0.95)
    assert result.normal_impulse_kg_mps == pytest.approx(2.0)


def test_unequal_mass_sphere_contact_conserves_linear_momentum() -> None:
    result = resolve_sphere_sphere_contact(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        0.5,
        1.0,
        (0.9, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        0.5,
        3.0,
        restitution=0.0,
    )
    initial_momentum = 1.0 * 1.0 + 3.0 * -1.0
    final_momentum = (
        1.0 * result.velocity_a_mps[0]
        + 3.0 * result.velocity_b_mps[0]
    )
    assert final_momentum == pytest.approx(initial_momentum)
    assert result.velocity_a_mps == pytest.approx((-0.5, 0.0, 0.0))
    assert result.velocity_b_mps == pytest.approx((-0.5, 0.0, 0.0))


def test_separating_overlapping_spheres_only_receive_position_correction() -> None:
    result = resolve_sphere_sphere_contact(
        (0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        0.5,
        1.0,
        (0.9, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        0.5,
        1.0,
    )
    assert result.collided
    assert result.normal_impulse_kg_mps == 0.0
    assert result.velocity_a_mps == (-1.0, 0.0, 0.0)
    assert result.velocity_b_mps == (1.0, 0.0, 0.0)


def test_separated_spheres_are_unchanged() -> None:
    result = resolve_sphere_sphere_contact(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        0.5,
        1.0,
        (2.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        0.5,
        1.0,
    )
    assert not result.collided
    assert result.position_a_m == (0.0, 0.0, 0.0)
    assert result.position_b_m == (2.0, 0.0, 0.0)
    assert result.velocity_a_mps == (1.0, 0.0, 0.0)
    assert result.velocity_b_mps == (-1.0, 0.0, 0.0)


def test_coincident_spheres_use_deterministic_contact_normal() -> None:
    result = resolve_sphere_sphere_contact(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        0.5,
        1.0,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        0.5,
        1.0,
    )
    assert result.collided
    assert result.position_a_m == pytest.approx((-0.5, 0.0, 0.0))
    assert result.position_b_m == pytest.approx((0.5, 0.0, 0.0))


def test_sphere_pair_rejects_invalid_mass() -> None:
    with pytest.raises(ValueError, match="mass"):
        resolve_sphere_sphere_contact(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            0.5,
            0.0,
            (0.5, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            0.5,
            1.0,
        )


def test_sphere_pair_applies_impulse_when_exactly_touching() -> None:
    result = resolve_sphere_sphere_contact(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        0.5,
        1.0,
        (1.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        0.5,
        1.0,
        restitution=1.0,
    )
    assert result.collided
    assert result.penetration_corrected_m == 0.0
    assert result.velocity_a_mps == pytest.approx((-1.0, 0.0, 0.0))
    assert result.velocity_b_mps == pytest.approx((1.0, 0.0, 0.0))
