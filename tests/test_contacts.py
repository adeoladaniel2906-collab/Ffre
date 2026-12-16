import pytest

from oracle.contacts import Plane, resolve_sphere_plane_contact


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
