"""Geometric contact primitives for simple rigid-body experiments."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt

from oracle.models import Vector3


def _dot(a: Vector3, b: Vector3) -> float:
    return sum(a[i] * b[i] for i in range(3))


def _sub(a: Vector3, b: Vector3) -> Vector3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add_scaled(a: Vector3, b: Vector3, scale: float) -> Vector3:
    return (a[0] + b[0] * scale, a[1] + b[1] * scale, a[2] + b[2] * scale)


def _norm(value: Vector3) -> float:
    return sqrt(_dot(value, value))


@dataclass(frozen=True, slots=True)
class Plane:
    """Infinite plane defined by a point and an outward unit normal."""

    point_m: Vector3
    normal: Vector3

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (*self.point_m, *self.normal)):
            raise ValueError("Plane values must be finite")
        if abs(_norm(self.normal) - 1.0) > 1e-6:
            raise ValueError("Plane normal must be a unit vector")


@dataclass(frozen=True, slots=True)
class SphereContactResult:
    position_m: Vector3
    velocity_mps: Vector3
    collided: bool
    penetration_corrected_m: float
    normal_impulse_mps: float


def resolve_sphere_plane_contact(
    position_m: Vector3,
    velocity_mps: Vector3,
    radius_m: float,
    plane: Plane,
    restitution: float = 0.0,
) -> SphereContactResult:
    """Resolve a sphere against a static plane using a frictionless impulse.

    The plane normal points from the plane into the allowed half-space.
    Restitution is the coefficient of normal velocity retention (0..1).
    Positional correction removes penetration; tangential velocity is unchanged.
    """
    if not all(isfinite(v) for v in (*position_m, *velocity_mps)):
        raise ValueError("Position and velocity must be finite")
    if not isfinite(radius_m) or radius_m <= 0:
        raise ValueError("Sphere radius must be finite and positive")
    if not isfinite(restitution) or not 0.0 <= restitution <= 1.0:
        raise ValueError("Restitution must be between 0 and 1")

    signed_distance = _dot(_sub(position_m, plane.point_m), plane.normal)
    penetration = radius_m - signed_distance
    if penetration <= 0:
        return SphereContactResult(position_m, velocity_mps, False, 0.0, 0.0)

    corrected_position = _add_scaled(position_m, plane.normal, penetration)
    normal_speed = _dot(velocity_mps, plane.normal)
    if normal_speed < 0:
        impulse = -(1.0 + restitution) * normal_speed
        corrected_velocity = _add_scaled(velocity_mps, plane.normal, impulse)
    else:
        impulse = 0.0
        corrected_velocity = velocity_mps

    return SphereContactResult(
        position_m=corrected_position,
        velocity_mps=corrected_velocity,
        collided=True,
        penetration_corrected_m=penetration,
        normal_impulse_mps=impulse,
    )


@dataclass(frozen=True, slots=True)
class SpherePairContactResult:
    position_a_m: Vector3
    velocity_a_mps: Vector3
    position_b_m: Vector3
    velocity_b_mps: Vector3
    collided: bool
    penetration_corrected_m: float
    normal_impulse_kg_mps: float


def resolve_sphere_sphere_contact(
    position_a_m: Vector3,
    velocity_a_mps: Vector3,
    radius_a_m: float,
    mass_a_kg: float,
    position_b_m: Vector3,
    velocity_b_mps: Vector3,
    radius_b_m: float,
    mass_b_kg: float,
    restitution: float = 0.0,
) -> SpherePairContactResult:
    """Resolve two spherical bodies with a frictionless normal impulse.

    Penetration correction is distributed by inverse mass. The impulse
    conserves linear momentum and applies the requested coefficient of
    restitution. Coincident centers use the opposite relative-velocity axis,
    or +X as a deterministic fallback when both velocities also match.
    """
    vectors = (*position_a_m, *velocity_a_mps, *position_b_m, *velocity_b_mps)
    if any(len(vector) != 3 for vector in (
        position_a_m, velocity_a_mps, position_b_m, velocity_b_mps
    )):
        raise ValueError("Sphere positions and velocities must have three coordinates")
    if not all(isfinite(value) for value in vectors):
        raise ValueError("Sphere positions and velocities must be finite")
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

    displacement = _sub(position_b_m, position_a_m)
    distance = _norm(displacement)
    combined_radius = radius_a_m + radius_b_m
    penetration = combined_radius - distance
    if penetration < 0:
        return SpherePairContactResult(
            position_a_m,
            velocity_a_mps,
            position_b_m,
            velocity_b_mps,
            False,
            0.0,
            0.0,
        )

    relative_velocity = _sub(velocity_b_mps, velocity_a_mps)
    if distance > 1e-12:
        normal = tuple(component / distance for component in displacement)
    else:
        relative_speed = _norm(relative_velocity)
        normal = (
            tuple(-component / relative_speed for component in relative_velocity)
            if relative_speed > 1e-12
            else (1.0, 0.0, 0.0)
        )

    inverse_mass_a = 1.0 / mass_a_kg
    inverse_mass_b = 1.0 / mass_b_kg
    inverse_mass_sum = inverse_mass_a + inverse_mass_b
    correction_scale = penetration / inverse_mass_sum
    corrected_a = _add_scaled(
        position_a_m, normal, -correction_scale * inverse_mass_a
    )
    corrected_b = _add_scaled(
        position_b_m, normal, correction_scale * inverse_mass_b
    )

    normal_speed = _dot(relative_velocity, normal)
    if normal_speed < 0:
        impulse = -(1.0 + restitution) * normal_speed / inverse_mass_sum
        corrected_velocity_a = _add_scaled(
            velocity_a_mps, normal, -impulse * inverse_mass_a
        )
        corrected_velocity_b = _add_scaled(
            velocity_b_mps, normal, impulse * inverse_mass_b
        )
    else:
        impulse = 0.0
        corrected_velocity_a = velocity_a_mps
        corrected_velocity_b = velocity_b_mps

    return SpherePairContactResult(
        position_a_m=corrected_a,
        velocity_a_mps=corrected_velocity_a,
        position_b_m=corrected_b,
        velocity_b_mps=corrected_velocity_b,
        collided=True,
        penetration_corrected_m=penetration,
        normal_impulse_kg_mps=impulse,
    )
