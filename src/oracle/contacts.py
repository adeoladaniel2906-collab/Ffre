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
