"""Pinhole camera geometry with explicit pixel and metric units."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from oracle.models import ObjectObservation, ObjectState, Vector3


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    """Calibrated pinhole intrinsics; focal lengths and principal point are pixels."""

    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    width_px: int
    height_px: int

    def __post_init__(self) -> None:
        values = (self.fx_px, self.fy_px, self.cx_px, self.cy_px)
        if not all(isfinite(value) for value in values):
            raise ValueError("Camera intrinsics must be finite")
        if self.fx_px <= 0 or self.fy_px <= 0:
            raise ValueError("Focal lengths must be positive")
        if self.width_px <= 0 or self.height_px <= 0:
            raise ValueError("Image dimensions must be positive")
        if not 0 <= self.cx_px < self.width_px or not 0 <= self.cy_px < self.height_px:
            raise ValueError("Principal point must lie inside the image")


@dataclass(frozen=True, slots=True)
class CameraModel:
    """Ideal pinhole camera in its own coordinate frame (+x right, +y down, +z forward)."""

    intrinsics: CameraIntrinsics

    def project(self, point_camera_m: Vector3) -> tuple[float, float]:
        """Project a camera-frame 3D point to continuous image pixel coordinates."""
        x, y, z = point_camera_m
        if not all(isfinite(value) for value in point_camera_m):
            raise ValueError("3D point must be finite")
        if z <= 0:
            raise ValueError("Point must be in front of the camera")
        k = self.intrinsics
        return (k.fx_px * x / z + k.cx_px, k.fy_px * y / z + k.cy_px)

    def back_project(
        self,
        pixel_xy: tuple[float, float],
        depth_m: float,
    ) -> Vector3:
        """Recover a camera-frame 3D point given pixel coordinates and optical depth."""
        u, v = pixel_xy
        if not isfinite(u) or not isfinite(v):
            raise ValueError("Pixel coordinates must be finite")
        if not isfinite(depth_m) or depth_m <= 0:
            raise ValueError("Depth must be finite and positive")
        k = self.intrinsics
        return (
            (u - k.cx_px) * depth_m / k.fx_px,
            (v - k.cy_px) * depth_m / k.fy_px,
            depth_m,
        )

    def project_world(
        self,
        point_world_m: Vector3,
        camera_to_world: RigidTransform3D,
    ) -> tuple[float, float]:
        """Project a world-frame point using a known camera pose."""
        point_camera = camera_to_world.inverse_transform_point(point_world_m)
        return self.project(point_camera)

    def back_project_world(
        self,
        pixel_xy: tuple[float, float],
        depth_m: float,
        camera_to_world: RigidTransform3D,
    ) -> Vector3:
        """Back-project a pixel and optical depth directly into world coordinates."""
        point_camera = self.back_project(pixel_xy, depth_m)
        return camera_to_world.transform_point(point_camera)


@dataclass(frozen=True, slots=True)
class RigidTransform3D:
    """Rigid pose mapping points from a local frame into a world frame.

    Rotation is a right-handed 3x3 matrix whose columns are local basis axes
    expressed in world coordinates. Translation is the local origin in world
    metres. The transform performs no scaling.
    """

    rotation: tuple[Vector3, Vector3, Vector3]
    translation_m: Vector3

    def __post_init__(self) -> None:
        if len(self.rotation) != 3 or any(len(row) != 3 for row in self.rotation):
            raise ValueError("Rotation must be a 3x3 matrix")
        values = tuple(value for row in self.rotation for value in row)
        if not all(isfinite(value) for value in values):
            raise ValueError("Rotation values must be finite")
        if len(self.translation_m) != 3:
            raise ValueError("Translation must contain exactly three coordinates")
        if not all(isfinite(value) for value in self.translation_m):
            raise ValueError("Translation must be finite")

        # Columns of a rotation matrix must form an orthonormal basis.
        columns = tuple(
            tuple(self.rotation[row][column] for row in range(3))
            for column in range(3)
        )
        for i in range(3):
            for j in range(3):
                dot = sum(columns[i][k] * columns[j][k] for k in range(3))
                expected = 1.0 if i == j else 0.0
                if abs(dot - expected) > 1e-6:
                    raise ValueError("Rotation matrix must be orthonormal")

        a, b, c = self.rotation
        determinant = (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        )
        if abs(determinant - 1.0) > 1e-6:
            raise ValueError("Rotation matrix must have determinant +1")

    def transform_point(self, point_local_m: Vector3) -> Vector3:
        """Map a local-frame point into world coordinates."""
        if len(point_local_m) != 3 or not all(isfinite(value) for value in point_local_m):
            raise ValueError("Point must contain three finite coordinates")
        return tuple(
            sum(self.rotation[row][column] * point_local_m[column] for column in range(3))
            + self.translation_m[row]
            for row in range(3)
        )  # type: ignore[return-value]

    def inverse_transform_point(self, point_world_m: Vector3) -> Vector3:
        """Map a world-frame point into the local frame."""
        if len(point_world_m) != 3 or not all(isfinite(value) for value in point_world_m):
            raise ValueError("Point must contain three finite coordinates")
        relative = tuple(
            point_world_m[index] - self.translation_m[index] for index in range(3)
        )
        return tuple(
            sum(self.rotation[row][column] * relative[row] for row in range(3))
            for column in range(3)
        )  # type: ignore[return-value]


def back_project_observation(
    observation: ObjectObservation,
    object_id: str,
    timestamp_s: float,
    depth_m: float,
    camera: CameraModel,
    camera_to_world: RigidTransform3D,
) -> ObjectState:
    """Convert a tracked image observation into a world point using known depth.

    The bounding-box center is used as the image point. Depth must be supplied
    by a depth sensor or another explicit measurement; it is never guessed from
    the bounding box. The resulting position is in metres in the world frame.
    """
    center = observation.bbox.center
    intrinsics = camera.intrinsics
    if not 0 <= center[0] < intrinsics.width_px or not 0 <= center[1] < intrinsics.height_px:
        raise ValueError("Observation center lies outside the calibrated image")
    position = camera.back_project_world(center, depth_m, camera_to_world)
    return ObjectState(
        object_id=object_id,
        label=observation.label,
        timestamp_s=timestamp_s,
        position_m=position,
        confidence=observation.confidence,
        coordinate_frame="world",
    )
