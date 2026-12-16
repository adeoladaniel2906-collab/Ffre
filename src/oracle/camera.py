"""Pinhole camera geometry with explicit pixel and metric units."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from oracle.models import Vector3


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
