"""Explicit lens-distortion-aware camera projection and back-projection.

The core CameraModel remains an ideal pinhole model. These adapters apply
calibration coefficients only when callers explicitly provide them, keeping
OpenCV optional and preventing distorted pixels from being mistaken for
undistorted pinhole coordinates.
"""

from __future__ import annotations

from math import isfinite
from typing import Sequence

from oracle.camera import CameraModel, RigidTransform3D
from oracle.models import ObjectObservation, ObjectState, Vector3


_SUPPORTED_DISTORTION_LENGTHS = {4, 5, 8, 12, 14}


def _opencv_inputs(
    camera: CameraModel,
    distortion_coefficients: Sequence[float],
):
    if len(distortion_coefficients) not in _SUPPORTED_DISTORTION_LENGTHS:
        raise ValueError(
            "Distortion coefficients must contain 4, 5, 8, 12, or 14 values"
        )
    if not all(isfinite(value) for value in distortion_coefficients):
        raise ValueError("Distortion coefficients must be finite")

    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Lens-distortion correction requires the optional vision dependencies. "
            "Install with: pip install -e '.[vision]'"
        ) from exc

    intrinsics = camera.intrinsics
    matrix = np.asarray(
        [
            [intrinsics.fx_px, 0.0, intrinsics.cx_px],
            [0.0, intrinsics.fy_px, intrinsics.cy_px],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    coefficients = np.asarray(distortion_coefficients, dtype=np.float64).reshape(-1, 1)
    return cv2, np, matrix, coefficients


def project_distorted(
    point_camera_m: Vector3,
    camera: CameraModel,
    distortion_coefficients: Sequence[float],
) -> tuple[float, float]:
    """Project a camera-frame point into pixels including lens distortion."""
    # Reuse the ideal model's finite-value and positive-depth validation.
    camera.project(point_camera_m)
    cv2, np, matrix, coefficients = _opencv_inputs(camera, distortion_coefficients)
    point = np.asarray(point_camera_m, dtype=np.float64).reshape(1, 1, 3)
    projected, _ = cv2.projectPoints(
        point,
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        matrix,
        coefficients,
    )
    u, v = projected.reshape(2)
    return float(u), float(v)


def undistort_pixel(
    pixel_xy: tuple[float, float],
    camera: CameraModel,
    distortion_coefficients: Sequence[float],
) -> tuple[float, float]:
    """Convert a distorted pixel into ideal pinhole pixel coordinates."""
    u, v = pixel_xy
    if not isfinite(u) or not isfinite(v):
        raise ValueError("Pixel coordinates must be finite")
    cv2, np, matrix, coefficients = _opencv_inputs(camera, distortion_coefficients)
    points = np.asarray([[[u, v]]], dtype=np.float64)
    corrected = cv2.undistortPoints(points, matrix, coefficients, P=matrix)
    x, y = corrected.reshape(2)
    return float(x), float(y)


def back_project_distorted(
    pixel_xy: tuple[float, float],
    depth_m: float,
    camera: CameraModel,
    distortion_coefficients: Sequence[float],
) -> Vector3:
    """Back-project a distorted image pixel using explicit optical depth."""
    corrected_pixel = undistort_pixel(pixel_xy, camera, distortion_coefficients)
    return camera.back_project(corrected_pixel, depth_m)


def back_project_distorted_observation(
    observation: ObjectObservation,
    object_id: str,
    timestamp_s: float,
    depth_m: float,
    camera: CameraModel,
    camera_to_world: RigidTransform3D,
    distortion_coefficients: Sequence[float],
) -> ObjectState:
    """Convert a tracked observation into world coordinates with lens correction.

    Depth remains an explicit measurement. This function does not infer depth
    from object size, detector confidence, or the distortion model.
    """
    center = observation.bbox.center
    intrinsics = camera.intrinsics
    if not 0 <= center[0] < intrinsics.width_px or not 0 <= center[1] < intrinsics.height_px:
        raise ValueError("Observation center lies outside the calibrated image")
    camera_point = back_project_distorted(
        center, depth_m, camera, distortion_coefficients
    )
    world_point = camera_to_world.transform_point(camera_point)
    return ObjectState(
        object_id=object_id,
        label=observation.label,
        timestamp_s=timestamp_s,
        position_m=world_point,
        confidence=observation.confidence,
        coordinate_frame="world",
    )
