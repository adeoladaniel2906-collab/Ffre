"""Intrinsic camera calibration from measured calibration-board corners.

The routine accepts corresponding metric 3D calibration points and measured
image pixels from multiple views. OpenCV is imported only when calibration is
requested, keeping the ORACLE core dependency-free.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Sequence

from oracle.camera import CameraIntrinsics, CameraModel
from oracle.models import Vector3


@dataclass(frozen=True, slots=True)
class CameraCalibrationResult:
    """Calibrated pinhole intrinsics and separately retained lens distortion."""

    camera: CameraModel
    distortion_coefficients: tuple[float, ...]
    reprojection_rmse_px: float
    view_count: int
    point_count: int


def calibrate_camera_intrinsics(
    object_points_m: Sequence[Sequence[Vector3]],
    image_points_px: Sequence[Sequence[tuple[float, float]]],
    image_size_px: tuple[int, int],
) -> CameraCalibrationResult:
    """Estimate focal lengths, principal point, and lens distortion.

    Each view contains matching 3D board points (metres) and measured 2D
    corner locations (pixels). A planar checkerboard is a common input, but
    any well-distributed calibration target with known geometry is accepted.

    The returned CameraModel is the existing ideal pinhole model. Distortion
    coefficients are returned separately and are not silently applied by
    CameraModel.project/back_project.
    """
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Intrinsic calibration requires the optional vision dependencies. "
            "Install with: pip install -e '.[vision]'"
        ) from exc

    if len(image_size_px) != 2:
        raise ValueError("Image size must contain width and height")
    width_px, height_px = image_size_px
    if (
        isinstance(width_px, bool)
        or isinstance(height_px, bool)
        or not isinstance(width_px, int)
        or not isinstance(height_px, int)
        or width_px <= 0
        or height_px <= 0
    ):
        raise ValueError("Image width and height must be positive integers")

    if len(object_points_m) != len(image_points_px):
        raise ValueError("3D and 2D calibration view counts must match")
    if len(object_points_m) < 3:
        raise ValueError("At least three calibration views are required")

    object_views = []
    image_views = []
    total_points = 0
    for view_index, (world_view, pixel_view) in enumerate(
        zip(object_points_m, image_points_px, strict=True)
    ):
        if len(world_view) != len(pixel_view):
            raise ValueError(f"3D and 2D point counts differ in view {view_index}")
        if len(world_view) < 6:
            raise ValueError(f"Each calibration view needs at least six points")

        world_array = np.asarray(world_view, dtype=np.float32)
        pixel_array = np.asarray(pixel_view, dtype=np.float32)
        if world_array.shape != (len(world_view), 3):
            raise ValueError("Each 3D calibration point must contain three coordinates")
        if pixel_array.shape != (len(pixel_view), 2):
            raise ValueError("Each image calibration point must contain two coordinates")
        if not np.isfinite(world_array).all() or not np.isfinite(pixel_array).all():
            raise ValueError("Calibration points must contain only finite coordinates")
        if (
            (pixel_array[:, 0] < 0).any()
            or (pixel_array[:, 0] >= width_px).any()
            or (pixel_array[:, 1] < 0).any()
            or (pixel_array[:, 1] >= height_px).any()
        ):
            raise ValueError("Image calibration points must lie inside the image")

        object_views.append(world_array)
        image_views.append(pixel_array.reshape(-1, 1, 2))
        total_points += len(world_view)

    try:
        rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
            object_views,
            image_views,
            (width_px, height_px),
            None,
            None,
        )
    except cv2.error as exc:
        raise ValueError(f"OpenCV could not calibrate the supplied views: {exc}") from exc

    if (
        not isfinite(float(rms))
        or not np.isfinite(matrix).all()
        or not np.isfinite(distortion).all()
    ):
        raise ValueError("Calibration returned non-finite parameters")

    fx_px = float(matrix[0, 0])
    fy_px = float(matrix[1, 1])
    cx_px = float(matrix[0, 2])
    cy_px = float(matrix[1, 2])
    camera = CameraModel(
        CameraIntrinsics(
            fx_px=fx_px,
            fy_px=fy_px,
            cx_px=cx_px,
            cy_px=cy_px,
            width_px=width_px,
            height_px=height_px,
        )
    )

    squared_errors = []
    for world_view, pixel_view, rotation, translation in zip(
        object_views, image_views, rotations, translations, strict=True
    ):
        projected, _ = cv2.projectPoints(
            world_view,
            rotation,
            translation,
            matrix,
            distortion,
        )
        residuals = projected.reshape(-1, 2) - pixel_view.reshape(-1, 2)
        squared_errors.extend(np.sum(residuals * residuals, axis=1).tolist())

    reprojection_rmse = sqrt(sum(squared_errors) / len(squared_errors))
    coefficients = tuple(float(value) for value in distortion.reshape(-1))
    return CameraCalibrationResult(
        camera=camera,
        distortion_coefficients=coefficients,
        reprojection_rmse_px=reprojection_rmse,
        view_count=len(object_views),
        point_count=total_points,
    )
