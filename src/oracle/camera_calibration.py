"""Extrinsic camera-pose estimation from known 3D/2D correspondences."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Sequence

from oracle.camera import CameraModel, RigidTransform3D
from oracle.models import Vector3


@dataclass(frozen=True, slots=True)
class CameraPoseEstimate:
    camera_to_world: RigidTransform3D
    reprojection_rmse_px: float
    inlier_count: int
    correspondence_count: int


def estimate_camera_pose(
    object_points_world_m: Sequence[Vector3],
    image_points_px: Sequence[tuple[float, float]],
    camera: CameraModel,
    reprojection_error_px: float = 4.0,
    confidence: float = 0.99,
    iterations: int = 1000,
    distortion_coefficients: Sequence[float] | None = None,
) -> CameraPoseEstimate:
    """Estimate camera-to-world pose using known metric landmarks.

    Intrinsic parameters are supplied by the camera model. Optional lens
    distortion coefficients should come from intrinsic calibration; when
    omitted, a zero-distortion pinhole camera is assumed. OpenCV RANSAC estimates
    only extrinsics and does not calibrate focal length or distortion. At least
    four reliable 3D/2D correspondences are required.
    """
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Camera-pose estimation requires the optional vision dependencies. "
            "Install with: pip install -e '.[vision]'"
        ) from exc

    if len(object_points_world_m) != len(image_points_px):
        raise ValueError("3D and 2D correspondence counts must match")
    if len(object_points_world_m) < 4:
        raise ValueError("At least four correspondences are required")
    if not isfinite(reprojection_error_px) or reprojection_error_px <= 0:
        raise ValueError("Reprojection error threshold must be finite and positive")
    if not isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("RANSAC confidence must be between 0 and 1")
    if iterations <= 0:
        raise ValueError("RANSAC iteration count must be positive")

    object_points = np.asarray(object_points_world_m, dtype=np.float64)
    image_points = np.asarray(image_points_px, dtype=np.float64)
    if object_points.shape != (len(object_points_world_m), 3):
        raise ValueError("3D points must each contain three coordinates")
    if image_points.shape != (len(image_points_px), 2):
        raise ValueError("Image points must each contain two coordinates")
    if not np.isfinite(object_points).all() or not np.isfinite(image_points).all():
        raise ValueError("Correspondence coordinates must be finite")

    intrinsics = camera.intrinsics
    camera_matrix = np.asarray(
        [
            [intrinsics.fx_px, 0.0, intrinsics.cx_px],
            [0.0, intrinsics.fy_px, intrinsics.cy_px],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    if distortion_coefficients is None:
        distortion = np.zeros((5, 1), dtype=np.float64)
    else:
        if len(distortion_coefficients) not in {4, 5, 8, 12, 14}:
            raise ValueError(
                "Distortion coefficients must contain 4, 5, 8, 12, or 14 values"
            )
        distortion = np.asarray(distortion_coefficients, dtype=np.float64).reshape(-1, 1)
        if not np.isfinite(distortion).all():
            raise ValueError("Distortion coefficients must be finite")

    success, rotation_vector, translation_vector, inliers = cv2.solvePnPRansac(
        object_points,
        image_points,
        camera_matrix,
        distortion,
        iterationsCount=iterations,
        reprojectionError=reprojection_error_px,
        confidence=confidence,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or inliers is None or len(inliers) < 4:
        raise ValueError("Camera pose could not be estimated from the correspondences")

    rotation_world_to_camera, _ = cv2.Rodrigues(rotation_vector)
    rotation_camera_to_world = rotation_world_to_camera.T
    translation_world_to_camera = translation_vector.reshape(3)
    translation_camera_to_world = -rotation_camera_to_world @ translation_world_to_camera

    pose = RigidTransform3D(
        rotation=tuple(
            tuple(float(rotation_camera_to_world[row, column]) for column in range(3))
            for row in range(3)
        ),  # type: ignore[arg-type]
        translation_m=tuple(float(value) for value in translation_camera_to_world),  # type: ignore[arg-type]
    )

    inlier_indices = inliers.reshape(-1)
    projected, _ = cv2.projectPoints(
        object_points[inlier_indices],
        rotation_vector,
        translation_vector,
        camera_matrix,
        distortion,
    )
    residuals = projected.reshape(-1, 2) - image_points[inlier_indices]
    rmse = sqrt(float(np.mean(np.sum(residuals * residuals, axis=1))))
    return CameraPoseEstimate(
        camera_to_world=pose,
        reprojection_rmse_px=rmse,
        inlier_count=len(inlier_indices),
        correspondence_count=len(object_points_world_m),
    )
