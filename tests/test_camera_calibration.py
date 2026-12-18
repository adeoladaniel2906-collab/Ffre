from __future__ import annotations

from math import cos, sin

import pytest

from oracle.camera import CameraIntrinsics, CameraModel, RigidTransform3D
from oracle.camera_calibration import estimate_camera_pose

pytest.importorskip("numpy")
pytest.importorskip("cv2")


@pytest.fixture
def camera() -> CameraModel:
    return CameraModel(
        CameraIntrinsics(
            width_px=640,
            height_px=480,
            fx_px=800,
            fy_px=800,
            cx_px=320,
            cy_px=240,
        )
    )


def landmarks() -> tuple[tuple[float, float, float], ...]:
    return (
        (-1.0, -0.5, 4.0),
        (1.0, -0.5, 4.5),
        (-0.8, 0.8, 5.0),
        (0.9, 0.9, 5.5),
        (0.0, 0.0, 6.0),
        (0.3, -0.2, 7.0),
        (-0.4, 0.3, 4.8),
        (0.6, 0.4, 6.5),
    )


def test_estimates_identity_camera_pose(camera: CameraModel) -> None:
    points = landmarks()
    image_points = tuple(camera.project(point) for point in points)

    result = estimate_camera_pose(points, image_points, camera)

    assert result.inlier_count == len(points)
    assert result.correspondence_count == len(points)
    assert result.reprojection_rmse_px < 1e-4
    assert result.camera_to_world.transform_point((0.0, 0.0, 5.0)) == pytest.approx(
        (0.0, 0.0, 5.0), abs=1e-4
    )


def test_estimates_rotated_and_translated_camera_pose(camera: CameraModel) -> None:
    angle = 0.18
    pose = RigidTransform3D(
        rotation=(
            (cos(angle), 0.0, sin(angle)),
            (0.0, 1.0, 0.0),
            (-sin(angle), 0.0, cos(angle)),
        ),
        translation_m=(0.2, -0.1, 0.3),
    )
    local_points = landmarks()
    world_points = tuple(pose.transform_point(point) for point in local_points)
    image_points = tuple(
        camera.project_world(point, pose) for point in world_points
    )

    result = estimate_camera_pose(world_points, image_points, camera)

    recovered_world = result.camera_to_world.transform_point((0.0, 0.0, 5.0))
    expected_world = pose.transform_point((0.0, 0.0, 5.0))
    assert recovered_world == pytest.approx(expected_world, abs=1e-3)
    assert result.reprojection_rmse_px < 1e-3


def test_pose_estimation_rejects_bad_correspondences(camera: CameraModel) -> None:
    with pytest.raises(ValueError, match="counts must match"):
        estimate_camera_pose(landmarks(), ((1.0, 2.0),), camera)
    with pytest.raises(ValueError, match="At least four"):
        estimate_camera_pose(landmarks()[:3], ((1.0, 2.0),) * 3, camera)


def test_pose_estimation_rejects_non_finite_points(camera: CameraModel) -> None:
    points = list(landmarks())
    points[0] = (float("nan"), 0.0, 1.0)
    image_points = tuple(camera.project(point) for point in landmarks())
    with pytest.raises(ValueError, match="finite"):
        estimate_camera_pose(points, image_points, camera)


def test_pose_ransac_rejects_a_bad_landmark_correspondence(
    camera: CameraModel,
) -> None:
    points = landmarks()
    image_points = [camera.project(point) for point in points]
    image_points[-1] = (
        image_points[-1][0] + 120.0,
        image_points[-1][1] - 90.0,
    )

    result = estimate_camera_pose(points, image_points, camera)

    assert result.inlier_count == len(points) - 1
    assert result.reprojection_rmse_px < 1e-3



def test_estimates_pose_with_calibrated_lens_distortion(camera: CameraModel) -> None:
    import cv2
    import numpy as np

    points = np.asarray(landmarks(), dtype=np.float64)
    intrinsics = camera.intrinsics
    matrix = np.asarray(
        [
            [intrinsics.fx_px, 0.0, intrinsics.cx_px],
            [0.0, intrinsics.fy_px, intrinsics.cy_px],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    distortion = (0.14, -0.06, 0.001, -0.002, 0.015)
    projected, _ = cv2.projectPoints(
        points,
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        matrix,
        np.asarray(distortion, dtype=np.float64),
    )

    result = estimate_camera_pose(
        tuple(tuple(float(value) for value in point) for point in points),
        tuple(tuple(float(value) for value in point) for point in projected.reshape(-1, 2)),
        camera,
        distortion_coefficients=distortion,
    )

    assert result.inlier_count == len(points)
    assert result.reprojection_rmse_px < 1e-3


def test_pose_estimation_rejects_invalid_distortion_coefficients(
    camera: CameraModel,
) -> None:
    with pytest.raises(ValueError, match="4, 5, 8, 12, or 14"):
        estimate_camera_pose(
            landmarks(),
            tuple(camera.project(point) for point in landmarks()),
            camera,
            distortion_coefficients=(0.1, 0.2, 0.3),
        )
    with pytest.raises(ValueError, match="finite"):
        estimate_camera_pose(
            landmarks(),
            tuple(camera.project(point) for point in landmarks()),
            camera,
            distortion_coefficients=(float("nan"), 0.0, 0.0, 0.0),
        )
