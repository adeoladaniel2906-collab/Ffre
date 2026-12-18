from __future__ import annotations

import pytest

from oracle.camera import CameraIntrinsics, CameraModel, RigidTransform3D
from oracle.camera_distortion import (
    back_project_distorted,
    back_project_distorted_observation,
    project_distorted,
    undistort_pixel,
)
from oracle.models import BoundingBox2D, ObjectObservation

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")


@pytest.fixture
def camera() -> CameraModel:
    return CameraModel(
        CameraIntrinsics(800.0, 810.0, 320.0, 240.0, 640, 480)
    )


def test_distorted_projection_and_back_projection_round_trip(camera):
    point = (0.22, -0.13, 2.4)
    distortion = (0.12, -0.04, 0.001, -0.002, 0.01)

    pixel = project_distorted(point, camera, distortion)
    recovered = back_project_distorted(pixel, point[2], camera, distortion)

    assert recovered == pytest.approx(point, abs=1e-6)


def test_zero_distortion_matches_ideal_pinhole_projection(camera):
    point = (0.3, 0.1, 2.0)
    distortion = (0.0, 0.0, 0.0, 0.0, 0.0)

    assert project_distorted(point, camera, distortion) == pytest.approx(
        camera.project(point), abs=1e-8
    )


def test_undistort_pixel_rejects_invalid_coefficients(camera):
    with pytest.raises(ValueError, match="4, 5, 8, 12, or 14"):
        undistort_pixel((320.0, 240.0), camera, (0.1, 0.2, 0.3))


def test_distortion_aware_observation_back_projection_preserves_world_pose(camera):
    distortion = (0.08, -0.02, 0.001, 0.0, 0.0)
    point_camera = (0.15, -0.08, 3.0)
    center = project_distorted(point_camera, camera, distortion)
    detection = ObjectObservation(
        "ball",
        0.91,
        BoundingBox2D(center[0] - 4, center[1] - 4, center[0] + 4, center[1] + 4),
    )
    pose = RigidTransform3D(
        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_m=(1.0, 2.0, 0.5),
    )

    state = back_project_distorted_observation(
        detection, "ball-7", 2.0, 3.0, camera, pose, distortion
    )

    assert state.position_m == pytest.approx((1.15, 1.92, 3.5), abs=1e-6)
    assert state.confidence == pytest.approx(0.91)
    assert state.coordinate_frame == "world"


def test_back_project_distorted_rejects_non_finite_pixels(camera):
    with pytest.raises(ValueError, match="finite"):
        back_project_distorted((float("nan"), 200.0), 2.0, camera, (0, 0, 0, 0))
