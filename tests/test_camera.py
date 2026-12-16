import pytest

from oracle.camera import (
    CameraIntrinsics,
    CameraModel,
    RigidTransform3D,
    back_project_observation,
)
from oracle.models import BoundingBox2D, ObjectObservation


def camera() -> CameraModel:
    return CameraModel(CameraIntrinsics(
        fx_px=800.0, fy_px=800.0, cx_px=320.0, cy_px=240.0,
        width_px=640, height_px=480,
    ))


def test_principal_axis_projects_to_principal_point() -> None:
    assert camera().project((0.0, 0.0, 2.0)) == (320.0, 240.0)


def test_projection_matches_pinhole_equation() -> None:
    assert camera().project((1.0, 0.5, 2.0)) == (720.0, 440.0)


def test_projection_and_back_projection_are_inverse() -> None:
    model = camera()
    point = (0.2, -0.1, 3.0)
    pixel = model.project(point)
    assert model.back_project(pixel, point[2]) == pytest.approx(point)


def test_projection_rejects_points_behind_camera() -> None:
    with pytest.raises(ValueError, match="in front"):
        camera().project((0.0, 0.0, -1.0))


def test_back_projection_requires_positive_depth() -> None:
    with pytest.raises(ValueError, match="positive"):
        camera().back_project((320.0, 240.0), 0.0)


def test_intrinsics_reject_non_positive_focal_length() -> None:
    with pytest.raises(ValueError, match="positive"):
        CameraIntrinsics(0.0, 800.0, 320.0, 240.0, 640, 480)


def test_rigid_transform_maps_local_point_into_world_frame() -> None:
    transform = RigidTransform3D(
        rotation=((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        translation_m=(3.0, 4.0, 5.0),
    )
    assert transform.transform_point((1.0, 0.0, 2.0)) == pytest.approx((3.0, 5.0, 7.0))


def test_rigid_transform_inverse_recovers_local_point() -> None:
    transform = RigidTransform3D(
        rotation=((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        translation_m=(3.0, 4.0, 5.0),
    )
    local = (1.5, -2.0, 0.25)
    world = transform.transform_point(local)
    assert transform.inverse_transform_point(world) == pytest.approx(local)


def test_rigid_transform_rejects_non_orthonormal_rotation() -> None:
    with pytest.raises(ValueError, match="orthonormal"):
        RigidTransform3D(
            rotation=((1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 1.0)),
            translation_m=(0.0, 0.0, 0.0),
        )


def test_rigid_transform_rejects_reflection_matrix() -> None:
    with pytest.raises(ValueError, match="determinant"):
        RigidTransform3D(
            rotation=((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            translation_m=(0.0, 0.0, 0.0),
        )


def test_world_projection_and_back_projection_use_camera_pose() -> None:
    model = camera()
    pose = RigidTransform3D(
        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_m=(1.0, 2.0, 3.0),
    )
    point_world = (1.2, 1.9, 6.0)
    pixel = model.project_world(point_world, pose)
    assert pixel == pytest.approx((373.3333333333333, 213.33333333333334))
    assert model.back_project_world(pixel, 3.0, pose) == pytest.approx(point_world)


def test_detection_back_projection_creates_metric_world_state() -> None:
    model = camera()
    pose = RigidTransform3D(
        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_m=(1.0, 2.0, 3.0),
    )
    detection = ObjectObservation(
        "ball", 0.95, BoundingBox2D(315.0, 235.0, 325.0, 245.0)
    )
    state = back_project_observation(
        detection, "track-000001", 1.5, 3.0, model, pose
    )
    assert state.position_m == pytest.approx((1.0, 2.0, 6.0))
    assert state.coordinate_frame == "world"
    assert state.confidence == 0.95


def test_detection_back_projection_rejects_center_outside_image() -> None:
    detection = ObjectObservation(
        "ball", 0.9, BoundingBox2D(700.0, 10.0, 710.0, 20.0)
    )
    pose = RigidTransform3D(
        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_m=(0.0, 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="outside"):
        back_project_observation(detection, "ball-1", 0.0, 2.0, camera(), pose)


def test_rigid_transform_rejects_invalid_translation_and_point_dimensions() -> None:
    with pytest.raises(ValueError, match="three coordinates"):
        RigidTransform3D(
            rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            translation_m=(0.0, 0.0),  # type: ignore[arg-type]
        )
    identity = RigidTransform3D(
        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_m=(0.0, 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="three finite coordinates"):
        identity.transform_point((1.0, 2.0))  # type: ignore[arg-type]
