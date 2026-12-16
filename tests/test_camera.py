import pytest

from oracle.camera import CameraIntrinsics, CameraModel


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
