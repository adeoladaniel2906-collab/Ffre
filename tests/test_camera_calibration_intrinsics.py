from __future__ import annotations

import pytest

from oracle.camera_calibration_intrinsics import calibrate_camera_intrinsics

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")


def calibration_views():
    width, height = 640, 480
    fx, fy, cx, cy = 800.0, 820.0, 320.0, 240.0
    board = np.asarray(
        [(x * 0.035, y * 0.035, 0.0) for y in range(6) for x in range(8)],
        dtype=np.float32,
    )
    rotations = [
        (0.08, 0.02, 0.01),
        (-0.12, 0.04, -0.03),
        (0.03, -0.15, 0.05),
        (0.12, 0.11, -0.08),
        (-0.08, -0.09, 0.1),
        (0.16, -0.04, 0.02),
        (-0.04, 0.14, -0.1),
        (0.1, -0.12, 0.08),
    ]
    translations = [
        (-0.12, -0.09, 0.85),
        (-0.10, -0.07, 0.95),
        (-0.15, -0.08, 1.05),
        (-0.13, -0.10, 0.9),
        (-0.11, -0.06, 1.0),
        (-0.14, -0.09, 1.1),
        (-0.09, -0.08, 0.88),
        (-0.12, -0.07, 1.02),
    ]
    matrix = np.asarray(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    object_views = []
    image_views = []
    for rotation, translation in zip(rotations, translations, strict=True):
        image, _ = cv2.projectPoints(
            board,
            np.asarray(rotation, dtype=np.float64),
            np.asarray(translation, dtype=np.float64),
            matrix,
            np.zeros((5, 1), dtype=np.float64),
        )
        object_views.append(board.tolist())
        image_views.append(image.reshape(-1, 2).tolist())
    return object_views, image_views, (width, height)


def test_calibrates_intrinsics_from_multiple_board_views():
    objects, pixels, image_size = calibration_views()

    result = calibrate_camera_intrinsics(objects, pixels, image_size)

    intrinsics = result.camera.intrinsics
    assert intrinsics.fx_px == pytest.approx(800.0, rel=0.02)
    assert intrinsics.fy_px == pytest.approx(820.0, rel=0.02)
    assert intrinsics.cx_px == pytest.approx(320.0, abs=5.0)
    assert intrinsics.cy_px == pytest.approx(240.0, abs=5.0)
    assert result.reprojection_rmse_px < 0.5
    assert result.view_count == 8
    assert result.point_count == 8 * 48
    assert len(result.distortion_coefficients) >= 4


def test_rejects_too_few_views():
    objects, pixels, image_size = calibration_views()
    with pytest.raises(ValueError, match="three calibration views"):
        calibrate_camera_intrinsics(objects[:2], pixels[:2], image_size)


def test_rejects_mismatched_view_counts():
    objects, pixels, image_size = calibration_views()
    with pytest.raises(ValueError, match="view counts must match"):
        calibrate_camera_intrinsics(objects, pixels[:-1], image_size)


def test_rejects_too_few_points_in_a_view():
    objects, pixels, image_size = calibration_views()
    with pytest.raises(ValueError, match="at least six points"):
        calibrate_camera_intrinsics(
            [objects[0][:5]] + objects[1:],
            [pixels[0][:5]] + pixels[1:],
            image_size,
        )


def test_rejects_non_finite_correspondences():
    objects, pixels, image_size = calibration_views()
    objects[0][0] = (float("nan"), 0.0, 0.0)
    with pytest.raises(ValueError, match="finite coordinates"):
        calibrate_camera_intrinsics(objects, pixels, image_size)


def test_rejects_pixels_outside_calibrated_image():
    objects, pixels, image_size = calibration_views()
    pixels[0][0] = (640.0, 10.0)
    with pytest.raises(ValueError, match="inside the image"):
        calibrate_camera_intrinsics(objects, pixels, image_size)
