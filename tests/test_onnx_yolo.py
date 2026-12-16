from __future__ import annotations

from dataclasses import dataclass

import pytest

from oracle.models import BoundingBox2D
from oracle.onnx_yolo import YOLOv8ONNXDetector

np = pytest.importorskip("numpy")


@dataclass
class FakeInput:
    name: str = "images"
    shape: tuple[object, ...] = (1, 3, 640, 640)


class FakeSession:
    def __init__(self, output: np.ndarray) -> None:
        self.output = output
        self.feed = None

    def get_inputs(self) -> list[FakeInput]:
        return [FakeInput()]

    def run(self, output_names, input_feed):
        self.feed = input_feed
        return [self.output]


def test_yolo_detector_preprocesses_and_decodes_letterboxed_image() -> None:
    # Three candidates: two overlapping balls and one separate cup.
    output = np.asarray(
        [[
            [320, 322, 100],
            [320, 322, 400],
            [100, 100, 100],
            [100, 100, 100],
            [0.9, 0.8, 0.1],
            [0.1, 0.2, 0.95],
        ]],
        dtype=np.float32,
    )
    session = FakeSession(output)
    detector = YOLOv8ONNXDetector(
        "unused.onnx",
        ("ball", "cup"),
        input_size=(640, 640),
        confidence_threshold=0.25,
        iou_threshold=0.45,
        session=session,
    )
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    detections = detector.detect(image)

    assert session.feed is not None
    tensor = session.feed["images"]
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert tensor[0, :, 0, 0] == pytest.approx([114 / 255] * 3)
    assert tensor[0, :, 100, 100] == pytest.approx([0.0, 0.0, 0.0])
    assert len(detections) == 2
    assert detections[0].label == "ball"
    assert detections[0].bbox == BoundingBox2D(270, 190, 370, 290)
    assert detections[1].label == "cup"
    assert detections[0].detector_id == "0"


def test_yolo_detector_accepts_transposed_output() -> None:
    output = np.asarray(
        [[320, 320, 80, 80, 0.9, 0.1]],
        dtype=np.float32,
    )
    detector = YOLOv8ONNXDetector(
        "unused.onnx",
        ("ball", "cup"),
        session=FakeSession(output),
    )
    detections = detector.detect(np.zeros((640, 640, 3), dtype=np.uint8))
    assert len(detections) == 1
    assert detections[0].label == "ball"


def test_yolo_detector_rejects_bad_model_output_shape() -> None:
    detector = YOLOv8ONNXDetector(
        "unused.onnx",
        ("ball", "cup"),
        session=FakeSession(np.zeros((1, 7, 10), dtype=np.float32)),
    )
    with pytest.raises(ValueError, match="Unsupported YOLO output shape"):
        detector.detect(np.zeros((640, 640, 3), dtype=np.uint8))


def test_yolo_detector_validates_configuration() -> None:
    session = FakeSession(np.zeros((1, 6, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="unique"):
        YOLOv8ONNXDetector("unused.onnx", ("ball", "ball"), session=session)
    with pytest.raises(ValueError, match="IoU"):
        YOLOv8ONNXDetector(
            "unused.onnx",
            ("ball",),
            iou_threshold=1.5,
            session=session,
        )


def test_yolo_detector_rejects_non_image_input() -> None:
    detector = YOLOv8ONNXDetector(
        "unused.onnx",
        ("ball",),
        session=FakeSession(np.zeros((1, 5, 1), dtype=np.float32)),
    )
    with pytest.raises(ValueError, match="three-channel"):
        detector.detect(np.zeros((20, 20), dtype=np.uint8))


def test_yolo_nms_does_not_suppress_overlapping_different_classes() -> None:
    output = np.asarray(
        [[
            [320, 320],
            [320, 320],
            [100, 100],
            [100, 100],
            [0.9, 0.1],
            [0.1, 0.95],
        ]],
        dtype=np.float32,
    )
    detector = YOLOv8ONNXDetector(
        "unused.onnx",
        ("ball", "cup"),
        session=FakeSession(output),
    )
    detections = detector.detect(np.zeros((640, 640, 3), dtype=np.uint8))
    assert [item.label for item in detections] == ["ball", "cup"]


def test_yolo_detector_constructs_onnx_runtime_session_lazily(monkeypatch) -> None:
    import sys
    from types import ModuleType

    fake_session = FakeSession(np.zeros((1, 5, 1), dtype=np.float32))
    calls = {}

    def create_session(path, providers=None):
        calls["path"] = path
        calls["providers"] = providers
        return fake_session

    fake_onnxruntime = ModuleType("onnxruntime")
    fake_onnxruntime.InferenceSession = create_session
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime)
    detector = YOLOv8ONNXDetector(
        "weights.onnx",
        ("ball",),
        providers=("CPUExecutionProvider",),
    )
    assert detector._session is fake_session
    assert calls == {
        "path": "weights.onnx",
        "providers": ["CPUExecutionProvider"],
    }


def test_yolo_detector_rejects_static_model_input_size_mismatch() -> None:
    with pytest.raises(ValueError, match="input width"):
        YOLOv8ONNXDetector(
            "unused.onnx",
            ("ball",),
            input_size=(320, 640),
            session=FakeSession(np.zeros((1, 5, 1), dtype=np.float32)),
        )
