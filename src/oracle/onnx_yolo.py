"""Optional YOLOv8-style ONNX detector adapter.

The adapter expects raw YOLOv8/YOLO11 detection output shaped as
[1, 4 + class_count, candidate_count] or its transposed equivalent. It does
not load model weights or guess class labels; callers provide both explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Protocol

from oracle.models import BoundingBox2D, ObjectObservation


class _SessionInput(Protocol):
    name: str


class _InferenceSession(Protocol):
    def get_inputs(self) -> list[_SessionInput]: ...

    def run(self, output_names: Any, input_feed: dict[str, Any]) -> list[Any]: ...


@dataclass(frozen=True, slots=True)
class _Candidate:
    class_index: int
    confidence: float
    bbox: BoundingBox2D


class YOLOv8ONNXDetector:
    """Run a YOLOv8-style ONNX detection model on uint8 BGR frames."""

    def __init__(
        self,
        model_path: str | Path,
        class_names: tuple[str, ...],
        input_size: tuple[int, int] = (640, 640),
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        providers: tuple[str, ...] | None = None,
        session: _InferenceSession | None = None,
    ) -> None:
        if not class_names or any(not name.strip() for name in class_names):
            raise ValueError("At least one non-empty class name is required")
        if len(set(class_names)) != len(class_names):
            raise ValueError("Class names must be unique")
        if len(input_size) != 2 or min(input_size) <= 0:
            raise ValueError("Input size must contain positive width and height")
        if not isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
            raise ValueError("Confidence threshold must be between 0 and 1")
        if not isfinite(iou_threshold) or not 0 <= iou_threshold <= 1:
            raise ValueError("IoU threshold must be between 0 and 1")

        self.model_path = str(model_path)
        self.class_names = class_names
        self.input_width, self.input_height = input_size
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold

        if session is None:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RuntimeError(
                    "ONNX detection requires onnxruntime. Install with: "
                    "pip install -e '.[vision,onnx]'"
                ) from exc
            selected_providers = list(providers) if providers else None
            session = ort.InferenceSession(
                self.model_path,
                providers=selected_providers,
            )
        inputs = session.get_inputs()
        if not inputs:
            raise ValueError("ONNX model has no input tensor")
        input_shape = getattr(inputs[0], "shape", None)
        if input_shape is not None:
            if len(input_shape) != 4:
                raise ValueError("ONNX detector input must use NCHW image layout")
            if isinstance(input_shape[1], int) and input_shape[1] != 3:
                raise ValueError("ONNX detector input must have three colour channels")
            if (
                isinstance(input_shape[2], int)
                and input_shape[2] != self.input_height
            ):
                raise ValueError("Configured input height does not match the ONNX model")
            if (
                isinstance(input_shape[3], int)
                and input_shape[3] != self.input_width
            ):
                raise ValueError("Configured input width does not match the ONNX model")
        self._session = session
        self._input_name = inputs[0].name

    def _preprocess(self, image: Any) -> tuple[Any, float, float, int, int, int, int]:
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError(
                "ONNX image preprocessing requires the vision extra. "
                "Install with: pip install -e '.[vision,onnx]'"
            ) from exc

        frame = np.asarray(image)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image")
        if frame.shape[0] <= 0 or frame.shape[1] <= 0:
            raise ValueError("Image dimensions must be positive")
        if frame.dtype != np.uint8:
            raise ValueError("Expected an 8-bit unsigned BGR image")

        original_height, original_width = frame.shape[:2]
        scale = min(
            self.input_width / original_width,
            self.input_height / original_height,
        )
        resized_width = min(self.input_width, max(1, round(original_width * scale)))
        resized_height = min(self.input_height, max(1, round(original_height * scale)))
        resized = cv2.resize(frame, (resized_width, resized_height))
        pad_left = (self.input_width - resized_width) // 2
        pad_top = (self.input_height - resized_height) // 2

        canvas = np.full(
            (self.input_height, self.input_width, 3),
            114,
            dtype=np.uint8,
        )
        canvas[
            pad_top : pad_top + resized_height,
            pad_left : pad_left + resized_width,
        ] = resized
        tensor = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)
        tensor = np.ascontiguousarray(tensor[None, ...] / 255.0)
        return (
            tensor,
            resized_width / original_width,
            resized_height / original_height,
            pad_left,
            pad_top,
            original_width,
            original_height,
        )

    @staticmethod
    def _iou(a: BoundingBox2D, b: BoundingBox2D) -> float:
        left = max(a.x_min, b.x_min)
        top = max(a.y_min, b.y_min)
        right = min(a.x_max, b.x_max)
        bottom = min(a.y_max, b.y_max)
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        union = a.width * a.height + b.width * b.height - intersection
        return intersection / union if union > 0 else 0.0

    def _decode(
        self,
        output: Any,
        original_width: int,
        original_height: int,
        scale_x: float,
        scale_y: float,
        pad_left: int,
        pad_top: int,
    ) -> tuple[ObjectObservation, ...]:
        import numpy as np

        predictions = np.asarray(output, dtype=np.float32)
        if predictions.ndim == 3 and predictions.shape[0] == 1:
            predictions = predictions[0]
        if predictions.ndim != 2:
            raise ValueError("Expected one raw YOLO detection output matrix")

        expected_channels = 4 + len(self.class_names)
        if predictions.shape[0] == expected_channels and predictions.shape[1] != expected_channels:
            predictions = predictions.T
        elif predictions.shape[1] != expected_channels:
            raise ValueError(
                "Unsupported YOLO output shape; expected 4 box values plus class scores"
            )

        candidates: list[_Candidate] = []
        for row in predictions:
            center_x, center_y, width, height = (float(value) for value in row[:4])
            scores = row[4:]
            if not np.isfinite(row).all():
                continue
            class_index = int(np.argmax(scores))
            confidence = float(scores[class_index])
            if confidence < self.confidence_threshold:
                continue
            if not 0.0 <= confidence <= 1.0:
                raise ValueError("YOLO class scores must be between 0 and 1")
            if width <= 0 or height <= 0:
                continue

            x_min = (center_x - width / 2 - pad_left) / scale_x
            y_min = (center_y - height / 2 - pad_top) / scale_y
            x_max = (center_x + width / 2 - pad_left) / scale_x
            y_max = (center_y + height / 2 - pad_top) / scale_y
            x_min = min(max(x_min, 0.0), float(original_width))
            y_min = min(max(y_min, 0.0), float(original_height))
            x_max = min(max(x_max, 0.0), float(original_width))
            y_max = min(max(y_max, 0.0), float(original_height))
            if x_max <= x_min or y_max <= y_min:
                continue
            candidates.append(
                _Candidate(
                    class_index,
                    confidence,
                    BoundingBox2D(x_min, y_min, x_max, y_max),
                )
            )

        ordered = sorted(
            candidates,
            key=lambda item: (
                -item.confidence,
                item.class_index,
                item.bbox.y_min,
                item.bbox.x_min,
            ),
        )
        selected: list[_Candidate] = []
        while ordered:
            current = ordered.pop(0)
            selected.append(current)
            ordered = [
                candidate
                for candidate in ordered
                if candidate.class_index != current.class_index
                or self._iou(candidate.bbox, current.bbox) <= self.iou_threshold
            ]

        return tuple(
            ObjectObservation(
                label=self.class_names[item.class_index],
                confidence=item.confidence,
                bbox=item.bbox,
                detector_id=str(item.class_index),
            )
            for item in sorted(
                selected,
                key=lambda item: (
                    item.bbox.y_min,
                    item.bbox.x_min,
                    item.class_index,
                ),
            )
        )

    def detect(self, image: Any) -> tuple[ObjectObservation, ...]:
        """Detect objects and return boxes in original-image pixel coordinates."""
        (
            tensor,
            scale_x,
            scale_y,
            pad_left,
            pad_top,
            width,
            height,
        ) = self._preprocess(image)
        outputs = self._session.run(None, {self._input_name: tensor})
        if not outputs:
            raise ValueError("ONNX model returned no outputs")
        return self._decode(
            outputs[0],
            width,
            height,
            scale_x,
            scale_y,
            pad_left,
            pad_top,
        )
