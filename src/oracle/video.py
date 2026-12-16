"""Optional OpenCV-backed video ingestion.

The public core contract is small and testable: decoded frames retain their source
frame index, timestamp, and dimensions. OpenCV is imported only when a video is
actually opened, so importing ORACLE never requires the vision extra.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Basic stream metadata reported by the decoder."""

    path: str
    fps: float
    frame_count: int
    width_px: int
    height_px: int

    def __post_init__(self) -> None:
        if not self.path:
            raise ValueError("Video path cannot be empty")
        if not isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Video FPS must be finite and positive")
        if self.frame_count < 0:
            raise ValueError("Frame count cannot be negative")
        if self.width_px <= 0 or self.height_px <= 0:
            raise ValueError("Video dimensions must be positive")

    @property
    def duration_s(self) -> float:
        """Estimated duration based on frame count and reported frame rate."""
        return self.frame_count / self.fps


@dataclass(frozen=True, slots=True)
class VideoFrame:
    """One decoded frame; image data is decoder-owned and treated as read-only."""

    frame_index: int
    timestamp_s: float
    width_px: int
    height_px: int
    image: Any


class _Capture(Protocol):
    def isOpened(self) -> bool: ...

    def get(self, property_id: int) -> float: ...

    def read(self) -> tuple[bool, Any]: ...

    def release(self) -> None: ...


def _metadata(capture: _Capture, path: str) -> VideoMetadata:
    fps = float(capture.get(5))  # OpenCV CAP_PROP_FPS
    frame_count = int(capture.get(7))  # OpenCV CAP_PROP_FRAME_COUNT
    width = int(capture.get(3))  # OpenCV CAP_PROP_FRAME_WIDTH
    height = int(capture.get(4))  # OpenCV CAP_PROP_FRAME_HEIGHT
    return VideoMetadata(path, fps, frame_count, width, height)


def _iter_capture(capture: _Capture, fps: float, stride: int) -> Iterator[VideoFrame]:
    if stride < 1:
        raise ValueError("Frame stride must be at least 1")
    if not isfinite(fps) or fps <= 0:
        raise ValueError("Video FPS must be finite and positive")

    frame_index = 0
    while True:
        success, image = capture.read()
        if not success:
            break
        if frame_index % stride == 0:
            try:
                height, width = image.shape[:2]
            except (AttributeError, TypeError, ValueError, IndexError) as exc:
                raise ValueError("Decoder returned a frame without image dimensions") from exc
            if width <= 0 or height <= 0:
                raise ValueError("Decoded frame dimensions must be positive")
            yield VideoFrame(
                frame_index=frame_index,
                timestamp_s=frame_index / fps,
                width_px=int(width),
                height_px=int(height),
                image=image,
            )
        frame_index += 1


def inspect_video(path: str | Path) -> VideoMetadata:
    """Read stream metadata using the optional OpenCV decoder."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Video support requires the optional vision dependencies. "
            "Install with: pip install -e '.[vision]'"
        ) from exc

    source = str(path)
    capture = cv2.VideoCapture(source)
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {source}")
        return _metadata(capture, source)
    finally:
        capture.release()


def iter_video_frames(path: str | Path, stride: int = 1) -> Iterator[VideoFrame]:
    """Yield decoded frames at a fixed stride, preserving original timing.

    Frames are decoded sequentially, even when stride is greater than one, so
    source frame indices and timestamps remain correct. The capture is released
    when iteration completes, raises, or the generator is explicitly closed.
    """
    if stride < 1:
        raise ValueError("Frame stride must be at least 1")
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Video support requires the optional vision dependencies. "
            "Install with: pip install -e '.[vision]'"
        ) from exc

    source = str(path)
    capture = cv2.VideoCapture(source)
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {source}")
        metadata = _metadata(capture, source)
        yield from _iter_capture(capture, metadata.fps, stride)
    finally:
        capture.release()
