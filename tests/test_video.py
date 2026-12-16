from __future__ import annotations

from dataclasses import dataclass

import pytest

from oracle.video import VideoMetadata, _iter_capture


@dataclass
class FakeFrame:
    shape: tuple[int, int, int] = (48, 64, 3)


class FakeCapture:
    def __init__(self, frames: list[FakeFrame]) -> None:
        self.frames = iter(frames)
        self.released = False

    def read(self) -> tuple[bool, FakeFrame | None]:
        try:
            return True, next(self.frames)
        except StopIteration:
            return False, None

    def release(self) -> None:
        self.released = True


def test_metadata_duration_uses_reported_fps() -> None:
    metadata = VideoMetadata("clip.mp4", 25.0, 250, 640, 480)
    assert metadata.duration_s == 10.0


@pytest.mark.parametrize("fps", [0.0, -1.0, float("nan"), float("inf")])
def test_metadata_rejects_invalid_fps(fps: float) -> None:
    with pytest.raises(ValueError, match="FPS"):
        VideoMetadata("clip.mp4", fps, 10, 640, 480)


def test_metadata_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="dimensions"):
        VideoMetadata("clip.mp4", 30.0, 10, 0, 480)


def test_frame_extraction_preserves_source_indices_and_timestamps() -> None:
    capture = FakeCapture([FakeFrame() for _ in range(6)])
    frames = list(_iter_capture(capture, 30.0, 2))
    assert [frame.frame_index for frame in frames] == [0, 2, 4]
    assert [frame.timestamp_s for frame in frames] == pytest.approx([0, 2 / 30, 4 / 30])
    assert all((frame.width_px, frame.height_px) == (64, 48) for frame in frames)


@pytest.mark.parametrize("stride", [0, -1])
def test_frame_extraction_rejects_invalid_stride(stride: int) -> None:
    with pytest.raises(ValueError, match="stride"):
        list(_iter_capture(FakeCapture([]), 30.0, stride))


def test_frame_extraction_rejects_invalid_fps() -> None:
    with pytest.raises(ValueError, match="FPS"):
        list(_iter_capture(FakeCapture([]), 0.0, 1))


def test_frame_extraction_rejects_missing_dimensions() -> None:
    capture = FakeCapture([FakeFrame(shape=())])
    with pytest.raises(ValueError, match="dimensions"):
        list(_iter_capture(capture, 30.0, 1))
