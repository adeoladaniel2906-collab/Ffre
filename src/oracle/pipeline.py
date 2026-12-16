"""Composable video-to-observation-to-track processing pipeline."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from oracle.image_motion import ImageKinematicsEstimator, ImageMotionState
from oracle.models import FrameObservation
from oracle.perception import Detector
from oracle.tracking import CentroidTracker, TrackSnapshot
from oracle.video import VideoFrame, iter_video_frames


@dataclass(frozen=True, slots=True)
class ProcessedFrame:
    """One frame's detector output and corresponding active track state."""

    observation: FrameObservation
    tracks: tuple[TrackSnapshot, ...]
    motion: tuple[ImageMotionState, ...]


def analyze_frames(
    frames: Iterable[VideoFrame],
    detector: Detector,
    tracker: CentroidTracker | None = None,
) -> Iterator[ProcessedFrame]:
    """Run detection and temporal association over already-decoded frames."""
    active_tracker = tracker or CentroidTracker()
    kinematics = ImageKinematicsEstimator()
    for frame in frames:
        detections = detector.detect(frame.image)
        observation = FrameObservation(
            timestamp_s=frame.timestamp_s,
            frame_index=frame.frame_index,
            width_px=frame.width_px,
            height_px=frame.height_px,
            objects=detections,
        )
        tracks = active_tracker.update(observation)
        motion = kinematics.update(tracks)
        yield ProcessedFrame(observation=observation, tracks=tracks, motion=motion)


def analyze_video(
    path: str,
    detector: Detector,
    stride: int = 1,
    tracker: CentroidTracker | None = None,
) -> Iterator[ProcessedFrame]:
    """Decode a video and stream its detections and track snapshots."""
    yield from analyze_frames(iter_video_frames(path, stride=stride), detector, tracker)
