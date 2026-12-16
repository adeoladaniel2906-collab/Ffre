"""Dependency-free, deterministic baseline for frame-to-frame object tracking.

This is a nearest-centroid association baseline, not a learned tracker. It is
intended to establish explicit lifecycle semantics before more advanced
association algorithms are introduced.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from oracle.models import BoundingBox2D, FrameObservation


@dataclass(frozen=True, slots=True)
class TrackConfig:
    max_center_distance_px: float = 80.0
    max_missed_frames: int = 2

    def __post_init__(self) -> None:
        if not isfinite(self.max_center_distance_px) or self.max_center_distance_px <= 0:
            raise ValueError("Maximum center distance must be finite and positive")
        if self.max_missed_frames < 0:
            raise ValueError("Maximum missed frames cannot be negative")


@dataclass(frozen=True, slots=True)
class TrackSnapshot:
    track_id: str
    label: str
    bbox: BoundingBox2D
    last_timestamp_s: float
    last_frame_index: int
    missed_frames: int


@dataclass(slots=True)
class _Track:
    track_id: str
    label: str
    bbox: BoundingBox2D
    last_timestamp_s: float
    last_frame_index: int
    missed_frames: int = 0


def _center_distance(a: BoundingBox2D, b: BoundingBox2D) -> float:
    ax, ay = a.center
    bx, by = b.center
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


class CentroidTracker:
    """Associate detections with tracks using gated, one-to-one greedy matching."""

    def __init__(self, config: TrackConfig | None = None) -> None:
        self.config = config or TrackConfig()
        self._tracks: dict[str, _Track] = {}
        self._next_id = 1
        self._last_frame_index = -1
        self._last_timestamp_s = -1.0

    def update(self, frame: FrameObservation) -> tuple[TrackSnapshot, ...]:
        """Update tracks from one frame and return active snapshots.

        Candidate pairs are sorted by distance, then track ID and detection
        index. Each track and detection can be assigned at most once.
        """
        if frame.frame_index <= self._last_frame_index:
            raise ValueError("Frame indices must increase strictly")
        if frame.timestamp_s <= self._last_timestamp_s:
            raise ValueError("Frame timestamps must increase strictly")

        detections = frame.objects
        candidates: list[tuple[float, str, int]] = []
        for track_id, track in self._tracks.items():
            for index, detection in enumerate(detections):
                if track.label != detection.label:
                    continue
                distance = _center_distance(track.bbox, detection.bbox)
                if distance <= self.config.max_center_distance_px:
                    candidates.append((distance, track_id, index))
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        assigned_tracks: set[str] = set()
        assigned_detections: set[int] = set()
        for _, track_id, detection_index in candidates:
            if track_id in assigned_tracks or detection_index in assigned_detections:
                continue
            detection = detections[detection_index]
            track = self._tracks[track_id]
            track.bbox = detection.bbox
            track.last_timestamp_s = frame.timestamp_s
            track.last_frame_index = frame.frame_index
            track.missed_frames = 0
            assigned_tracks.add(track_id)
            assigned_detections.add(detection_index)

        for track_id, track in tuple(self._tracks.items()):
            if track_id not in assigned_tracks:
                track.missed_frames += 1
                if track.missed_frames > self.config.max_missed_frames:
                    del self._tracks[track_id]

        for index, detection in enumerate(detections):
            if index in assigned_detections:
                continue
            track_id = f"track-{self._next_id:06d}"
            self._next_id += 1
            self._tracks[track_id] = _Track(
                track_id=track_id,
                label=detection.label,
                bbox=detection.bbox,
                last_timestamp_s=frame.timestamp_s,
                last_frame_index=frame.frame_index,
            )

        self._last_frame_index = frame.frame_index
        self._last_timestamp_s = frame.timestamp_s
        return tuple(
            TrackSnapshot(
                track_id=track.track_id,
                label=track.label,
                bbox=track.bbox,
                last_timestamp_s=track.last_timestamp_s,
                last_frame_index=track.last_frame_index,
                missed_frames=track.missed_frames,
            )
            for track in sorted(self._tracks.values(), key=lambda item: item.track_id)
        )
