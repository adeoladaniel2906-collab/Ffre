"""Image-plane kinematics estimated from temporally associated tracks.

Values remain in pixels and seconds. They are not world-space SI motion until
camera geometry and scene scale have been calibrated.
"""

from __future__ import annotations

from dataclasses import dataclass

from oracle.tracking import TrackSnapshot


@dataclass(frozen=True, slots=True)
class ImageMotionState:
    track_id: str
    label: str
    timestamp_s: float
    center_px: tuple[float, float]
    velocity_px_s: tuple[float, float] | None
    acceleration_px_s2: tuple[float, float] | None


@dataclass(slots=True)
class _History:
    timestamp_s: float
    center_px: tuple[float, float]
    velocity_px_s: tuple[float, float] | None = None
    velocity_timestamp_s: float | None = None


class ImageKinematicsEstimator:
    """Estimate per-track image-plane velocity and acceleration by differences."""

    def __init__(self) -> None:
        self._history: dict[str, _History] = {}

    def update(
        self, tracks: tuple[TrackSnapshot, ...]
    ) -> tuple[ImageMotionState, ...]:
        """Update kinematics from active tracks.

        Missed tracks are omitted until observed again. Their next velocity uses
        the actual elapsed observation time, not the number of processed frames.
        """
        states: list[ImageMotionState] = []
        active_ids = {track.track_id for track in tracks}
        if len(active_ids) != len(tracks):
            raise ValueError("Track IDs must be unique within an update")
        for track in tracks:
            if track.missed_frames:
                continue
            center = track.bbox.center
            previous = self._history.get(track.track_id)
            velocity: tuple[float, float] | None = None
            acceleration: tuple[float, float] | None = None

            if previous is not None:
                elapsed = track.last_timestamp_s - previous.timestamp_s
                if elapsed <= 0:
                    raise ValueError("Track observation timestamps must increase")
                velocity = (
                    (center[0] - previous.center_px[0]) / elapsed,
                    (center[1] - previous.center_px[1]) / elapsed,
                )
                if (
                    previous.velocity_px_s is not None
                    and previous.velocity_timestamp_s is not None
                ):
                    velocity_elapsed = (
                        track.last_timestamp_s - previous.velocity_timestamp_s
                    )
                    acceleration = (
                        (velocity[0] - previous.velocity_px_s[0]) / velocity_elapsed,
                        (velocity[1] - previous.velocity_px_s[1]) / velocity_elapsed,
                    )

            velocity_timestamp = None
            if velocity is not None:
                velocity_timestamp = track.last_timestamp_s
            self._history[track.track_id] = _History(
                timestamp_s=track.last_timestamp_s,
                center_px=center,
                velocity_px_s=velocity,
                velocity_timestamp_s=velocity_timestamp,
            )
            states.append(
                ImageMotionState(
                    track_id=track.track_id,
                    label=track.label,
                    timestamp_s=track.last_timestamp_s,
                    center_px=center,
                    velocity_px_s=velocity,
                    acceleration_px_s2=acceleration,
                )
            )
        for stale_id in self._history.keys() - active_ids:
            del self._history[stale_id]
        return tuple(states)
