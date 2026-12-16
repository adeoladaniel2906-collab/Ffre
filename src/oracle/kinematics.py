"""World-space kinematics from timestamped object-state observations."""

from __future__ import annotations

from dataclasses import dataclass

from oracle.models import ObjectState, WorldState


@dataclass(slots=True)
class _ObjectHistory:
    timestamp_s: float
    position_m: tuple[float, float, float]
    coordinate_frame: str
    velocity_mps: tuple[float, float, float] | None = None
    velocity_timestamp_s: float | None = None


class WorldKinematicsEstimator:
    """Estimate metric velocity and acceleration for persistent object IDs.

    Each update consumes one world snapshot. Objects absent from a snapshot are
    removed from history; a later reappearance starts a fresh estimate instead
    of inventing motion across an unobserved interval.
    """

    def __init__(self) -> None:
        self._history: dict[str, _ObjectHistory] = {}
        self._last_timestamp_s = -1.0

    def update(self, world: WorldState) -> WorldState:
        """Return a new snapshot with finite-difference motion estimates."""
        if world.timestamp_s <= self._last_timestamp_s:
            raise ValueError("World timestamps must increase strictly")

        current_ids = {item.object_id for item in world.objects}
        result: list[ObjectState] = []
        for item in world.objects:
            previous = self._history.get(item.object_id)
            velocity = None
            acceleration = None
            if previous is not None:
                if previous.coordinate_frame != item.coordinate_frame:
                    raise ValueError("Object coordinate frame cannot change within a track")
                elapsed = item.timestamp_s - previous.timestamp_s
                if elapsed <= 0:
                    raise ValueError("Object observation timestamps must increase")
                velocity = tuple(
                    (item.position_m[i] - previous.position_m[i]) / elapsed
                    for i in range(3)
                )
                if (
                    previous.velocity_mps is not None
                    and previous.velocity_timestamp_s is not None
                ):
                    velocity_elapsed = item.timestamp_s - previous.velocity_timestamp_s
                    acceleration = tuple(
                        (velocity[i] - previous.velocity_mps[i]) / velocity_elapsed
                        for i in range(3)
                    )

            velocity_timestamp = item.timestamp_s if velocity is not None else None
            self._history[item.object_id] = _ObjectHistory(
                timestamp_s=item.timestamp_s,
                position_m=item.position_m,
                coordinate_frame=item.coordinate_frame,
                velocity_mps=velocity,
                velocity_timestamp_s=velocity_timestamp,
            )
            result.append(
                ObjectState(
                    object_id=item.object_id,
                    label=item.label,
                    timestamp_s=item.timestamp_s,
                    position_m=item.position_m,
                    velocity_mps=velocity,
                    acceleration_mps2=acceleration,
                    confidence=item.confidence,
                    coordinate_frame=item.coordinate_frame,
                )
            )

        for stale_id in self._history.keys() - current_ids:
            del self._history[stale_id]
        self._last_timestamp_s = world.timestamp_s
        return WorldState(
            timestamp_s=world.timestamp_s,
            objects=tuple(result),
            metadata=dict(world.metadata),
        )
