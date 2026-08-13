"""
Recovery path representation – waypoints from current pose to a landmark.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from utils.geometry import Point, distance


@dataclass
class RecoveryPath:
    """Ordered waypoint path used during a recovery manoeuvre."""

    waypoints: List[Point] = field(default_factory=list)
    landmark_id: str = ""
    path_length: float = 0.0
    estimated_duration: float = 0.0
    current_index: int = 0
    created_time: float = field(default_factory=time.time)
    nominal_speed: float = 80.0  # world units / s

    def __post_init__(self) -> None:
        self.recompute_length()

    def recompute_length(self) -> None:
        if len(self.waypoints) < 2:
            self.path_length = 0.0
        else:
            total = 0.0
            for i in range(1, len(self.waypoints)):
                total += distance(self.waypoints[i - 1], self.waypoints[i])
            self.path_length = total
        self.estimated_duration = (
            self.path_length / self.nominal_speed if self.nominal_speed > 1e-6 else 0.0
        )

    @property
    def current_waypoint(self) -> Optional[Point]:
        if 0 <= self.current_index < len(self.waypoints):
            return self.waypoints[self.current_index]
        return None

    @property
    def progress(self) -> float:
        """0..1 fraction of waypoints completed."""
        if not self.waypoints:
            return 0.0
        return min(1.0, self.current_index / max(1, len(self.waypoints) - 1))

    @property
    def remaining_distance(self) -> float:
        if self.current_index >= len(self.waypoints) - 1:
            return 0.0
        total = 0.0
        for i in range(self.current_index, len(self.waypoints) - 1):
            total += distance(self.waypoints[i], self.waypoints[i + 1])
        return total

    def advance(self) -> bool:
        """Move to the next waypoint. Returns True if still on path."""
        if self.current_index < len(self.waypoints) - 1:
            self.current_index += 1
            return True
        return False

    def is_complete(self) -> bool:
        return self.current_index >= len(self.waypoints) - 1

    def reset(self) -> None:
        self.current_index = 0

    def to_dict(self) -> dict:
        return {
            "landmark_id": self.landmark_id,
            "waypoint_count": len(self.waypoints),
            "path_length": self.path_length,
            "estimated_duration": self.estimated_duration,
            "current_index": self.current_index,
            "progress": self.progress,
            "remaining_distance": self.remaining_distance,
        }
