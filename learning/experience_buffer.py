"""
Ring-buffer of recent learning experiences for analysis and replay.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional


@dataclass
class Experience:
    landmark_id: str
    reward: float
    success: bool
    reliability_before: float
    reliability_after: float
    duration: float = 0.0
    confidence_gain: float = 0.0
    pose_error_reduction: float = 0.0
    timestamp: float = field(default_factory=time.time)


class ExperienceBuffer:
    """Fixed-capacity buffer of Experience records."""

    def __init__(self, capacity: int = 5_000) -> None:
        self.capacity = capacity
        self._buffer: Deque[Experience] = deque(maxlen=capacity)

    def add(self, exp: Experience) -> None:
        self._buffer.append(exp)

    def clear(self) -> None:
        self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)

    def get_recent(self, count: int = 100) -> List[Experience]:
        if count >= len(self._buffer):
            return list(self._buffer)
        return list(self._buffer)[-count:]

    def get_for_landmark(self, landmark_id: str, limit: int = 50) -> List[Experience]:
        results = [e for e in self._buffer if e.landmark_id == landmark_id]
        return results[-limit:]

    def mean_reward(self, window: int = 100) -> float:
        recent = self.get_recent(window)
        if not recent:
            return 0.0
        return sum(e.reward for e in recent) / len(recent)

    def success_rate(self, window: int = 100) -> float:
        recent = self.get_recent(window)
        if not recent:
            return 0.0
        return sum(1 for e in recent if e.success) / len(recent)

    def to_list(self) -> List[dict]:
        return [
            {
                "landmark_id": e.landmark_id,
                "reward": e.reward,
                "success": e.success,
                "reliability_before": e.reliability_before,
                "reliability_after": e.reliability_after,
                "duration": e.duration,
                "confidence_gain": e.confidence_gain,
                "pose_error_reduction": e.pose_error_reduction,
                "timestamp": e.timestamp,
            }
            for e in self._buffer
        ]
