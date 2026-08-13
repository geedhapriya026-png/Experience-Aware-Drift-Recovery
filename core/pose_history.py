"""
Ring-buffer style history of true and estimated poses for analysis
and future recovery / learning modules.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

from utils.geometry import Point, distance


@dataclass
class PoseRecord:
    """One synchronized true / estimated pose sample."""
    timestamp: float
    true_x: float
    true_y: float
    true_heading: float
    est_x: float
    est_y: float
    est_heading: float
    position_error: float
    heading_error: float
    uncertainty: float


class PoseHistory:
    """
    Fixed-capacity history of localization poses.
    Efficient append and retrieval of recent windows.
    """

    def __init__(self, capacity: int = 10_000) -> None:
        self.capacity = capacity
        self._records: Deque[PoseRecord] = deque(maxlen=capacity)

    def append(
        self,
        true_x: float,
        true_y: float,
        true_heading: float,
        est_x: float,
        est_y: float,
        est_heading: float,
        uncertainty: float = 0.0,
        timestamp: Optional[float] = None,
    ) -> None:
        ts = timestamp if timestamp is not None else time.perf_counter()
        pos_err = distance((true_x, true_y), (est_x, est_y))
        head_err = abs(self._normalize(true_heading - est_heading))

        self._records.append(
            PoseRecord(
                timestamp=ts,
                true_x=true_x,
                true_y=true_y,
                true_heading=true_heading,
                est_x=est_x,
                est_y=est_y,
                est_heading=est_heading,
                position_error=pos_err,
                heading_error=head_err,
                uncertainty=uncertainty,
            )
        )

    def clear(self) -> None:
        self._records.clear()

    def __len__(self) -> int:
        return len(self._records)

    @property
    def latest(self) -> Optional[PoseRecord]:
        if not self._records:
            return None
        return self._records[-1]

    def get_recent(self, count: int = 200) -> List[PoseRecord]:
        if count >= len(self._records):
            return list(self._records)
        return list(self._records)[-count:]

    def get_true_path(self, count: Optional[int] = None) -> List[Point]:
        records = self.get_recent(count) if count else list(self._records)
        return [(r.true_x, r.true_y) for r in records]

    def get_estimated_path(self, count: Optional[int] = None) -> List[Point]:
        records = self.get_recent(count) if count else list(self._records)
        return [(r.est_x, r.est_y) for r in records]

    def mean_position_error(self, window: int = 100) -> float:
        recent = self.get_recent(window)
        if not recent:
            return 0.0
        return sum(r.position_error for r in recent) / len(recent)

    def max_position_error(self, window: int = 100) -> float:
        recent = self.get_recent(window)
        if not recent:
            return 0.0
        return max(r.position_error for r in recent)

    def mean_heading_error(self, window: int = 100) -> float:
        recent = self.get_recent(window)
        if not recent:
            return 0.0
        return sum(r.heading_error for r in recent) / len(recent)

    def error_statistics(self, window: int = 200) -> dict:
        recent = self.get_recent(window)
        if not recent:
            return {
                "mean_position_error": 0.0,
                "max_position_error": 0.0,
                "mean_heading_error": 0.0,
                "max_heading_error": 0.0,
                "sample_count": 0,
            }
        pos_errs = [r.position_error for r in recent]
        head_errs = [r.heading_error for r in recent]
        return {
            "mean_position_error": sum(pos_errs) / len(pos_errs),
            "max_position_error": max(pos_errs),
            "mean_heading_error": sum(head_errs) / len(head_errs),
            "max_heading_error": max(head_errs),
            "sample_count": len(recent),
        }

    @staticmethod
    def _normalize(angle: float) -> float:
        import math
        return math.atan2(math.sin(angle), math.cos(angle))
