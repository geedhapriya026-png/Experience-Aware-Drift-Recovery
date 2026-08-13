"""
Accumulates translational and rotational localization error over time.
Provides statistics used by the drift visualizer and future recovery modules.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple


@dataclass
class ErrorSample:
    timestamp: float
    dx: float
    dy: float
    dheading: float
    position_error: float
    heading_error: float
    severity: float


class ErrorAccumulator:
    """
    Tracks the cumulative difference between true and estimated poses.
    The accumulator itself does not inject error; it only records it.
    """

    def __init__(self, capacity: int = 8_000) -> None:
        self.capacity = capacity
        self._samples: Deque[ErrorSample] = deque(maxlen=capacity)

        self.total_dx: float = 0.0
        self.total_dy: float = 0.0
        self.total_dheading: float = 0.0
        self.peak_position_error: float = 0.0
        self.peak_heading_error: float = 0.0
        self._start_time: Optional[float] = None

    def reset(self) -> None:
        self._samples.clear()
        self.total_dx = 0.0
        self.total_dy = 0.0
        self.total_dheading = 0.0
        self.peak_position_error = 0.0
        self.peak_heading_error = 0.0
        self._start_time = None

    def record(
        self,
        true_x: float,
        true_y: float,
        true_heading: float,
        est_x: float,
        est_y: float,
        est_heading: float,
        severity: float = 0.0,
    ) -> ErrorSample:
        now = time.perf_counter()
        if self._start_time is None:
            self._start_time = now

        dx = est_x - true_x
        dy = est_y - true_y
        dheading = self._normalize(est_heading - true_heading)
        pos_err = math.hypot(dx, dy)
        head_err = abs(dheading)

        sample = ErrorSample(
            timestamp=now,
            dx=dx,
            dy=dy,
            dheading=dheading,
            position_error=pos_err,
            heading_error=head_err,
            severity=severity,
        )
        self._samples.append(sample)

        self.total_dx = dx
        self.total_dy = dy
        self.total_dheading = dheading
        self.peak_position_error = max(self.peak_position_error, pos_err)
        self.peak_heading_error = max(self.peak_heading_error, head_err)
        return sample

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def current_position_error(self) -> float:
        if not self._samples:
            return 0.0
        return self._samples[-1].position_error

    @property
    def current_heading_error(self) -> float:
        if not self._samples:
            return 0.0
        return self._samples[-1].heading_error

    @property
    def elapsed_time(self) -> float:
        if self._start_time is None:
            return 0.0
        return time.perf_counter() - self._start_time

    def get_recent(self, count: int = 200) -> List[ErrorSample]:
        if count >= len(self._samples):
            return list(self._samples)
        return list(self._samples)[-count:]

    def mean_position_error(self, window: int = 100) -> float:
        recent = self.get_recent(window)
        if not recent:
            return 0.0
        return sum(s.position_error for s in recent) / len(recent)

    def mean_heading_error(self, window: int = 100) -> float:
        recent = self.get_recent(window)
        if not recent:
            return 0.0
        return sum(s.heading_error for s in recent) / len(recent)

    def statistics(self, window: int = 200) -> dict:
        recent = self.get_recent(window)
        if not recent:
            return {
                "mean_position_error": 0.0,
                "max_position_error": 0.0,
                "mean_heading_error": 0.0,
                "max_heading_error": 0.0,
                "peak_position_error": self.peak_position_error,
                "peak_heading_error": self.peak_heading_error,
                "sample_count": 0,
                "elapsed_time": self.elapsed_time,
            }
        pos = [s.position_error for s in recent]
        head = [s.heading_error for s in recent]
        return {
            "mean_position_error": sum(pos) / len(pos),
            "max_position_error": max(pos),
            "mean_heading_error": sum(head) / len(head),
            "max_heading_error": max(head),
            "peak_position_error": self.peak_position_error,
            "peak_heading_error": self.peak_heading_error,
            "sample_count": len(recent),
            "elapsed_time": self.elapsed_time,
            "current_dx": self.total_dx,
            "current_dy": self.total_dy,
            "current_dheading": self.total_dheading,
        }

    @staticmethod
    def _normalize(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))
