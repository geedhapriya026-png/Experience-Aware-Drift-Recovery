"""
Ring-buffer history of confidence samples for analysis and graphing.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional


@dataclass
class ConfidenceSample:
    timestamp: float
    confidence: float
    raw_confidence: float
    drift: float
    position_error: float
    heading_error: float
    covariance: float
    uncertainty: float
    trend: str
    recovery_triggered: bool


class ConfidenceHistory:
    """Fixed-capacity history of confidence evaluations."""

    def __init__(self, capacity: int = 10_000) -> None:
        self.capacity = capacity
        self._samples: Deque[ConfidenceSample] = deque(maxlen=capacity)

    def append(
        self,
        confidence: float,
        raw_confidence: float = 0.0,
        drift: float = 0.0,
        position_error: float = 0.0,
        heading_error: float = 0.0,
        covariance: float = 0.0,
        uncertainty: float = 0.0,
        trend: str = "stable",
        recovery_triggered: bool = False,
        timestamp: Optional[float] = None,
    ) -> None:
        ts = timestamp if timestamp is not None else time.perf_counter()
        self._samples.append(
            ConfidenceSample(
                timestamp=ts,
                confidence=confidence,
                raw_confidence=raw_confidence,
                drift=drift,
                position_error=position_error,
                heading_error=heading_error,
                covariance=covariance,
                uncertainty=uncertainty,
                trend=trend,
                recovery_triggered=recovery_triggered,
            )
        )

    def clear(self) -> None:
        self._samples.clear()

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def latest(self) -> Optional[ConfidenceSample]:
        if not self._samples:
            return None
        return self._samples[-1]

    def get_recent(self, count: int = 200) -> List[ConfidenceSample]:
        if count >= len(self._samples):
            return list(self._samples)
        return list(self._samples)[-count:]

    def get_confidence_series(self, count: int = 200) -> List[float]:
        return [s.confidence for s in self.get_recent(count)]

    def get_timestamps(self, count: int = 200) -> List[float]:
        return [s.timestamp for s in self.get_recent(count)]

    def mean_confidence(self, window: int = 100) -> float:
        recent = self.get_recent(window)
        if not recent:
            return 0.0
        return sum(s.confidence for s in recent) / len(recent)

    def min_confidence(self, window: int = 100) -> float:
        recent = self.get_recent(window)
        if not recent:
            return 0.0
        return min(s.confidence for s in recent)

    def recovery_count(self, window: int = 500) -> int:
        recent = self.get_recent(window)
        return sum(1 for s in recent if s.recovery_triggered)

    def to_dict(self, window: int = 100) -> dict:
        return {
            "length": len(self._samples),
            "mean_confidence": self.mean_confidence(window),
            "min_confidence": self.min_confidence(window),
            "recovery_count": self.recovery_count(window),
        }
