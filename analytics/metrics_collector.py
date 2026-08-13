"""
Metrics collector – samples simulation signals into a fixed-capacity history.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional


@dataclass
class MetricSample:
    timestamp: float
    sim_time: float = 0.0
    recovery_count: int = 0
    recovery_time: float = 0.0
    recovery_success: int = 0
    recovery_failure: int = 0
    drift: float = 0.0
    confidence: float = 100.0
    pose_error: float = 0.0
    reliability: float = 0.5
    trust_level: str = "unknown"
    decision_score: float = 0.0
    navigation_distance: float = 0.0
    learning_reward: float = 0.0
    success_rate: float = 0.0
    run_index: int = 0


class MetricsCollector:
    """Ring-buffer of MetricSample records (default 10 000)."""

    def __init__(self, capacity: int = 10_000) -> None:
        self.capacity = capacity
        self._samples: Deque[MetricSample] = deque(maxlen=capacity)
        self._paused = False

    def collect(self, **kwargs) -> MetricSample:
        if self._paused:
            return self.latest or MetricSample(timestamp=time.time())
        sample = MetricSample(
            timestamp=time.time(),
            sim_time=float(kwargs.get("sim_time", 0.0)),
            recovery_count=int(kwargs.get("recovery_count", 0)),
            recovery_time=float(kwargs.get("recovery_time", 0.0)),
            recovery_success=int(kwargs.get("recovery_success", 0)),
            recovery_failure=int(kwargs.get("recovery_failure", 0)),
            drift=float(kwargs.get("drift", 0.0)),
            confidence=float(kwargs.get("confidence", 100.0)),
            pose_error=float(kwargs.get("pose_error", 0.0)),
            reliability=float(kwargs.get("reliability", 0.5)),
            trust_level=str(kwargs.get("trust_level", "unknown")),
            decision_score=float(kwargs.get("decision_score", 0.0)),
            navigation_distance=float(kwargs.get("navigation_distance", 0.0)),
            learning_reward=float(kwargs.get("learning_reward", 0.0)),
            success_rate=float(kwargs.get("success_rate", 0.0)),
            run_index=int(kwargs.get("run_index", 0)),
        )
        self._samples.append(sample)
        return sample

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def reset(self) -> None:
        self._samples.clear()

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def latest(self) -> Optional[MetricSample]:
        if not self._samples:
            return None
        return self._samples[-1]

    def get_recent(self, count: int = 500) -> List[MetricSample]:
        if count >= len(self._samples):
            return list(self._samples)
        return list(self._samples)[-count:]

    def series(self, field: str, count: int = 500) -> List[float]:
        return [float(getattr(s, field, 0)) for s in self.get_recent(count)]

    def timestamps(self, count: int = 500) -> List[float]:
        return [s.sim_time for s in self.get_recent(count)]

    def to_dicts(self, count: int = 1000) -> List[Dict]:
        return [
            {
                "timestamp": s.timestamp,
                "sim_time": s.sim_time,
                "recovery_count": s.recovery_count,
                "recovery_time": s.recovery_time,
                "recovery_success": s.recovery_success,
                "recovery_failure": s.recovery_failure,
                "drift": s.drift,
                "confidence": s.confidence,
                "pose_error": s.pose_error,
                "reliability": s.reliability,
                "decision_score": s.decision_score,
                "learning_reward": s.learning_reward,
                "success_rate": s.success_rate,
                "run_index": s.run_index,
            }
            for s in self.get_recent(count)
        ]
