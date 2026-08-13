"""
Replay manager – before/after learning comparison and playback control.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional


class ReplayPhase(Enum):
    IDLE = auto()
    BEFORE_LEARNING = auto()
    AFTER_LEARNING = auto()
    COMPARISON = auto()  # future side-by-side


@dataclass
class Snapshot:
    """Minimal world-state snapshot captured for replay."""
    label: str
    timestamp: float
    robot_pose: tuple = (0.0, 0.0, 0.0)
    estimated_pose: tuple = (0.0, 0.0, 0.0)
    confidence: float = 100.0
    drift: float = 0.0
    recovery_time: float = 0.0
    selected_landmark: str = ""
    reliability: float = 0.5
    success: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


class ReplayManager:
    """
    Stores before/after snapshots and controls replay playback.
    """

    def __init__(self) -> None:
        self.phase = ReplayPhase.IDLE
        self.before: Optional[Snapshot] = None
        self.after: Optional[Snapshot] = None
        self.history: List[Snapshot] = []
        self.playing = False
        self.speed = 1.0
        self._elapsed = 0.0
        self._duration = 4.0

    def capture_before(self, **kwargs) -> Snapshot:
        snap = Snapshot(label="before_learning", timestamp=time.time(), **kwargs)
        self.before = snap
        self.history.append(snap)
        return snap

    def capture_after(self, **kwargs) -> Snapshot:
        snap = Snapshot(label="after_learning", timestamp=time.time(), **kwargs)
        self.after = snap
        self.history.append(snap)
        return snap

    def start_before_replay(self) -> None:
        self.phase = ReplayPhase.BEFORE_LEARNING
        self.playing = True
        self._elapsed = 0.0

    def start_after_replay(self) -> None:
        self.phase = ReplayPhase.AFTER_LEARNING
        self.playing = True
        self._elapsed = 0.0

    def pause(self) -> None:
        self.playing = False

    def resume(self) -> None:
        if self.phase != ReplayPhase.IDLE:
            self.playing = True

    def stop(self) -> None:
        self.playing = False
        self.phase = ReplayPhase.IDLE
        self._elapsed = 0.0

    def restart(self) -> None:
        self._elapsed = 0.0
        self.playing = True

    def set_speed(self, speed: float) -> None:
        self.speed = max(0.1, min(5.0, speed))

    def set_duration(self, duration: float) -> None:
        self._duration = max(1.0, duration)

    def update(self, dt: float) -> bool:
        """
        Advance replay. Returns True when the current replay segment finishes.
        """
        if not self.playing:
            return False
        self._elapsed += dt * self.speed
        if self._elapsed >= self._duration:
            self.playing = False
            return True
        return False

    def progress(self) -> float:
        return min(1.0, self._elapsed / self._duration)

    def comparison_data(self) -> Dict[str, Any]:
        """Data suitable for a future side-by-side view."""
        return {
            "before": self._snap_dict(self.before),
            "after": self._snap_dict(self.after),
            "improvement": self._improvement(),
        }

    def _improvement(self) -> Dict[str, float]:
        if not self.before or not self.after:
            return {}
        return {
            "recovery_time_delta": self.before.recovery_time - self.after.recovery_time,
            "confidence_delta": self.after.confidence - self.before.confidence,
            "reliability_delta": self.after.reliability - self.before.reliability,
            "drift_delta": self.before.drift - self.after.drift,
        }

    @staticmethod
    def _snap_dict(snap: Optional[Snapshot]) -> Optional[dict]:
        if snap is None:
            return None
        return {
            "label": snap.label,
            "timestamp": snap.timestamp,
            "robot_pose": list(snap.robot_pose),
            "estimated_pose": list(snap.estimated_pose),
            "confidence": snap.confidence,
            "drift": snap.drift,
            "recovery_time": snap.recovery_time,
            "selected_landmark": snap.selected_landmark,
            "reliability": snap.reliability,
            "success": snap.success,
        }

    def to_dict(self) -> dict:
        return {
            "phase": self.phase.name,
            "playing": self.playing,
            "progress": self.progress(),
            "speed": self.speed,
            "has_before": self.before is not None,
            "has_after": self.after is not None,
            "comparison": self.comparison_data(),
        }
