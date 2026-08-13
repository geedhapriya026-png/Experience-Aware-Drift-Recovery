"""
Trust / reliability score updater with configurable learning dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Tuple


class TrustLevel(Enum):
    HIGHLY_TRUSTED = "Highly Trusted"
    TRUSTED = "Trusted"
    MODERATELY_TRUSTED = "Moderately Trusted"
    LOW_TRUST = "Low Trust"
    AVOID = "Avoid if Possible"


class ReliabilityTrend(Enum):
    RAPID_IMPROVEMENT = "rapid_improvement"
    IMPROVING = "improving"
    STABLE = "stable"
    DECLINING = "declining"
    RAPID_DECLINE = "rapid_decline"


@dataclass
class TrustUpdater:
    """
    Applies reward-driven updates to a landmark's reliability score
    and derives trust level + trend.
    """

    learning_rate: float = 0.12
    decay_factor: float = 0.995
    failure_penalty_scale: float = 1.15
    min_reliability: float = 0.05
    max_reliability: float = 0.98
    trend_threshold: float = 0.04

    def update(
        self,
        old_reliability: float,
        reward: float,
        success: bool,
    ) -> Tuple[float, TrustLevel, ReliabilityTrend]:
        """
        Return (new_reliability, trust_level, trend).
        """
        lr = self.learning_rate
        if not success:
            lr *= self.failure_penalty_scale

        delta = lr * reward
        # Mild decay toward neutral (0.5) to prevent permanent lock-in
        decayed = old_reliability * self.decay_factor + 0.5 * (1.0 - self.decay_factor)
        new_rel = decayed + delta
        new_rel = max(self.min_reliability, min(self.max_reliability, new_rel))

        trust = self.score_to_trust(new_rel)
        trend = self.detect_trend(old_reliability, new_rel)
        return new_rel, trust, trend

    def score_to_trust(self, score: float) -> TrustLevel:
        if score >= 0.90:
            return TrustLevel.HIGHLY_TRUSTED
        if score >= 0.70:
            return TrustLevel.TRUSTED
        if score >= 0.50:
            return TrustLevel.MODERATELY_TRUSTED
        if score >= 0.30:
            return TrustLevel.LOW_TRUST
        return TrustLevel.AVOID

    def detect_trend(self, old: float, new: float) -> ReliabilityTrend:
        delta = new - old
        if delta >= self.trend_threshold * 2:
            return ReliabilityTrend.RAPID_IMPROVEMENT
        if delta >= self.trend_threshold:
            return ReliabilityTrend.IMPROVING
        if delta <= -self.trend_threshold * 2:
            return ReliabilityTrend.RAPID_DECLINE
        if delta <= -self.trend_threshold:
            return ReliabilityTrend.DECLINING
        return ReliabilityTrend.STABLE

    def to_dict(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "decay_factor": self.decay_factor,
            "failure_penalty_scale": self.failure_penalty_scale,
            "min_reliability": self.min_reliability,
            "max_reliability": self.max_reliability,
        }
