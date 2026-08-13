"""
Trend analyzer – detects improving / stable / declining patterns in metrics.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from analytics.metrics_collector import MetricsCollector


class Trend(Enum):
    IMPROVING = "improving"
    STABLE = "stable"
    DECLINING = "declining"
    RAPID_IMPROVEMENT = "rapid_improvement"
    RAPID_DECLINE = "rapid_decline"
    SATURATED = "saturated"
    GROWING = "growing"  # for drift / error (bad growth)


class TrendAnalyzer:
    """Simple linear-regression slope based trend detection."""

    def __init__(
        self,
        collector: Optional[MetricsCollector] = None,
        window: int = 40,
        slope_threshold: float = 0.05,
    ) -> None:
        self.collector = collector or MetricsCollector()
        self.window = window
        self.slope_threshold = slope_threshold

    def set_collector(self, collector: MetricsCollector) -> None:
        self.collector = collector

    def analyze_field(self, field: str, invert: bool = False) -> Trend:
        """
        Analyze trend for a numeric field.
        invert=True means lower values are better (e.g. recovery_time, drift).
        """
        values = self.collector.series(field, self.window)
        if len(values) < 5:
            return Trend.STABLE
        slope = self._slope(values)
        if invert:
            slope = -slope

        thr = self.slope_threshold
        # Saturation: flat near high performance
        if abs(slope) < thr * 0.3 and values[-1] > 0.85 and not invert:
            return Trend.SATURATED
        if slope >= thr * 2:
            return Trend.RAPID_IMPROVEMENT
        if slope >= thr:
            return Trend.IMPROVING
        if slope <= -thr * 2:
            return Trend.RAPID_DECLINE
        if slope <= -thr:
            return Trend.DECLINING
        return Trend.STABLE

    def full_analysis(self) -> Dict[str, str]:
        return {
            "recovery_time": self.analyze_field("recovery_time", invert=True).value,
            "reliability": self.analyze_field("reliability").value,
            "confidence": self.analyze_field("confidence").value,
            "drift": self._drift_trend().value,
            "pose_error": self.analyze_field("pose_error", invert=True).value,
            "learning_reward": self.analyze_field("learning_reward").value,
            "success_rate": self.analyze_field("success_rate").value,
        }

    def _drift_trend(self) -> Trend:
        values = self.collector.series("drift", self.window)
        if len(values) < 5:
            return Trend.STABLE
        slope = self._slope(values)
        if slope >= self.slope_threshold:
            return Trend.GROWING
        if slope <= -self.slope_threshold:
            return Trend.IMPROVING  # drift decreasing = good
        return Trend.STABLE

    @staticmethod
    def _slope(values: List[float]) -> float:
        n = len(values)
        if n < 2:
            return 0.0
        x_mean = (n - 1) / 2.0
        y_mean = sum(values) / n
        num = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(values))
        den = sum((i - x_mean) ** 2 for i in range(n))
        return num / den if den > 1e-12 else 0.0
