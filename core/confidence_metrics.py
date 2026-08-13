"""
Metrics engine that converts raw localization signals into a
weighted confidence score and trend indicators.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Optional, Tuple


class ConfidenceTrend(Enum):
    IMPROVING = "improving"
    STABLE = "stable"
    DEGRADING = "degrading"
    RAPID_FAILURE = "rapid_failure"


@dataclass
class MetricSnapshot:
    """One instantaneous set of localization quality signals."""
    position_error: float = 0.0
    heading_error: float = 0.0
    covariance_trace: float = 0.0
    uncertainty: float = 0.0
    drift_magnitude: float = 0.0
    odometry_quality: float = 1.0          # 0..1
    sensor_consistency: float = 1.0        # 0..1
    landmark_visibility: float = 1.0       # 0..1 (placeholder)
    recovery_bonus: float = 0.0            # placeholder


class ConfidenceMetrics:
    """
    Computes raw, filtered and normalised confidence from multiple inputs.
    Also tracks moving averages, slope and trend.
    """

    # Relative weights for the weighted sum (must sum ~1.0)
    WEIGHTS = {
        "position_error": 0.28,
        "heading_error": 0.18,
        "covariance": 0.12,
        "uncertainty": 0.12,
        "drift": 0.15,
        "odometry": 0.07,
        "sensor": 0.05,
        "landmark": 0.03,
    }

    def __init__(
        self,
        filter_alpha: float = 0.18,
        trend_window: int = 30,
    ) -> None:
        self.filter_alpha = filter_alpha
        self.trend_window = trend_window

        self.raw_confidence: float = 100.0
        self.filtered_confidence: float = 100.0
        self.normalized_confidence: float = 100.0

        self._history: Deque[float] = deque(maxlen=max(10, trend_window * 3))
        self._prev_filtered: float = 100.0
        self._slope: float = 0.0

    def reset(self) -> None:
        self.raw_confidence = 100.0
        self.filtered_confidence = 100.0
        self.normalized_confidence = 100.0
        self._history.clear()
        self._prev_filtered = 100.0
        self._slope = 0.0

    def calculate(self, snap: MetricSnapshot) -> float:
        """
        Compute a 0–100 confidence score from the supplied snapshot.
        Returns the filtered confidence.
        """
        # Individual quality terms (higher = better)
        pos_q = self._error_to_quality(snap.position_error, good=8.0, bad=90.0)
        head_q = self._error_to_quality(snap.heading_error, good=0.04, bad=0.6)
        cov_q = self._error_to_quality(snap.covariance_trace, good=50.0, bad=3000.0)
        unc_q = self._error_to_quality(snap.uncertainty, good=5.0, bad=80.0)
        drift_q = self._error_to_quality(snap.drift_magnitude, good=5.0, bad=120.0)
        odo_q = max(0.0, min(1.0, snap.odometry_quality))
        sens_q = max(0.0, min(1.0, snap.sensor_consistency))
        lm_q = max(0.0, min(1.0, snap.landmark_visibility))

        w = self.WEIGHTS
        raw = 100.0 * (
            w["position_error"] * pos_q
            + w["heading_error"] * head_q
            + w["covariance"] * cov_q
            + w["uncertainty"] * unc_q
            + w["drift"] * drift_q
            + w["odometry"] * odo_q
            + w["sensor"] * sens_q
            + w["landmark"] * lm_q
        )
        # Optional recovery history bonus (placeholder)
        raw = min(100.0, raw + snap.recovery_bonus)
        self.raw_confidence = max(0.0, min(100.0, raw))

        # Exponential moving average filter
        a = self.filter_alpha
        self.filtered_confidence = (
            a * self.raw_confidence + (1.0 - a) * self.filtered_confidence
        )
        self.normalized_confidence = self.filtered_confidence

        self._history.append(self.filtered_confidence)
        self._update_slope()
        return self.filtered_confidence

    def _error_to_quality(self, error: float, good: float, bad: float) -> float:
        """Map an error magnitude to a 0..1 quality score."""
        if error <= good:
            return 1.0
        if error >= bad:
            return 0.0
        return 1.0 - (error - good) / (bad - good)

    def _update_slope(self) -> None:
        if len(self._history) < 5:
            self._slope = 0.0
            return
        recent = list(self._history)[-self.trend_window :]
        n = len(recent)
        if n < 2:
            self._slope = 0.0
            return
        # Simple linear regression slope
        x_mean = (n - 1) / 2.0
        y_mean = sum(recent) / n
        num = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(recent))
        den = sum((i - x_mean) ** 2 for i in range(n))
        self._slope = num / den if den > 1e-9 else 0.0

    @property
    def confidence_percentage(self) -> float:
        return self.filtered_confidence

    @property
    def slope(self) -> float:
        return self._slope

    @property
    def variance(self) -> float:
        if len(self._history) < 3:
            return 0.0
        vals = list(self._history)
        mean = sum(vals) / len(vals)
        return sum((v - mean) ** 2 for v in vals) / len(vals)

    @property
    def stability(self) -> float:
        """0..1 stability score (inverse of normalised variance)."""
        return max(0.0, min(1.0, 1.0 - self.variance / 400.0))

    def detect_trend(self, rapid_threshold: float = -8.0) -> ConfidenceTrend:
        s = self._slope
        if s <= rapid_threshold:
            return ConfidenceTrend.RAPID_FAILURE
        if s < -1.5:
            return ConfidenceTrend.DEGRADING
        if s > 1.5:
            return ConfidenceTrend.IMPROVING
        return ConfidenceTrend.STABLE

    def moving_average(self, window: int = 20) -> float:
        if not self._history:
            return self.filtered_confidence
        vals = list(self._history)[-window:]
        return sum(vals) / len(vals)

    def to_dict(self) -> dict:
        return {
            "raw": self.raw_confidence,
            "filtered": self.filtered_confidence,
            "normalized": self.normalized_confidence,
            "percentage": self.confidence_percentage,
            "slope": self._slope,
            "variance": self.variance,
            "stability": self.stability,
            "trend": self.detect_trend().value,
            "moving_average": self.moving_average(),
        }
