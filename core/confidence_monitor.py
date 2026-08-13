"""
ConfidenceMonitor – continuous multi-factor localization confidence estimation.
Publishes recovery-request events when confidence falls below thresholds.
"""

from __future__ import annotations

import time
from enum import Enum, auto
from typing import Callable, Dict, List, Optional, Tuple

from core.confidence_history import ConfidenceHistory
from core.confidence_metrics import ConfidenceMetrics, ConfidenceTrend, MetricSnapshot
from core.confidence_visualizer import ConfidenceVisualizer
from core.threshold_manager import ThresholdManager


class ConfidenceLevel(Enum):
    EXCELLENT = "Excellent"
    GOOD = "Good"
    MODERATE = "Moderate"
    POOR = "Poor"
    CRITICAL = "Critical"


class ConfidenceEvent(Enum):
    CONFIDENCE_UPDATED = auto()
    WARNING_THRESHOLD = auto()
    CRITICAL_THRESHOLD = auto()
    RECOVERY_REQUESTED = auto()
    RECOVERY_CANCELLED = auto()


EventCallback = Callable[[ConfidenceEvent, dict], None]


class ConfidenceMonitor:
    """
    High-level confidence estimation system.
    Call update() every frame with the latest localization / drift signals.
    """

    def __init__(
        self,
        thresholds: Optional[ThresholdManager] = None,
    ) -> None:
        self.thresholds = thresholds or ThresholdManager()
        self.metrics = ConfidenceMetrics()
        self.history = ConfidenceHistory(capacity=10_000)
        self.visualizer = ConfidenceVisualizer()

        self.enabled: bool = True
        self.recovery_required: bool = False
        self._manual_recovery: bool = False
        self._last_level: ConfidenceLevel = ConfidenceLevel.EXCELLENT
        self._listeners: List[EventCallback] = []
        self._last_update_time = time.perf_counter()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def reset(self) -> None:
        self.metrics.reset()
        self.history.clear()
        self.recovery_required = False
        self._manual_recovery = False
        self._last_level = ConfidenceLevel.EXCELLENT
        self._emit(ConfidenceEvent.RECOVERY_CANCELLED, {})

    # ------------------------------------------------------------------
    # Event system (compatible with future EventManager integration)
    # ------------------------------------------------------------------

    def add_listener(self, callback: EventCallback) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback: EventCallback) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def _emit(self, event: ConfidenceEvent, payload: dict) -> None:
        for cb in self._listeners:
            try:
                cb(event, payload)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Core update
    # ------------------------------------------------------------------

    def update(
        self,
        position_error: float = 0.0,
        heading_error: float = 0.0,
        covariance_trace: float = 0.0,
        uncertainty: float = 0.0,
        drift_magnitude: float = 0.0,
        odometry_quality: float = 1.0,
        sensor_consistency: float = 1.0,
        landmark_visibility: float = 1.0,
        recovery_bonus: float = 0.0,
        dt: Optional[float] = None,
    ) -> float:
        """
        Evaluate confidence from the supplied signals.
        Returns the filtered confidence percentage (0–100).
        """
        if not self.enabled:
            return self.metrics.filtered_confidence

        now = time.perf_counter()
        if dt is None:
            dt = max(1e-6, now - self._last_update_time)
        self._last_update_time = now

        snap = MetricSnapshot(
            position_error=position_error,
            heading_error=heading_error,
            covariance_trace=covariance_trace,
            uncertainty=uncertainty,
            drift_magnitude=drift_magnitude,
            odometry_quality=odometry_quality,
            sensor_consistency=sensor_consistency,
            landmark_visibility=landmark_visibility,
            recovery_bonus=recovery_bonus,
        )

        confidence = self.metrics.calculate(snap)
        trend = self.metrics.detect_trend(
            rapid_threshold=-self.thresholds.rapid_drop_rate * 0.3
        )
        level = self._score_to_level(confidence)

        # Recovery decision
        prev_recovery = self.recovery_required
        self.recovery_required = self._evaluate_recovery(
            confidence, trend, position_error, heading_error,
            covariance_trace, uncertainty, dt
        )

        self.history.append(
            confidence=confidence,
            raw_confidence=self.metrics.raw_confidence,
            drift=drift_magnitude,
            position_error=position_error,
            heading_error=heading_error,
            covariance=covariance_trace,
            uncertainty=uncertainty,
            trend=trend.value,
            recovery_triggered=self.recovery_required,
            timestamp=now,
        )

        # Events
        self._emit(ConfidenceEvent.CONFIDENCE_UPDATED, {
            "confidence": confidence,
            "level": level.value,
            "trend": trend.value,
        })

        if confidence < self.thresholds.warning_threshold and self._last_level not in (
            ConfidenceLevel.POOR, ConfidenceLevel.CRITICAL
        ):
            self._emit(ConfidenceEvent.WARNING_THRESHOLD, {"confidence": confidence})

        if confidence < self.thresholds.critical_threshold:
            self._emit(ConfidenceEvent.CRITICAL_THRESHOLD, {"confidence": confidence})

        if self.recovery_required and not prev_recovery:
            self._emit(ConfidenceEvent.RECOVERY_REQUESTED, {
                "confidence": confidence,
                "level": level.value,
            })
        elif not self.recovery_required and prev_recovery:
            self._emit(ConfidenceEvent.RECOVERY_CANCELLED, {"confidence": confidence})

        self._last_level = level
        return confidence

    def _evaluate_recovery(
        self,
        confidence: float,
        trend: ConfidenceTrend,
        position_error: float,
        heading_error: float,
        covariance: float,
        uncertainty: float,
        dt: float,
    ) -> bool:
        if self._manual_recovery:
            return True

        thr = self.thresholds
        if confidence < thr.recovery_threshold:
            return True
        if confidence < thr.emergency_threshold:
            return True
        if position_error > thr.max_position_error:
            return True
        if heading_error > thr.max_heading_error:
            return True
        if covariance > thr.max_covariance_trace:
            return True
        if uncertainty > thr.max_uncertainty:
            return True
        if trend == ConfidenceTrend.RAPID_FAILURE:
            return True
        # Rapid drop detection via slope
        if self.metrics.slope < -thr.rapid_drop_rate * dt * 10:
            return True
        return False

    def _score_to_level(self, score: float) -> ConfidenceLevel:
        thr = self.thresholds
        if score >= thr.excellent_min:
            return ConfidenceLevel.EXCELLENT
        if score >= thr.good_min:
            return ConfidenceLevel.GOOD
        if score >= thr.moderate_min:
            return ConfidenceLevel.MODERATE
        if score >= thr.poor_min:
            return ConfidenceLevel.POOR
        return ConfidenceLevel.CRITICAL

    # ------------------------------------------------------------------
    # Manual recovery control
    # ------------------------------------------------------------------

    def request_recovery(self) -> None:
        self._manual_recovery = True
        self.recovery_required = True
        self._emit(ConfidenceEvent.RECOVERY_REQUESTED, {"manual": True})

    def cancel_recovery(self) -> None:
        self._manual_recovery = False
        self.recovery_required = False
        self._emit(ConfidenceEvent.RECOVERY_CANCELLED, {"manual": True})

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def calculate_confidence(self, **kwargs) -> float:
        return self.update(**kwargs)

    def get_confidence(self) -> float:
        return self.metrics.filtered_confidence

    def get_raw_confidence(self) -> float:
        return self.metrics.raw_confidence

    def get_level(self) -> ConfidenceLevel:
        return self._score_to_level(self.metrics.filtered_confidence)

    def get_level_name(self) -> str:
        return self.get_level().value

    def get_trend(self) -> ConfidenceTrend:
        return self.metrics.detect_trend()

    def get_metrics(self) -> dict:
        return self.metrics.to_dict()

    def get_history(self) -> ConfidenceHistory:
        return self.history

    def is_recovery_required(self) -> bool:
        return self.recovery_required

    def set_threshold(self, name: str, value: float) -> None:
        self.thresholds.set_threshold(name, value)

    def get_threshold(self, name: str) -> float:
        return self.thresholds.get_threshold(name)

    # ------------------------------------------------------------------
    # Visualization delegates
    # ------------------------------------------------------------------

    def draw_confidence_bar(self, surface, rect, animate: bool = True) -> None:
        self.visualizer.draw_confidence_bar(
            surface, self.get_confidence(), rect, animate=animate
        )

    def draw_gauge(self, surface, center, radius: int = 48) -> None:
        self.visualizer.draw_gauge(surface, self.get_confidence(), center, radius)

    def draw_trend_arrow(self, surface, pos, size: int = 16) -> None:
        self.visualizer.draw_trend_arrow(surface, self.get_trend().value, pos, size)

    def draw_history_graph(self, surface, rect, count: int = 120) -> None:
        values = self.history.get_confidence_series(count)
        self.visualizer.draw_history_graph(
            surface, values, rect,
            thresholds=(
                self.thresholds.warning_threshold,
                self.thresholds.critical_threshold,
            ),
        )

    def draw_status_panel(
        self,
        surface,
        rect,
        drift: float = 0.0,
        error: float = 0.0,
        covariance: float = 0.0,
        font=None,
    ) -> None:
        self.visualizer.draw_status_panel(
            surface, rect,
            confidence=self.get_confidence(),
            level=self.get_level_name(),
            trend=self.get_trend().value,
            drift=drift,
            error=error,
            covariance=covariance,
            recovery_required=self.recovery_required,
            font=font,
        )

    def draw_recovery_indicator(self, surface, pos, font=None) -> None:
        self.visualizer.draw_recovery_indicator(
            surface, self.recovery_required, pos, font
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "confidence": self.get_confidence(),
            "raw_confidence": self.get_raw_confidence(),
            "level": self.get_level_name(),
            "trend": self.get_trend().value,
            "recovery_required": self.recovery_required,
            "enabled": self.enabled,
            "metrics": self.get_metrics(),
            "history": self.history.to_dict(),
            "thresholds": self.thresholds.to_dict(),
        }
