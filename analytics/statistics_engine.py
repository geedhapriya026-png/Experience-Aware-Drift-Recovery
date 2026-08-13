"""
Statistics engine – aggregate metrics over the collected sample history.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

from analytics.metrics_collector import MetricSample, MetricsCollector


class StatisticsEngine:
    """Computes summary statistics from a MetricsCollector."""

    def __init__(self, collector: Optional[MetricsCollector] = None) -> None:
        self.collector = collector or MetricsCollector()

    def set_collector(self, collector: MetricsCollector) -> None:
        self.collector = collector

    def compute(self, window: int = 500) -> Dict:
        samples = self.collector.get_recent(window)
        if not samples:
            return self._empty()

        recovery_times = [s.recovery_time for s in samples if s.recovery_time > 0]
        confidences = [s.confidence for s in samples]
        drifts = [s.drift for s in samples]
        errors = [s.pose_error for s in samples]
        reliabilities = [s.reliability for s in samples]
        rewards = [s.learning_reward for s in samples]
        successes = sum(s.recovery_success for s in samples)
        failures = sum(s.recovery_failure for s in samples)
        total_rec = successes + failures

        return {
            "sample_count": len(samples),
            "avg_recovery_time": self._mean(recovery_times),
            "median_recovery_time": self._median(recovery_times),
            "max_recovery_time": max(recovery_times) if recovery_times else 0.0,
            "min_recovery_time": min(recovery_times) if recovery_times else 0.0,
            "recovery_success_rate": successes / total_rec if total_rec else 0.0,
            "total_successes": successes,
            "total_failures": failures,
            "avg_confidence": self._mean(confidences),
            "avg_drift": self._mean(drifts),
            "max_drift": max(drifts) if drifts else 0.0,
            "avg_pose_error": self._mean(errors),
            "max_pose_error": max(errors) if errors else 0.0,
            "avg_reliability": self._mean(reliabilities),
            "avg_reward": self._mean(rewards),
            "latest_confidence": samples[-1].confidence,
            "latest_drift": samples[-1].drift,
            "latest_pose_error": samples[-1].pose_error,
            "latest_reliability": samples[-1].reliability,
        }

    def summary_panel(self, window: int = 500) -> Dict:
        stats = self.compute(window)
        samples = self.collector.get_recent(window)
        best_rel = max((s.reliability for s in samples), default=0.0)
        return {
            **stats,
            "total_runs": samples[-1].run_index if samples else 0,
            "best_reliability_seen": best_rel,
        }

    @staticmethod
    def _mean(values: List[float]) -> float:
        if not values:
            return 0.0
        return sum(values) / len(values)

    @staticmethod
    def _median(values: List[float]) -> float:
        if not values:
            return 0.0
        s = sorted(values)
        n = len(s)
        mid = n // 2
        if n % 2 == 0:
            return (s[mid - 1] + s[mid]) / 2.0
        return s[mid]

    @staticmethod
    def _empty() -> Dict:
        return {
            "sample_count": 0,
            "avg_recovery_time": 0.0,
            "median_recovery_time": 0.0,
            "max_recovery_time": 0.0,
            "min_recovery_time": 0.0,
            "recovery_success_rate": 0.0,
            "total_successes": 0,
            "total_failures": 0,
            "avg_confidence": 0.0,
            "avg_drift": 0.0,
            "max_drift": 0.0,
            "avg_pose_error": 0.0,
            "max_pose_error": 0.0,
            "avg_reliability": 0.0,
            "avg_reward": 0.0,
            "latest_confidence": 0.0,
            "latest_drift": 0.0,
            "latest_pose_error": 0.0,
            "latest_reliability": 0.0,
        }
