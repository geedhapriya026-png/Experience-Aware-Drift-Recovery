"""
Report statistics – aggregate numbers used across PDF and CSV outputs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


class ReportStatistics:
    """
    Pure computation helpers that turn raw simulation dicts into
    summary statistics suitable for reports.
    """

    @staticmethod
    def compute(data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Expected keys in *data* (all optional):
          recovery_times, recovery_successes, recovery_failures,
          confidences, drifts, pose_errors, reliabilities, rewards,
          decision_scores, distances, speeds, headings_error,
          top_landmarks, learning_steps, run_count, sim_time
        """
        recovery_times = list(data.get("recovery_times") or [])
        successes = int(data.get("recovery_successes", 0))
        failures = int(data.get("recovery_failures", 0))
        total_rec = successes + failures

        confidences = list(data.get("confidences") or [])
        drifts = list(data.get("drifts") or [])
        errors = list(data.get("pose_errors") or [])
        reliabilities = list(data.get("reliabilities") or [])
        rewards = list(data.get("rewards") or [])
        distances = list(data.get("distances") or [])
        speeds = list(data.get("speeds") or [])

        return {
            "sim_time": float(data.get("sim_time", 0)),
            "run_count": int(data.get("run_count", 0)),
            "learning_steps": int(data.get("learning_steps", 0)),
            # Recovery
            "total_recoveries": total_rec,
            "successful_recoveries": successes,
            "failed_recoveries": failures,
            "recovery_success_rate": successes / total_rec if total_rec else 0.0,
            "avg_recovery_time": _mean(recovery_times),
            "median_recovery_time": _median(recovery_times),
            "min_recovery_time": min(recovery_times) if recovery_times else 0.0,
            "max_recovery_time": max(recovery_times) if recovery_times else 0.0,
            # Localization
            "avg_confidence": _mean(confidences),
            "min_confidence": min(confidences) if confidences else 0.0,
            "avg_drift": _mean(drifts),
            "max_drift": max(drifts) if drifts else 0.0,
            "avg_pose_error": _mean(errors),
            "max_pose_error": max(errors) if errors else 0.0,
            # Learning
            "avg_reliability": _mean(reliabilities),
            "avg_reward": _mean(rewards),
            # Navigation
            "total_distance": sum(distances) if distances else float(data.get("total_distance", 0)),
            "avg_speed": _mean(speeds),
            "avg_heading_error": float(data.get("avg_heading_error", 0)),
            # Decision
            "decision_count": int(data.get("decision_count", 0)),
            "decision_accuracy": float(data.get("decision_accuracy", 0)),
            # Landmarks
            "top_landmarks": list(data.get("top_landmarks") or [])[:10],
            "best_landmark": data.get("best_landmark", "—"),
            "worst_landmark": data.get("worst_landmark", "—"),
            "most_improved": data.get("most_improved", "—"),
        }

    @staticmethod
    def from_analytics(analytics_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Map an AnalyticsManager.to_dict() result into report stats."""
        stats = analytics_dict.get("statistics") or {}
        latest = analytics_dict.get("latest") or {}
        return ReportStatistics.compute({
            "recovery_successes": stats.get("total_successes", 0),
            "recovery_failures": stats.get("total_failures", 0),
            "confidences": [latest.get("confidence", 0)],
            "drifts": [latest.get("drift", 0)],
            "pose_errors": [latest.get("pose_error", 0)],
            "reliabilities": [latest.get("reliability", 0)],
            "rewards": [latest.get("learning_reward", 0)],
            "sim_time": latest.get("sim_time", 0),
            "recovery_times": [stats.get("avg_recovery_time", 0)],
        })


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _median(values: List[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 0:
        return (s[mid - 1] + s[mid]) / 2.0
    return s[mid]
