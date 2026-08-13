"""
Reward model that scores the quality of a recovery attempt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class RecoveryOutcome:
    """All signals describing a single recovery attempt."""
    landmark_id: str
    success: bool
    duration: float = 0.0
    pose_error_before: float = 0.0
    pose_error_after: float = 0.0
    confidence_before: float = 0.0
    confidence_after: float = 0.0
    travel_distance: float = 0.0
    attempt_number: int = 1


class RewardModel:
    """
    Computes a scalar reward in approximately [-1, +1] from a RecoveryOutcome.
    Positive rewards reinforce successful, fast, high-impact recoveries.
    """

    def __init__(
        self,
        success_bonus: float = 0.55,
        failure_penalty: float = -0.45,
        speed_weight: float = 0.18,
        confidence_weight: float = 0.15,
        error_reduction_weight: float = 0.12,
        distance_penalty_weight: float = 0.05,
        target_duration: float = 12.0,
        max_useful_error: float = 120.0,
    ) -> None:
        self.success_bonus = success_bonus
        self.failure_penalty = failure_penalty
        self.speed_weight = speed_weight
        self.confidence_weight = confidence_weight
        self.error_reduction_weight = error_reduction_weight
        self.distance_penalty_weight = distance_penalty_weight
        self.target_duration = target_duration
        self.max_useful_error = max_useful_error

    def calculate(self, outcome: RecoveryOutcome) -> float:
        if outcome.success:
            reward = self.success_bonus
        else:
            reward = self.failure_penalty

        # Speed component (faster → higher reward)
        if outcome.duration > 0:
            speed_factor = max(0.0, 1.0 - outcome.duration / (self.target_duration * 2.5))
            if outcome.success:
                reward += self.speed_weight * speed_factor
            else:
                reward -= self.speed_weight * (1.0 - speed_factor) * 0.5

        # Confidence improvement
        conf_gain = outcome.confidence_after - outcome.confidence_before
        conf_norm = max(-1.0, min(1.0, conf_gain / 50.0))
        reward += self.confidence_weight * conf_norm

        # Pose-error reduction
        err_reduction = outcome.pose_error_before - outcome.pose_error_after
        err_norm = max(-1.0, min(1.0, err_reduction / self.max_useful_error))
        reward += self.error_reduction_weight * err_norm

        # Mild penalty for very long travel
        if outcome.travel_distance > 400:
            overshoot = (outcome.travel_distance - 400) / 600.0
            reward -= self.distance_penalty_weight * min(1.0, overshoot)

        return max(-1.0, min(1.0, reward))

    def to_dict(self) -> dict:
        return {
            "success_bonus": self.success_bonus,
            "failure_penalty": self.failure_penalty,
            "speed_weight": self.speed_weight,
            "confidence_weight": self.confidence_weight,
            "error_reduction_weight": self.error_reduction_weight,
            "distance_penalty_weight": self.distance_penalty_weight,
            "target_duration": self.target_duration,
        }
