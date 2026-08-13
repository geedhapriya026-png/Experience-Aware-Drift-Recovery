"""
ReliabilityLearningEngine – core experience-based learning for landmark reliability.
"""

from __future__ import annotations

import time
from enum import Enum, auto
from typing import Callable, List, Optional

from learning.experience_buffer import Experience, ExperienceBuffer
from learning.learning_statistics import LearningStatistics
from learning.reward_model import RecoveryOutcome, RewardModel
from learning.trust_updater import ReliabilityTrend, TrustLevel, TrustUpdater


class LearningEvent(Enum):
    LEARNING_STARTED = auto()
    LEARNING_COMPLETED = auto()
    RELIABILITY_UPDATED = auto()
    LANDMARK_PROMOTED = auto()
    LANDMARK_DEMOTED = auto()


EventCallback = Callable[[LearningEvent, dict], None]


class ReliabilityLearningEngine:
    """
    Processes recovery outcomes, computes rewards, updates reliability scores
    and maintains an experience buffer + statistics.
    Persistence is handled by the LearningManager / MemoryManager.
    """

    def __init__(
        self,
        reward_model: Optional[RewardModel] = None,
        trust_updater: Optional[TrustUpdater] = None,
        buffer_capacity: int = 5_000,
    ) -> None:
        self.reward_model = reward_model or RewardModel()
        self.trust_updater = trust_updater or TrustUpdater()
        self.buffer = ExperienceBuffer(capacity=buffer_capacity)
        self.statistics = LearningStatistics()
        self._listeners: List[EventCallback] = []
        self.enabled: bool = True

    # ------------------------------------------------------------------
    # Event system
    # ------------------------------------------------------------------

    def add_listener(self, callback: EventCallback) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback: EventCallback) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def _emit(self, event: LearningEvent, payload: dict) -> None:
        for cb in self._listeners:
            try:
                cb(event, payload)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Core learning step
    # ------------------------------------------------------------------

    def update_learning(
        self,
        landmark_id: str,
        landmark_name: str,
        old_reliability: float,
        success: bool,
        duration: float = 0.0,
        pose_error_before: float = 0.0,
        pose_error_after: float = 0.0,
        confidence_before: float = 0.0,
        confidence_after: float = 0.0,
        travel_distance: float = 0.0,
        attempt_number: int = 1,
    ) -> dict:
        """
        Full learning cycle for one recovery attempt.
        Returns a result dict containing reward, new reliability, trust, trend.
        """
        if not self.enabled:
            return {
                "reward": 0.0,
                "old_reliability": old_reliability,
                "new_reliability": old_reliability,
                "trust_level": self.trust_updater.score_to_trust(old_reliability).value,
                "trend": ReliabilityTrend.STABLE.value,
            }

        self._emit(LearningEvent.LEARNING_STARTED, {"landmark_id": landmark_id})

        outcome = RecoveryOutcome(
            landmark_id=landmark_id,
            success=success,
            duration=duration,
            pose_error_before=pose_error_before,
            pose_error_after=pose_error_after,
            confidence_before=confidence_before,
            confidence_after=confidence_after,
            travel_distance=travel_distance,
            attempt_number=attempt_number,
        )

        reward = self.calculate_reward(outcome)
        new_rel, trust, trend = self.update_reliability(old_reliability, reward, success)

        # Experience buffer
        exp = Experience(
            landmark_id=landmark_id,
            reward=reward,
            success=success,
            reliability_before=old_reliability,
            reliability_after=new_rel,
            duration=duration,
            confidence_gain=confidence_after - confidence_before,
            pose_error_reduction=pose_error_before - pose_error_after,
            timestamp=time.time(),
        )
        self.buffer.add(exp)

        # Statistics
        self.statistics.record(
            landmark_id=landmark_id,
            name=landmark_name,
            reward=reward,
            success=success,
            reliability_before=old_reliability,
            reliability_after=new_rel,
        )

        # Promotion / demotion events
        old_trust = self.trust_updater.score_to_trust(old_reliability)
        if trust.value != old_trust.value:
            if list(TrustLevel).index(trust) < list(TrustLevel).index(old_trust):
                # lower index = higher trust
                self._emit(LearningEvent.LANDMARK_PROMOTED, {
                    "landmark_id": landmark_id,
                    "old_trust": old_trust.value,
                    "new_trust": trust.value,
                })
            else:
                self._emit(LearningEvent.LANDMARK_DEMOTED, {
                    "landmark_id": landmark_id,
                    "old_trust": old_trust.value,
                    "new_trust": trust.value,
                })

        result = {
            "landmark_id": landmark_id,
            "reward": reward,
            "old_reliability": old_reliability,
            "new_reliability": new_rel,
            "trust_level": trust.value,
            "trend": trend.value,
            "success": success,
        }

        self._emit(LearningEvent.RELIABILITY_UPDATED, result)
        self._emit(LearningEvent.LEARNING_COMPLETED, result)
        return result

    def calculate_reward(self, outcome: RecoveryOutcome) -> float:
        return self.reward_model.calculate(outcome)

    def update_reliability(
        self,
        old_reliability: float,
        reward: float,
        success: bool,
    ) -> tuple:
        return self.trust_updater.update(old_reliability, reward, success)

    def get_landmark_score(self, landmark_id: str) -> Optional[dict]:
        """Return the most recent experience for a landmark, if any."""
        exps = self.buffer.get_for_landmark(landmark_id, limit=1)
        if not exps:
            return None
        e = exps[-1]
        return {
            "landmark_id": e.landmark_id,
            "reliability": e.reliability_after,
            "last_reward": e.reward,
            "success": e.success,
        }

    def get_learning_statistics(self) -> dict:
        return self.statistics.to_dict()

    def get_learning_history(self, count: int = 100) -> list:
        return [
            {
                "landmark_id": e.landmark_id,
                "reward": e.reward,
                "success": e.success,
                "reliability_before": e.reliability_before,
                "reliability_after": e.reliability_after,
                "timestamp": e.timestamp,
            }
            for e in self.buffer.get_recent(count)
        ]

    def get_visualization_data(self) -> dict:
        stats = self.statistics.to_dict()
        return {
            "total_steps": stats["total_steps"],
            "average_reward": stats["average_reward"],
            "reward_curve": stats["recent_curve"],
            "best_landmark": stats["best_landmark"],
            "worst_landmark": stats["worst_landmark"],
            "most_improved": stats["most_improved"],
            "most_failed": stats["most_failed"],
            "recent_experiences": self.get_learning_history(30),
        }

    def reset_learning(self) -> None:
        self.buffer.clear()
        self.statistics.reset()

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False
