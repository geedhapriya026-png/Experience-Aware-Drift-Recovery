"""
LearningManager – bridges the ReliabilityLearningEngine with the
persistent Landmark Memory Bank so that every learning step is saved.
"""

from __future__ import annotations

import time
from typing import Optional, Sequence

from learning.landmark_memory import LandmarkMemory
from learning.landmark_model import LandmarkModel
from learning.reliability_engine import ReliabilityLearningEngine
from learning.reward_model import RecoveryOutcome


class LearningManager:
    """
    High-level façade used by the recovery pipeline.
    Call process_recovery_result() after every recovery attempt;
    the manager updates in-memory models, the learning engine and SQLite.
    """

    def __init__(
        self,
        memory: Optional[LandmarkMemory] = None,
        engine: Optional[ReliabilityLearningEngine] = None,
    ) -> None:
        self.memory = memory or LandmarkMemory()
        self.engine = engine or ReliabilityLearningEngine()
        self._ready = False

    def initialize(self) -> None:
        self.memory.initialize()
        self._ready = True

    def ensure_ready(self) -> None:
        if not self._ready:
            self.initialize()

    # ------------------------------------------------------------------
    # Main learning entry point
    # ------------------------------------------------------------------

    def process_recovery_result(
        self,
        landmark_id: str,
        success: bool,
        duration: float = 0.0,
        pose_error_before: float = 0.0,
        pose_error_after: float = 0.0,
        confidence_before: float = 0.0,
        confidence_after: float = 0.0,
        travel_distance: float = 0.0,
    ) -> dict:
        """
        Full learning + persistence cycle for one recovery outcome.
        Returns the learning result dict from the engine.
        """
        self.ensure_ready()
        lm = self.memory.get_landmark(landmark_id)
        if lm is None:
            return {
                "error": "landmark_not_found",
                "landmark_id": landmark_id,
            }

        old_rel = lm.reliability_score
        result = self.engine.update_learning(
            landmark_id=landmark_id,
            landmark_name=lm.name,
            old_reliability=old_rel,
            success=success,
            duration=duration,
            pose_error_before=pose_error_before,
            pose_error_after=pose_error_after,
            confidence_before=confidence_before,
            confidence_after=confidence_after,
            travel_distance=travel_distance,
            attempt_number=lm.recovery_attempts + 1,
        )

        # Apply updates to the landmark model
        new_rel = result["new_reliability"]
        lm.reliability_score = new_rel
        lm.confidence_score = min(1.0, max(0.0, confidence_after / 100.0))
        lm.trust_level = result["trust_level"]
        lm.trend = result["trend"]

        if success:
            lm.success_count += 1
        else:
            lm.failure_count += 1
        lm.recovery_attempts += 1
        lm.update_success_rate()

        # Running averages
        n = lm.recovery_attempts
        lm.avg_recovery_time += (duration - lm.avg_recovery_time) / n
        err_red = max(0.0, pose_error_before - pose_error_after)
        lm.avg_pose_error += (err_red - lm.avg_pose_error) / n
        conf_gain = confidence_after - confidence_before
        lm.avg_confidence_gain += (conf_gain - lm.avg_confidence_gain) / n
        lm.updated_time = time.time()

        # Persist via memory bank (updates reliability + recovery + learning tables)
        if success:
            self.memory.record_success(
                landmark_id=landmark_id,
                duration=duration,
                confidence_before=confidence_before,
                confidence_after=confidence_after,
                pose_error_before=pose_error_before,
                pose_error_after=pose_error_after,
            )
        else:
            self.memory.record_failure(
                landmark_id=landmark_id,
                duration=duration,
                failure_reason="recovery_failed",
                confidence_before=confidence_before,
                pose_error_before=pose_error_before,
            )

        # Ensure the reliability score from the engine is written
        lm.reliability_score = new_rel
        self.memory.update_landmark(lm)

        return result

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------

    def update_learning(self, **kwargs) -> dict:
        return self.process_recovery_result(**kwargs)

    def calculate_reward(self, outcome: RecoveryOutcome) -> float:
        return self.engine.calculate_reward(outcome)

    def update_reliability(self, old_reliability: float, reward: float, success: bool):
        return self.engine.update_reliability(old_reliability, reward, success)

    def get_landmark_score(self, landmark_id: str) -> Optional[dict]:
        return self.engine.get_landmark_score(landmark_id)

    def get_learning_statistics(self) -> dict:
        return self.engine.get_learning_statistics()

    def get_learning_history(self, count: int = 100) -> list:
        return self.engine.get_learning_history(count)

    def get_visualization_data(self) -> dict:
        data = self.engine.get_visualization_data()
        # Enrich with current top trusted landmarks from memory
        best = self.memory.get_best_landmarks(limit=10)
        data["top_trusted"] = [
            {
                "landmark_id": lm.landmark_id,
                "name": lm.name,
                "reliability": lm.reliability_score,
                "trust_level": lm.trust_level,
                "success_rate": lm.success_rate,
            }
            for lm in best
        ]
        return data

    def reset_learning(self) -> None:
        self.engine.reset_learning()

    def save_learning(self) -> None:
        self.memory.save()

    def load_learning(self) -> None:
        self.memory.load()
        self._ready = True

    def get_top_trusted(self, limit: int = 10) -> list:
        self.ensure_ready()
        return self.memory.get_best_landmarks(limit=limit)

    def to_dict(self) -> dict:
        return {
            "statistics": self.get_learning_statistics(),
            "visualization": self.get_visualization_data(),
            "memory_stats": self.memory.get_statistics(),
        }
