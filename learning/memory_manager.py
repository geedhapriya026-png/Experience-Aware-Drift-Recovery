"""
MemoryManager – high-level facade over the persistent landmark store.
Provides convenience methods used by recovery and learning modules.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from learning.database_manager import DatabaseManager
from learning.landmark_model import LandmarkModel


class MemoryManager:
    """
    Application-facing interface to the Landmark Memory Bank.
    Loads landmarks once and keeps a lightweight in-memory cache
    that stays synchronised with SQLite.
    """

    def __init__(self, db_manager: Optional[DatabaseManager] = None) -> None:
        self.db = db_manager or DatabaseManager()
        self._cache: dict[str, LandmarkModel] = {}
        self._loaded = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        self.db.initialize()
        self.load()

    def load(self) -> None:
        landmarks = self.db.get_all_landmarks()
        self._cache = {lm.landmark_id: lm for lm in landmarks}
        self._loaded = True

    def save(self) -> None:
        """Persist every cached landmark back to the database."""
        for lm in self._cache.values():
            self.db.update_landmark(lm)

    def backup(self, path: Path) -> None:
        self.db.backup(path)

    def restore(self, path: Path) -> None:
        self.db.restore(path)
        self.load()

    def clear(self) -> None:
        self.db.clear_database()
        self._cache.clear()

    def export_csv(self, directory: Path) -> None:
        self.db.export_csv(directory)

    # ------------------------------------------------------------------
    # Landmark CRUD
    # ------------------------------------------------------------------

    def add_landmark(self, lm: LandmarkModel) -> None:
        self.db.insert_landmark(lm)
        self._cache[lm.landmark_id] = lm

    def remove_landmark(self, landmark_id: str) -> None:
        self.db.delete_landmark(landmark_id)
        self._cache.pop(landmark_id, None)

    def update_landmark(self, lm: LandmarkModel) -> None:
        self.db.update_landmark(lm)
        self._cache[lm.landmark_id] = lm

    def get_landmark(self, landmark_id: str) -> Optional[LandmarkModel]:
        if landmark_id in self._cache:
            return self._cache[landmark_id]
        lm = self.db.get_landmark(landmark_id)
        if lm is not None:
            self._cache[landmark_id] = lm
        return lm

    def get_all_landmarks(self) -> List[LandmarkModel]:
        if not self._loaded:
            self.load()
        return list(self._cache.values())

    # ------------------------------------------------------------------
    # Spatial & ranking queries
    # ------------------------------------------------------------------

    def get_nearest_landmarks(
        self,
        x: float,
        y: float,
        limit: int = 5,
        max_distance: Optional[float] = None,
    ) -> List[LandmarkModel]:
        results = self.db.get_nearest(x, y, limit=limit * 2)
        if max_distance is not None:
            results = [
                lm for lm in results
                if math.hypot(lm.position_x - x, lm.position_y - y) <= max_distance
            ]
        return results[:limit]

    def get_best_landmarks(self, limit: int = 10) -> List[LandmarkModel]:
        return self.db.get_best_by_reliability(limit=limit)

    def get_highest_success_rate(self, limit: int = 10) -> List[LandmarkModel]:
        return self.db.get_best_by_success_rate(limit=limit)

    def get_lowest_recovery_time(self, limit: int = 10) -> List[LandmarkModel]:
        return self.db.get_lowest_recovery_time(limit=limit)

    def search_by_category(self, category: str) -> List[LandmarkModel]:
        return self.db.search_by_category(category)

    def find_by_name(self, name: str) -> List[LandmarkModel]:
        name_lower = name.lower()
        return [lm for lm in self.get_all_landmarks() if name_lower in lm.name.lower()]

    # ------------------------------------------------------------------
    # Reliability & recovery recording
    # ------------------------------------------------------------------

    def record_success(
        self,
        landmark_id: str,
        duration: float,
        confidence_before: float = 0.0,
        confidence_after: float = 0.0,
        pose_error_before: float = 0.0,
        pose_error_after: float = 0.0,
        learning_rate: float = 0.08,
    ) -> None:
        lm = self.get_landmark(landmark_id)
        if lm is None:
            return

        old_rel = lm.reliability_score
        lm.success_count += 1
        lm.recovery_attempts += 1
        lm.update_success_rate()

        # Exponential moving update of averages
        n = lm.recovery_attempts
        lm.avg_recovery_time = lm.avg_recovery_time + (duration - lm.avg_recovery_time) / n
        err_reduction = max(0.0, pose_error_before - pose_error_after)
        lm.avg_pose_error = lm.avg_pose_error + (err_reduction - lm.avg_pose_error) / n
        conf_gain = confidence_after - confidence_before
        lm.avg_confidence_gain = lm.avg_confidence_gain + (conf_gain - lm.avg_confidence_gain) / n

        # Reliability reinforcement
        lm.reliability_score = min(1.0, lm.reliability_score + learning_rate * (1.0 - lm.reliability_score))
        lm.confidence_score = min(1.0, (lm.confidence_score + confidence_after / 100.0) * 0.5)
        lm.recompute_trust()
        lm.trend = "improving" if lm.reliability_score > old_rel else "stable"
        lm.updated_time = time.time()

        self.db.update_reliability(lm)
        self.db.record_recovery(
            landmark_id=landmark_id,
            duration=duration,
            success=True,
            confidence_before=confidence_before,
            confidence_after=confidence_after,
            pose_error_before=pose_error_before,
            pose_error_after=pose_error_after,
        )
        self.db.record_learning(
            landmark_id=landmark_id,
            old_reliability=old_rel,
            new_reliability=lm.reliability_score,
            reason="successful_recovery",
            learning_rate=learning_rate,
        )
        self._cache[landmark_id] = lm

    def record_failure(
        self,
        landmark_id: str,
        duration: float = 0.0,
        failure_reason: str = "unknown",
        confidence_before: float = 0.0,
        pose_error_before: float = 0.0,
        learning_rate: float = 0.06,
    ) -> None:
        lm = self.get_landmark(landmark_id)
        if lm is None:
            return

        old_rel = lm.reliability_score
        lm.failure_count += 1
        lm.recovery_attempts += 1
        lm.update_success_rate()

        lm.reliability_score = max(0.0, lm.reliability_score - learning_rate * lm.reliability_score)
        lm.recompute_trust()
        lm.trend = "degrading" if lm.reliability_score < old_rel else "stable"
        lm.updated_time = time.time()

        self.db.update_reliability(lm)
        self.db.record_recovery(
            landmark_id=landmark_id,
            duration=duration,
            success=False,
            failure_reason=failure_reason,
            confidence_before=confidence_before,
            confidence_after=confidence_before,
            pose_error_before=pose_error_before,
            pose_error_after=pose_error_before,
        )
        self.db.record_learning(
            landmark_id=landmark_id,
            old_reliability=old_rel,
            new_reliability=lm.reliability_score,
            reason=f"failed_recovery:{failure_reason}",
            learning_rate=learning_rate,
        )
        self._cache[landmark_id] = lm

    def get_statistics(self) -> dict:
        landmarks = self.get_all_landmarks()
        if not landmarks:
            return {
                "total_landmarks": 0,
                "avg_reliability": 0.0,
                "total_successes": 0,
                "total_failures": 0,
                "total_attempts": 0,
            }
        return {
            "total_landmarks": len(landmarks),
            "avg_reliability": sum(lm.reliability_score for lm in landmarks) / len(landmarks),
            "total_successes": sum(lm.success_count for lm in landmarks),
            "total_failures": sum(lm.failure_count for lm in landmarks),
            "total_attempts": sum(lm.recovery_attempts for lm in landmarks),
            "high_trust": sum(1 for lm in landmarks if lm.trust_level == "high"),
        }

    # ------------------------------------------------------------------
    # Bulk import from map engine landmarks
    # ------------------------------------------------------------------

    def import_from_map_landmarks(self, map_landmarks: Sequence) -> int:
        """
        Import landmarks produced by the map engine (core.landmark_generator.Landmark).
        Skips IDs that already exist.
        """
        added = 0
        existing_ids = set(self._cache.keys())
        for mlm in map_landmarks:
            lid = getattr(mlm, "landmark_id", None)
            if lid is None or lid in existing_ids:
                continue
            model = LandmarkModel(
                landmark_id=lid,
                name=getattr(mlm, "name", f"Landmark-{lid}"),
                category=getattr(mlm, "category", "Unknown"),
                position_x=float(mlm.position[0]),
                position_y=float(mlm.position[1]),
                descriptor=getattr(mlm, "feature_descriptor", None),
                descriptor_length=int(getattr(mlm, "descriptor_length", 0)),
                visibility_radius=float(getattr(mlm, "visibility_radius", 180.0)),
                detection_radius=float(getattr(mlm, "detection_radius", 90.0)),
                reliability_score=float(getattr(mlm, "reliability_score", 0.5)),
            )
            self.add_landmark(model)
            added += 1
        return added
