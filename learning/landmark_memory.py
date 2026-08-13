"""
LandmarkMemory – top-level public API for the persistent Landmark Memory Bank.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from learning.landmark_model import LandmarkModel
from learning.memory_manager import MemoryManager


class LandmarkMemory:
    """
    Single entry-point used by the rest of the application.
    Wraps MemoryManager and exposes a clean, stable interface.
    """

    def __init__(self, memory_manager: Optional[MemoryManager] = None) -> None:
        self.manager = memory_manager or MemoryManager()
        self._ready = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Create database schema (if needed) and load all landmarks."""
        self.manager.initialize()
        self._ready = True

    def load(self) -> None:
        self.manager.load()
        self._ready = True

    def save(self) -> None:
        self.manager.save()

    def backup(self, path: str | Path) -> None:
        self.manager.backup(Path(path))

    def restore(self, path: str | Path) -> None:
        self.manager.restore(Path(path))
        self._ready = True

    def export_csv(self, directory: str | Path) -> None:
        self.manager.export_csv(Path(directory))

    def clear_database(self) -> None:
        self.manager.clear()

    # ------------------------------------------------------------------
    # Landmark CRUD
    # ------------------------------------------------------------------

    def add_landmark(self, landmark: LandmarkModel) -> None:
        self._ensure_ready()
        self.manager.add_landmark(landmark)

    def remove_landmark(self, landmark_id: str) -> None:
        self._ensure_ready()
        self.manager.remove_landmark(landmark_id)

    def update_landmark(self, landmark: LandmarkModel) -> None:
        self._ensure_ready()
        self.manager.update_landmark(landmark)

    def get_landmark(self, landmark_id: str) -> Optional[LandmarkModel]:
        self._ensure_ready()
        return self.manager.get_landmark(landmark_id)

    def get_all_landmarks(self) -> List[LandmarkModel]:
        self._ensure_ready()
        return self.manager.get_all_landmarks()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def get_nearest_landmarks(
        self,
        position: Tuple[float, float],
        limit: int = 5,
        max_distance: Optional[float] = None,
    ) -> List[LandmarkModel]:
        self._ensure_ready()
        return self.manager.get_nearest_landmarks(
            position[0], position[1], limit=limit, max_distance=max_distance
        )

    def get_best_landmarks(self, limit: int = 10) -> List[LandmarkModel]:
        self._ensure_ready()
        return self.manager.get_best_landmarks(limit=limit)

    def get_highest_success_rate(self, limit: int = 10) -> List[LandmarkModel]:
        self._ensure_ready()
        return self.manager.get_highest_success_rate(limit=limit)

    def get_lowest_recovery_time(self, limit: int = 10) -> List[LandmarkModel]:
        self._ensure_ready()
        return self.manager.get_lowest_recovery_time(limit=limit)

    def search_by_category(self, category: str) -> List[LandmarkModel]:
        self._ensure_ready()
        return self.manager.search_by_category(category)

    def find_by_name(self, name: str) -> List[LandmarkModel]:
        self._ensure_ready()
        return self.manager.find_by_name(name)

    def find_by_id(self, landmark_id: str) -> Optional[LandmarkModel]:
        return self.get_landmark(landmark_id)

    # ------------------------------------------------------------------
    # Experience recording
    # ------------------------------------------------------------------

    def record_success(
        self,
        landmark_id: str,
        duration: float,
        confidence_before: float = 0.0,
        confidence_after: float = 0.0,
        pose_error_before: float = 0.0,
        pose_error_after: float = 0.0,
    ) -> None:
        self._ensure_ready()
        self.manager.record_success(
            landmark_id=landmark_id,
            duration=duration,
            confidence_before=confidence_before,
            confidence_after=confidence_after,
            pose_error_before=pose_error_before,
            pose_error_after=pose_error_after,
        )

    def record_failure(
        self,
        landmark_id: str,
        duration: float = 0.0,
        failure_reason: str = "unknown",
        confidence_before: float = 0.0,
        pose_error_before: float = 0.0,
    ) -> None:
        self._ensure_ready()
        self.manager.record_failure(
            landmark_id=landmark_id,
            duration=duration,
            failure_reason=failure_reason,
            confidence_before=confidence_before,
            pose_error_before=pose_error_before,
        )

    # ------------------------------------------------------------------
    # Import / statistics
    # ------------------------------------------------------------------

    def import_from_map(self, map_landmarks: Sequence) -> int:
        self._ensure_ready()
        return self.manager.import_from_map_landmarks(map_landmarks)

    def get_statistics(self) -> dict:
        self._ensure_ready()
        return self.manager.get_statistics()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _ensure_ready(self) -> None:
        if not self._ready:
            self.initialize()
