"""
RecoveryPlanner – searches, ranks and selects the best landmark for recovery,
then builds a path to it.
"""

from __future__ import annotations

import time
from typing import List, Optional, Sequence, Tuple

from core.landmark_ranker import LandmarkRanker
from core.path_planner import PathPlanner
from core.recovery_path import RecoveryPath
from core.recovery_strategy import RankedCandidate, RecoveryStrategy, StrategyType


class RecoveryPlanner:
    """
    Core planning engine.
    Given a robot pose and a list of landmarks (from the Memory Bank),
    produces an ordered candidate list and a RecoveryPath to the best one.
    """

    def __init__(
        self,
        strategy: Optional[RecoveryStrategy] = None,
        path_planner: Optional[PathPlanner] = None,
        search_radius: float = 300.0,
    ) -> None:
        self.strategy = strategy or RecoveryStrategy(max_search_radius=search_radius)
        self.ranker = LandmarkRanker(self.strategy)
        self.path_planner = path_planner or PathPlanner()
        self.search_radius = search_radius

        self.candidates: List[RankedCandidate] = []
        self.best_candidate: Optional[RankedCandidate] = None
        self.current_path: Optional[RecoveryPath] = None
        self.planning_time: float = 0.0
        self._tried_ids: set[str] = set()

    def set_strategy(self, strategy: RecoveryStrategy) -> None:
        self.strategy = strategy
        self.ranker.set_strategy(strategy)
        self.search_radius = strategy.max_search_radius

    def set_strategy_type(self, strategy_type: StrategyType) -> None:
        self.strategy.strategy_type = strategy_type
        self.ranker.set_strategy(self.strategy)

    def search_and_rank(
        self,
        landmarks: Sequence,
        robot_x: float,
        robot_y: float,
        search_radius: Optional[float] = None,
    ) -> List[RankedCandidate]:
        """Search nearby landmarks and return ranked candidates."""
        t0 = time.perf_counter()
        radius = search_radius if search_radius is not None else self.search_radius
        self.candidates = self.ranker.rank(
            landmarks, robot_x, robot_y, search_radius=radius
        )
        # Filter out already-tried landmarks
        self.candidates = [c for c in self.candidates if c.landmark_id not in self._tried_ids]
        self.best_candidate = self.candidates[0] if self.candidates else None
        self.planning_time = time.perf_counter() - t0
        return self.candidates

    def get_candidates(self) -> List[RankedCandidate]:
        return list(self.candidates)

    def get_best_candidate(self) -> Optional[RankedCandidate]:
        return self.best_candidate

    def select_next_candidate(self) -> Optional[RankedCandidate]:
        """
        Mark the current best as tried and promote the next candidate.
        Returns None when the candidate list is exhausted.
        """
        if self.best_candidate is not None:
            self._tried_ids.add(self.best_candidate.landmark_id)
        remaining = [c for c in self.candidates if c.landmark_id not in self._tried_ids]
        self.candidates = remaining
        self.best_candidate = remaining[0] if remaining else None
        self.current_path = None
        return self.best_candidate

    def plan_path(
        self,
        start_x: float,
        start_y: float,
        candidate: Optional[RankedCandidate] = None,
    ) -> Optional[RecoveryPath]:
        """Generate a waypoint path from start to the selected landmark."""
        target = candidate or self.best_candidate
        if target is None:
            return None

        goal = target.position
        waypoints = self.path_planner.plan((start_x, start_y), goal)
        path = RecoveryPath(
            waypoints=waypoints,
            landmark_id=target.landmark_id,
        )
        self.current_path = path
        return path

    def execute_strategy(
        self,
        landmarks: Sequence,
        robot_x: float,
        robot_y: float,
    ) -> Optional[RecoveryPath]:
        """
        Full pipeline: search → rank → select best → plan path.
        Returns the RecoveryPath or None if no viable candidate exists.
        """
        self.search_and_rank(landmarks, robot_x, robot_y)
        if self.best_candidate is None:
            return None
        return self.plan_path(robot_x, robot_y)

    def reset_tried(self) -> None:
        self._tried_ids.clear()

    def reset(self) -> None:
        self.candidates.clear()
        self.best_candidate = None
        self.current_path = None
        self.planning_time = 0.0
        self._tried_ids.clear()

    def get_status(self) -> dict:
        return {
            "candidate_count": len(self.candidates),
            "best_landmark_id": self.best_candidate.landmark_id if self.best_candidate else None,
            "best_score": self.best_candidate.score if self.best_candidate else 0.0,
            "best_reason": self.best_candidate.reason if self.best_candidate else "",
            "planning_time": self.planning_time,
            "path": self.current_path.to_dict() if self.current_path else None,
            "tried_count": len(self._tried_ids),
            "strategy": self.strategy.to_dict(),
        }
