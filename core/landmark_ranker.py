"""
Landmark ranker – scores and orders recovery candidates.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from core.recovery_strategy import RankedCandidate, RecoveryStrategy, StrategyType


class LandmarkRanker:
    """
    Evaluates a set of landmark models against the current robot pose
    and returns a priority-ordered list of RankedCandidate objects.
    """

    def __init__(self, strategy: Optional[RecoveryStrategy] = None) -> None:
        self.strategy = strategy or RecoveryStrategy()

    def set_strategy(self, strategy: RecoveryStrategy) -> None:
        self.strategy = strategy

    def rank(
        self,
        landmarks: Sequence,
        robot_x: float,
        robot_y: float,
        search_radius: Optional[float] = None,
    ) -> List[RankedCandidate]:
        """
        Rank landmarks. Each landmark is expected to expose at least:
        landmark_id, name, position (or position_x/y), reliability_score,
        success_rate, avg_recovery_time, and optionally descriptor_quality /
        visibility_radius.
        """
        radius = search_radius if search_radius is not None else self.strategy.max_search_radius
        candidates: List[RankedCandidate] = []

        for lm in landmarks:
            pos = self._position(lm)
            dist = math.hypot(pos[0] - robot_x, pos[1] - robot_y)
            if dist > radius:
                continue

            reliability = float(getattr(lm, "reliability_score", 0.5))
            if reliability < self.strategy.min_reliability:
                continue

            success_rate = float(getattr(lm, "success_rate", 0.0))
            avg_time = float(getattr(lm, "avg_recovery_time", 0.0))
            desc_q = float(getattr(lm, "descriptor_quality", getattr(lm, "confidence_score", 0.7)))
            vis = self._visibility(lm, dist)

            score, reason = self._score(
                reliability, success_rate, desc_q, dist, avg_time
            )

            candidates.append(
                RankedCandidate(
                    landmark_id=str(getattr(lm, "landmark_id", "")),
                    name=str(getattr(lm, "name", "Unknown")),
                    score=score,
                    distance=dist,
                    reliability=reliability,
                    success_rate=success_rate,
                    avg_recovery_time=avg_time,
                    descriptor_quality=desc_q,
                    visibility=vis,
                    reason=reason,
                    position=pos,
                )
            )

        # Sort according to active strategy
        candidates = self._sort(candidates)
        for i, c in enumerate(candidates):
            c.priority = i + 1
        return candidates

    def _score(
        self,
        reliability: float,
        success_rate: float,
        desc_q: float,
        distance: float,
        avg_time: float,
    ) -> Tuple[float, str]:
        st = self.strategy.strategy_type

        if st == StrategyType.NEAREST_RELIABLE:
            # Prefer closer landmarks that still meet min reliability
            score = self.strategy.distance_score(distance) * 0.7 + reliability * 0.3
            reason = f"nearest_reliable: dist={distance:.0f}, rel={reliability:.2f}"
        elif st == StrategyType.HIGHEST_RELIABILITY:
            score = reliability
            reason = f"highest_reliability: rel={reliability:.2f}"
        elif st == StrategyType.FASTEST_RECOVERY:
            score = self.strategy.recovery_time_score(avg_time)
            reason = f"fastest_recovery: time={avg_time:.1f}s"
        else:
            # Hybrid (default)
            score = self.strategy.compute_hybrid_score(
                reliability, success_rate, desc_q, distance, avg_time
            )
            reason = self.strategy.explain(
                reliability, success_rate, desc_q, distance, avg_time, score
            )
        return score, reason

    def _sort(self, candidates: List[RankedCandidate]) -> List[RankedCandidate]:
        st = self.strategy.strategy_type
        if st == StrategyType.NEAREST_RELIABLE:
            return sorted(candidates, key=lambda c: (c.distance, -c.reliability))
        if st == StrategyType.HIGHEST_RELIABILITY:
            return sorted(candidates, key=lambda c: -c.reliability)
        if st == StrategyType.FASTEST_RECOVERY:
            return sorted(candidates, key=lambda c: (c.avg_recovery_time if c.avg_recovery_time > 0 else 999, -c.score))
        # Hybrid – highest score first
        return sorted(candidates, key=lambda c: -c.score)

    @staticmethod
    def _position(lm) -> Tuple[float, float]:
        if hasattr(lm, "position"):
            pos = lm.position
            return float(pos[0]), float(pos[1])
        return float(getattr(lm, "position_x", 0.0)), float(getattr(lm, "position_y", 0.0))

    @staticmethod
    def _visibility(lm, distance: float) -> float:
        vis_r = float(getattr(lm, "visibility_radius", 200.0))
        if vis_r <= 0:
            return 0.5
        return max(0.0, min(1.0, 1.0 - distance / vis_r))
