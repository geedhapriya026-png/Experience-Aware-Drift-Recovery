"""
Aggregated statistics over all recovery decisions.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class DecisionStatistics:
    """Running counters and aggregates for the decision engine."""

    total_decisions: int = 0
    successful_decisions: int = 0
    failed_decisions: int = 0
    total_decision_time: float = 0.0
    total_reliability: float = 0.0
    total_confidence_gain: float = 0.0

    _select_count: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _select_names: Dict[str, str] = field(default_factory=dict)
    _score_sum: float = 0.0

    def record_decision(
        self,
        landmark_id: str,
        landmark_name: str,
        score: float,
        reliability: float,
        decision_time: float = 0.0,
        confidence_gain: float = 0.0,
    ) -> None:
        self.total_decisions += 1
        self.total_decision_time += decision_time
        self.total_reliability += reliability
        self.total_confidence_gain += confidence_gain
        self._score_sum += score
        self._select_count[landmark_id] += 1
        self._select_names[landmark_id] = landmark_name

    def record_outcome(self, success: bool) -> None:
        if success:
            self.successful_decisions += 1
        else:
            self.failed_decisions += 1

    def reset(self) -> None:
        self.total_decisions = 0
        self.successful_decisions = 0
        self.failed_decisions = 0
        self.total_decision_time = 0.0
        self.total_reliability = 0.0
        self.total_confidence_gain = 0.0
        self._select_count.clear()
        self._select_names.clear()
        self._score_sum = 0.0

    @property
    def average_decision_time(self) -> float:
        if self.total_decisions == 0:
            return 0.0
        return self.total_decision_time / self.total_decisions

    @property
    def average_reliability(self) -> float:
        if self.total_decisions == 0:
            return 0.0
        return self.total_reliability / self.total_decisions

    @property
    def average_score(self) -> float:
        if self.total_decisions == 0:
            return 0.0
        return self._score_sum / self.total_decisions

    @property
    def average_confidence_gain(self) -> float:
        if self.total_decisions == 0:
            return 0.0
        return self.total_confidence_gain / self.total_decisions

    def most_selected_landmark(self) -> Optional[Tuple[str, str, int]]:
        if not self._select_count:
            return None
        lid = max(self._select_count.keys(), key=lambda k: self._select_count[k])
        return lid, self._select_names.get(lid, lid), self._select_count[lid]

    def to_dict(self) -> dict:
        most = self.most_selected_landmark()
        return {
            "total_decisions": self.total_decisions,
            "successful_decisions": self.successful_decisions,
            "failed_decisions": self.failed_decisions,
            "average_decision_time": self.average_decision_time,
            "average_reliability": self.average_reliability,
            "average_score": self.average_score,
            "average_confidence_gain": self.average_confidence_gain,
            "most_selected_landmark": {
                "id": most[0],
                "name": most[1],
                "count": most[2],
            } if most else None,
        }
