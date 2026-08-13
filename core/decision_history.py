"""
Ring-buffer history of recovery decisions for analysis and reports.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional


@dataclass
class DecisionRecord:
    decision_id: str
    timestamp: float
    selected_landmark_id: str
    selected_landmark_name: str
    rejected_ids: List[str]
    decision_score: float
    rank: int
    explanation_summary: str
    full_explanation: str
    recovery_outcome: Optional[str] = None  # "success" | "failure" | None
    decision_confidence: float = 0.0
    candidate_count: int = 0

    def to_dict(self) -> dict:
        return {
            "decision_id": self.decision_id,
            "timestamp": self.timestamp,
            "selected_landmark_id": self.selected_landmark_id,
            "selected_landmark_name": self.selected_landmark_name,
            "rejected_ids": list(self.rejected_ids),
            "decision_score": self.decision_score,
            "rank": self.rank,
            "explanation_summary": self.explanation_summary,
            "full_explanation": self.full_explanation,
            "recovery_outcome": self.recovery_outcome,
            "decision_confidence": self.decision_confidence,
            "candidate_count": self.candidate_count,
        }


class DecisionHistory:
    """Fixed-capacity store of DecisionRecord objects."""

    def __init__(self, capacity: int = 10_000) -> None:
        self.capacity = capacity
        self._records: Deque[DecisionRecord] = deque(maxlen=capacity)

    def add(self, record: DecisionRecord) -> None:
        self._records.append(record)

    def create_and_add(
        self,
        selected_id: str,
        selected_name: str,
        rejected_ids: List[str],
        score: float,
        rank: int,
        explanation_summary: str,
        full_explanation: str,
        decision_confidence: float = 0.0,
        candidate_count: int = 0,
    ) -> DecisionRecord:
        record = DecisionRecord(
            decision_id=str(uuid.uuid4())[:12],
            timestamp=time.time(),
            selected_landmark_id=selected_id,
            selected_landmark_name=selected_name,
            rejected_ids=list(rejected_ids),
            decision_score=score,
            rank=rank,
            explanation_summary=explanation_summary,
            full_explanation=full_explanation,
            decision_confidence=decision_confidence,
            candidate_count=candidate_count,
        )
        self.add(record)
        return record

    def update_outcome(self, decision_id: str, outcome: str) -> None:
        for r in self._records:
            if r.decision_id == decision_id:
                r.recovery_outcome = outcome
                return

    def clear(self) -> None:
        self._records.clear()

    def __len__(self) -> int:
        return len(self._records)

    @property
    def latest(self) -> Optional[DecisionRecord]:
        if not self._records:
            return None
        return self._records[-1]

    def get_recent(self, count: int = 50) -> List[DecisionRecord]:
        if count >= len(self._records):
            return list(self._records)
        return list(self._records)[-count:]

    def get_for_landmark(self, landmark_id: str, limit: int = 20) -> List[DecisionRecord]:
        results = [r for r in self._records if r.selected_landmark_id == landmark_id]
        return results[-limit:]

    def to_list(self, count: int = 100) -> List[dict]:
        return [r.to_dict() for r in self.get_recent(count)]
