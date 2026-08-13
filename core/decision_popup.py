"""
Popup data structure for floating decision explanations in the UI.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DecisionPopupData:
    """
    All fields needed by a future floating popup widget.
    No rendering is performed here.
    """

    visible: bool = False
    selected_landmark: str = ""
    landmark_id: str = ""
    reliability: float = 0.0
    success_rate: float = 0.0
    average_recovery_time: float = 0.0
    distance: float = 0.0
    ranking: int = 0
    overall_score: float = 0.0
    decision_reason: str = ""
    trust_level: str = ""
    decision_confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)
    alternative_count: int = 0
    top_alternatives: List[str] = field(default_factory=list)

    def show(self) -> None:
        self.visible = True
        self.timestamp = time.time()

    def hide(self) -> None:
        self.visible = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "visible": self.visible,
            "selected_landmark": self.selected_landmark,
            "landmark_id": self.landmark_id,
            "reliability": self.reliability,
            "success_rate": self.success_rate,
            "average_recovery_time": self.average_recovery_time,
            "distance": self.distance,
            "ranking": self.ranking,
            "overall_score": self.overall_score,
            "decision_reason": self.decision_reason,
            "trust_level": self.trust_level,
            "decision_confidence": self.decision_confidence,
            "timestamp": self.timestamp,
            "alternative_count": self.alternative_count,
            "top_alternatives": list(self.top_alternatives),
        }

    @classmethod
    def from_candidate(
        cls,
        selected,
        explanation: dict,
        alternatives: Optional[List] = None,
    ) -> "DecisionPopupData":
        alts = alternatives or []
        popup = cls(
            visible=True,
            selected_landmark=getattr(selected, "name", explanation.get("selected_landmark", "")),
            landmark_id=getattr(selected, "landmark_id", explanation.get("selected_id", "")),
            reliability=float(getattr(selected, "reliability", 0.0)),
            success_rate=float(getattr(selected, "success_rate", 0.0)),
            average_recovery_time=float(getattr(selected, "avg_recovery_time", 0.0)),
            distance=float(getattr(selected, "distance", 0.0)),
            ranking=int(getattr(selected, "rank", explanation.get("rank", 0))),
            overall_score=float(getattr(selected, "overall_score", explanation.get("overall_score", 0.0))),
            decision_reason=explanation.get("summary", "").split("\n")[-1].replace("Reason: ", ""),
            trust_level=str(getattr(selected, "trust_level", "")),
            decision_confidence=float(explanation.get("decision_confidence", 0.0)),
            alternative_count=len(alts),
            top_alternatives=[getattr(a, "name", str(a)) for a in alts[:3]],
        )
        return popup
