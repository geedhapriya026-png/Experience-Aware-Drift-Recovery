"""
DecisionEngine – Explainable AI layer that produces human-readable
explanations for every recovery landmark selection.
"""

from __future__ import annotations

import time
from enum import Enum, auto
from typing import Callable, List, Optional, Sequence

from core.candidate_evaluator import CandidateEvaluator, CandidateScore
from core.decision_explainer import DecisionExplainer
from core.decision_history import DecisionHistory, DecisionRecord
from core.decision_popup import DecisionPopupData
from core.decision_statistics import DecisionStatistics


class DecisionEvent(Enum):
    DECISION_STARTED = auto()
    DECISION_COMPLETED = auto()
    LANDMARK_SELECTED = auto()
    EXPLANATION_GENERATED = auto()


EventCallback = Callable[[DecisionEvent, dict], None]


class DecisionEngine:
    """
    Top-level XAI decision engine.
    Call make_decision() with the ranked candidates from the Recovery Planner;
    it evaluates them, generates an explanation, stores history and
    returns popup-ready data.
    """

    def __init__(
        self,
        evaluator: Optional[CandidateEvaluator] = None,
        explainer: Optional[DecisionExplainer] = None,
    ) -> None:
        self.evaluator = evaluator or CandidateEvaluator()
        self.explainer = explainer or DecisionExplainer()
        self.history = DecisionHistory(capacity=10_000)
        self.statistics = DecisionStatistics()
        self.popup = DecisionPopupData()

        self._current_decision: Optional[DecisionRecord] = None
        self._current_explanation: Optional[dict] = None
        self._current_scores: List[CandidateScore] = []
        self._listeners: List[EventCallback] = []

    # ------------------------------------------------------------------
    # Event system
    # ------------------------------------------------------------------

    def add_listener(self, callback: EventCallback) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback: EventCallback) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def _emit(self, event: DecisionEvent, payload: dict) -> None:
        for cb in self._listeners:
            try:
                cb(event, payload)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def make_decision(
        self,
        candidates: Sequence,
        selected_id: Optional[str] = None,
        robot_x: float = 0.0,
        robot_y: float = 0.0,
        robot_drift: float = 0.0,
        localization_error: float = 0.0,
        confidence: float = 0.0,
    ) -> dict:
        """
        Evaluate candidates, pick (or confirm) the selected landmark,
        generate a full explanation and return a result dictionary.
        """
        t0 = time.perf_counter()
        self._emit(DecisionEvent.DECISION_STARTED, {"candidate_count": len(candidates)})

        scores = self.evaluator.evaluate(candidates, robot_x, robot_y)
        if not scores:
            return {
                "error": "no_candidates",
                "explanation": None,
                "popup": self.popup.to_dict(),
            }

        # Determine selection
        if selected_id:
            selected = next((s for s in scores if s.landmark_id == selected_id), scores[0])
        else:
            selected = scores[0]

        alternatives = [s for s in scores if s.landmark_id != selected.landmark_id]
        scores = self.evaluator.annotate_rejections(scores, selected.landmark_id)

        explanation = self.generate_explanation(
            selected, alternatives, robot_drift, localization_error, confidence
        )

        decision_time = time.perf_counter() - t0
        rejected_ids = [a.landmark_id for a in alternatives]

        record = self.history.create_and_add(
            selected_id=selected.landmark_id,
            selected_name=selected.name,
            rejected_ids=rejected_ids,
            score=selected.overall_score,
            rank=selected.rank,
            explanation_summary=explanation["summary"],
            full_explanation=explanation["full_text"],
            decision_confidence=explanation["decision_confidence"],
            candidate_count=len(scores),
        )

        self.statistics.record_decision(
            landmark_id=selected.landmark_id,
            landmark_name=selected.name,
            score=selected.overall_score,
            reliability=selected.reliability,
            decision_time=decision_time,
        )

        self.popup = DecisionPopupData.from_candidate(selected, explanation, alternatives)
        self.popup.show()

        self._current_decision = record
        self._current_explanation = explanation
        self._current_scores = scores

        self._emit(DecisionEvent.LANDMARK_SELECTED, {
            "landmark_id": selected.landmark_id,
            "name": selected.name,
            "score": selected.overall_score,
        })
        self._emit(DecisionEvent.EXPLANATION_GENERATED, explanation)
        self._emit(DecisionEvent.DECISION_COMPLETED, {
            "decision_id": record.decision_id,
            "decision_time": decision_time,
        })

        return {
            "decision_id": record.decision_id,
            "selected": selected.to_dict(),
            "alternatives": [a.to_dict() for a in alternatives],
            "explanation": explanation,
            "popup": self.popup.to_dict(),
            "decision_time": decision_time,
            "scores": [s.to_dict() for s in scores],
        }

    def generate_explanation(
        self,
        selected: CandidateScore,
        alternatives: List[CandidateScore],
        robot_drift: float = 0.0,
        localization_error: float = 0.0,
        confidence: float = 0.0,
    ) -> dict:
        return self.explainer.generate(
            selected, alternatives, robot_drift, localization_error, confidence
        )

    def record_outcome(self, decision_id: str, success: bool) -> None:
        self.history.update_outcome(decision_id, "success" if success else "failure")
        self.statistics.record_outcome(success)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_decision_history(self, count: int = 50) -> List[dict]:
        return self.history.to_list(count)

    def get_current_decision(self) -> Optional[dict]:
        if self._current_decision is None:
            return None
        return self._current_decision.to_dict()

    def get_popup_data(self) -> dict:
        return self.popup.to_dict()

    def get_statistics(self) -> dict:
        return self.statistics.to_dict()

    def get_visualization_data(self) -> dict:
        return {
            "selected": (
                self._current_scores[0].to_dict()
                if self._current_scores else None
            ),
            "candidate_rankings": [s.to_dict() for s in self._current_scores],
            "decision_scores": {
                s.landmark_id: s.overall_score for s in self._current_scores
            },
            "explanation_text": (
                self._current_explanation.get("full_text", "")
                if self._current_explanation else ""
            ),
            "alternatives": [
                s.to_dict() for s in self._current_scores[1:6]
            ],
            "decision_confidence": (
                self._current_explanation.get("decision_confidence", 0.0)
                if self._current_explanation else 0.0
            ),
            "popup": self.popup.to_dict(),
            "statistics": self.statistics.to_dict(),
        }

    def clear_history(self) -> None:
        self.history.clear()
        self.statistics.reset()
        self._current_decision = None
        self._current_explanation = None
        self._current_scores = []
        self.popup.hide()

    def to_dict(self) -> dict:
        return {
            "current_decision": self.get_current_decision(),
            "statistics": self.get_statistics(),
            "popup": self.get_popup_data(),
            "history_length": len(self.history),
        }
