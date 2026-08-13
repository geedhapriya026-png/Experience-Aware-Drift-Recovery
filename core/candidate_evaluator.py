"""
Candidate evaluator – scores every recovery candidate across multiple dimensions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple


@dataclass
class CandidateScore:
    """Per-candidate multi-dimensional score card."""
    landmark_id: str
    name: str
    overall_score: float = 0.0
    distance_score: float = 0.0
    reliability_score: float = 0.0
    success_score: float = 0.0
    descriptor_score: float = 0.0
    recovery_time_score: float = 0.0
    confidence_gain_score: float = 0.0
    distance: float = 0.0
    reliability: float = 0.0
    success_rate: float = 0.0
    avg_recovery_time: float = 0.0
    descriptor_quality: float = 0.0
    trust_level: str = "unknown"
    rank: int = 0
    position: Tuple[float, float] = (0.0, 0.0)
    rejection_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "landmark_id": self.landmark_id,
            "name": self.name,
            "overall_score": self.overall_score,
            "distance_score": self.distance_score,
            "reliability_score": self.reliability_score,
            "success_score": self.success_score,
            "descriptor_score": self.descriptor_score,
            "recovery_time_score": self.recovery_time_score,
            "confidence_gain_score": self.confidence_gain_score,
            "distance": self.distance,
            "reliability": self.reliability,
            "success_rate": self.success_rate,
            "avg_recovery_time": self.avg_recovery_time,
            "descriptor_quality": self.descriptor_quality,
            "trust_level": self.trust_level,
            "rank": self.rank,
            "position": list(self.position),
            "rejection_reasons": list(self.rejection_reasons),
        }


class CandidateEvaluator:
    """
    Evaluates a list of ranked candidates (from the Recovery Planner)
    and produces detailed CandidateScore objects.
    """

    def __init__(
        self,
        max_distance: float = 300.0,
        target_recovery_time: float = 15.0,
        w_reliability: float = 0.30,
        w_success: float = 0.20,
        w_distance: float = 0.18,
        w_descriptor: float = 0.12,
        w_time: float = 0.12,
        w_conf_gain: float = 0.08,
    ) -> None:
        self.max_distance = max_distance
        self.target_recovery_time = target_recovery_time
        self.w_reliability = w_reliability
        self.w_success = w_success
        self.w_distance = w_distance
        self.w_descriptor = w_descriptor
        self.w_time = w_time
        self.w_conf_gain = w_conf_gain

    def evaluate(
        self,
        candidates: Sequence,
        robot_x: float = 0.0,
        robot_y: float = 0.0,
    ) -> List[CandidateScore]:
        """
        Evaluate every candidate. Accepts RankedCandidate-like objects
        or any object exposing the expected attributes.
        """
        scores: List[CandidateScore] = []
        for c in candidates:
            scores.append(self._evaluate_one(c, robot_x, robot_y))

        scores.sort(key=lambda s: -s.overall_score)
        for i, s in enumerate(scores):
            s.rank = i + 1
        return scores

    def _evaluate_one(self, c, robot_x: float, robot_y: float) -> CandidateScore:
        lid = str(getattr(c, "landmark_id", ""))
        name = str(getattr(c, "name", "Unknown"))
        reliability = float(getattr(c, "reliability", getattr(c, "reliability_score", 0.5)))
        success_rate = float(getattr(c, "success_rate", 0.0))
        avg_time = float(getattr(c, "avg_recovery_time", 0.0))
        desc_q = float(getattr(c, "descriptor_quality", 0.7))
        trust = str(getattr(c, "trust_level", "unknown"))

        pos = getattr(c, "position", None)
        if pos is not None:
            px, py = float(pos[0]), float(pos[1])
        else:
            px = float(getattr(c, "position_x", 0.0))
            py = float(getattr(c, "position_y", 0.0))
        dist = float(getattr(c, "distance", math.hypot(px - robot_x, py - robot_y)))

        d_score = max(0.0, 1.0 - dist / self.max_distance) if self.max_distance > 0 else 0.5
        r_score = max(0.0, min(1.0, reliability))
        s_score = max(0.0, min(1.0, success_rate))
        desc_score = max(0.0, min(1.0, desc_q))
        if avg_time <= 0:
            t_score = 0.65
        else:
            t_score = max(0.0, 1.0 - avg_time / (self.target_recovery_time * 2.5))
        # Confidence-gain score is left neutral here; filled by caller if available
        cg_score = 0.5

        overall = (
            self.w_reliability * r_score
            + self.w_success * s_score
            + self.w_distance * d_score
            + self.w_descriptor * desc_score
            + self.w_time * t_score
            + self.w_conf_gain * cg_score
        )

        return CandidateScore(
            landmark_id=lid,
            name=name,
            overall_score=overall,
            distance_score=d_score,
            reliability_score=r_score,
            success_score=s_score,
            descriptor_score=desc_score,
            recovery_time_score=t_score,
            confidence_gain_score=cg_score,
            distance=dist,
            reliability=reliability,
            success_rate=success_rate,
            avg_recovery_time=avg_time,
            descriptor_quality=desc_q,
            trust_level=trust,
            position=(px, py),
        )

    def annotate_rejections(
        self,
        scores: List[CandidateScore],
        selected_id: str,
    ) -> List[CandidateScore]:
        """Fill rejection_reasons for every non-selected candidate."""
        selected = next((s for s in scores if s.landmark_id == selected_id), None)
        if selected is None:
            return scores

        for s in scores:
            if s.landmark_id == selected_id:
                continue
            reasons = []
            if s.reliability < selected.reliability - 0.05:
                reasons.append("Lower reliability")
            if s.distance > selected.distance + 20:
                reasons.append("Farther distance")
            if s.success_rate < selected.success_rate - 0.1:
                reasons.append("Poor success rate")
            if s.avg_recovery_time > selected.avg_recovery_time + 3 and selected.avg_recovery_time > 0:
                reasons.append("Long recovery time")
            if s.descriptor_quality < selected.descriptor_quality - 0.1:
                reasons.append("Low descriptor quality")
            if s.overall_score < selected.overall_score - 0.05:
                reasons.append("Lower overall score")
            if not reasons:
                reasons.append("Slightly lower combined score")
            s.rejection_reasons = reasons
        return scores
