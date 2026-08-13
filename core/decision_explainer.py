"""
Human-readable explanation generator for recovery landmark decisions.
"""

from __future__ import annotations

from typing import List, Optional

from core.candidate_evaluator import CandidateScore


class DecisionExplainer:
    """
    Produces professional, human-readable explanations of why a landmark
    was selected and why alternatives were rejected.
    """

    def generate(
        self,
        selected: CandidateScore,
        alternatives: List[CandidateScore],
        robot_drift: float = 0.0,
        localization_error: float = 0.0,
        confidence: float = 0.0,
    ) -> dict:
        """
        Return a structured explanation dictionary containing
        summary, detailed text, supporting metrics and alternative analysis.
        """
        summary = self._summary(selected)
        detailed = self._detailed(selected, robot_drift, localization_error, confidence)
        supporting = self._supporting(selected)
        alt_text = self._alternatives(alternatives)

        full_text = "\n".join([
            summary,
            "",
            detailed,
            "",
            "Supporting Information:",
            supporting,
            "",
            "Alternative Candidates:",
            alt_text,
        ])

        return {
            "selected_landmark": selected.name,
            "selected_id": selected.landmark_id,
            "summary": summary,
            "detailed": detailed,
            "supporting": supporting,
            "alternatives_text": alt_text,
            "full_text": full_text,
            "rank": selected.rank,
            "overall_score": selected.overall_score,
            "decision_confidence": self._decision_confidence(selected, alternatives),
        }

    def generate_string(self, explanation: dict) -> str:
        return explanation.get("full_text", "")

    def _summary(self, selected: CandidateScore) -> str:
        reason = self._primary_reason(selected)
        return (
            f"Selected Landmark: {selected.name}\n"
            f"Reason: {reason}"
        )

    def _primary_reason(self, s: CandidateScore) -> str:
        if s.reliability >= 0.85 and s.rank == 1:
            return "Highest overall reliability among nearby landmarks."
        if s.success_rate >= 0.8 and s.rank == 1:
            return "Best historical success rate in the local area."
        if s.distance_score >= 0.85 and s.reliability >= 0.6:
            return "Closest reliable landmark with acceptable trust."
        if s.recovery_time_score >= 0.8:
            return "Fastest average recovery time among candidates."
        if s.rank == 1:
            return "Highest combined ranking score among evaluated candidates."
        return f"Ranked #{s.rank} with a strong overall score of {s.overall_score:.2f}."

    def _detailed(
        self,
        s: CandidateScore,
        drift: float,
        error: float,
        confidence: float,
    ) -> str:
        lines = [
            f"The robot selected \"{s.name}\" (ID: {s.landmark_id}) as the recovery target.",
            f"It is located {s.distance:.0f} px from the current estimated position.",
            f"Reliability score: {s.reliability:.2f} ({s.trust_level}).",
            f"Historical success rate: {s.success_rate * 100:.0f}%.",
        ]
        if s.avg_recovery_time > 0:
            lines.append(f"Average recovery time: {s.avg_recovery_time:.1f} s.")
        if confidence > 0:
            lines.append(f"Current localization confidence: {confidence:.0f}%.")
        if error > 0:
            lines.append(f"Current pose error: {error:.1f} px.")
        if drift > 0:
            lines.append(f"Accumulated drift: {drift:.1f} px.")
        lines.append(f"Overall decision score: {s.overall_score:.3f} (rank #{s.rank}).")
        return "\n".join(lines)

    def _supporting(self, s: CandidateScore) -> str:
        return (
            f"  • Reliability Score     : {s.reliability:.2f}\n"
            f"  • Success Rate          : {s.success_rate * 100:.0f}%\n"
            f"  • Average Recovery Time : {s.avg_recovery_time:.1f} s\n"
            f"  • Distance from Robot   : {s.distance:.0f} px\n"
            f"  • Descriptor Quality    : {s.descriptor_quality:.2f}\n"
            f"  • Trust Level           : {s.trust_level}\n"
            f"  • Current Ranking       : #{s.rank}\n"
            f"  • Overall Score         : {s.overall_score:.3f}"
        )

    def _alternatives(self, alternatives: List[CandidateScore]) -> str:
        if not alternatives:
            return "  (no alternative candidates evaluated)"
        lines = []
        for alt in alternatives[:5]:
            reasons = ", ".join(alt.rejection_reasons) if alt.rejection_reasons else "lower score"
            lines.append(
                f"  • {alt.name} (score={alt.overall_score:.3f}, rank=#{alt.rank}): {reasons}"
            )
        return "\n".join(lines)

    def _decision_confidence(
        self,
        selected: CandidateScore,
        alternatives: List[CandidateScore],
    ) -> float:
        """0..1 confidence that this was clearly the best choice."""
        if not alternatives:
            return min(1.0, 0.5 + selected.overall_score * 0.5)
        best_alt = max(alternatives, key=lambda a: a.overall_score)
        gap = selected.overall_score - best_alt.overall_score
        return max(0.0, min(1.0, 0.5 + gap * 2.0 + selected.reliability * 0.2))
