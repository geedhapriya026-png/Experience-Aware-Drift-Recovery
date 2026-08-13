"""
ReportGenerator – top-level façade that collects data and produces PDF / CSV reports.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from reporting.export_manager import ExportManager
from reporting.report_statistics import ReportStatistics
from reporting.report_templates import ReportMeta, ReportType


class ReportGenerator:
    """
    Collects simulation results from all engines and exports professional reports.
    Designed to be called at the end of a run or on demand from the Dashboard.
    """

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.export = ExportManager(output_dir)
        self._data: Dict[str, Any] = {}
        self._graph_paths: Dict[str, Path] = {}
        self._recovery_rows: List[Dict] = []
        self._learning_rows: List[Dict] = []
        self._landmark_rows: List[Dict] = []
        self._decision_rows: List[Dict] = []
        self._confidence_rows: List[Dict] = []

    # ------------------------------------------------------------------
    # Data ingestion
    # ------------------------------------------------------------------

    def collect(
        self,
        *,
        analytics: Optional[Dict[str, Any]] = None,
        recovery_history: Optional[Sequence[Dict]] = None,
        learning_history: Optional[Sequence[Dict]] = None,
        landmarks: Optional[Sequence] = None,
        decisions: Optional[Sequence[Dict]] = None,
        confidence_history: Optional[Sequence[Dict]] = None,
        robot_stats: Optional[Dict[str, Any]] = None,
        learning_stats: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Ingest data from all upstream modules."""
        data: Dict[str, Any] = {}

        if analytics:
            data.update(ReportStatistics.from_analytics(analytics))
            # Prefer full series if available
            stats = analytics.get("statistics") or {}
            data["recovery_successes"] = stats.get("total_successes", data.get("recovery_successes", 0))
            data["recovery_failures"] = stats.get("total_failures", data.get("recovery_failures", 0))

        if robot_stats:
            data["total_distance"] = robot_stats.get("distance_travelled", robot_stats.get("total_distance", 0))
            data["avg_speed"] = robot_stats.get("average_velocity", robot_stats.get("avg_speed", 0))
            data["avg_heading_error"] = robot_stats.get("heading_error", 0)
            data["sim_time"] = robot_stats.get("elapsed_time", data.get("sim_time", 0))

        if learning_stats:
            data["learning_steps"] = learning_stats.get("total_steps", 0)
            data["avg_reward"] = learning_stats.get("average_reward", 0)
            best = learning_stats.get("best_landmark")
            if isinstance(best, dict):
                data["best_landmark"] = best.get("name", "—")
            improved = learning_stats.get("most_improved")
            if isinstance(improved, dict):
                data["most_improved"] = improved.get("name", "—")

        if landmarks:
            top = []
            for lm in list(landmarks)[:10]:
                if isinstance(lm, dict):
                    top.append(lm)
                else:
                    top.append({
                        "name": getattr(lm, "name", "?"),
                        "reliability": float(getattr(lm, "reliability_score", 0.5)),
                        "trust_level": str(getattr(lm, "trust_level", "")),
                    })
            data["top_landmarks"] = top
            self._landmark_rows = top

        if recovery_history is not None:
            self._recovery_rows = [dict(r) for r in recovery_history]
            times = [float(r.get("recovery_duration", r.get("recovery_time", 0))) for r in self._recovery_rows]
            data["recovery_times"] = times
            data["recovery_successes"] = sum(1 for r in self._recovery_rows if r.get("success"))
            data["recovery_failures"] = sum(1 for r in self._recovery_rows if not r.get("success"))

        if learning_history is not None:
            self._learning_rows = [dict(r) for r in learning_history]
            data["learning_steps"] = len(self._learning_rows)

        if decisions is not None:
            self._decision_rows = [dict(r) for r in decisions]
            data["decision_count"] = len(self._decision_rows)
            succ = sum(1 for r in self._decision_rows if r.get("recovery_outcome") == "success")
            data["decision_accuracy"] = succ / len(self._decision_rows) if self._decision_rows else 0.0

        if confidence_history is not None:
            self._confidence_rows = [dict(r) for r in confidence_history]
            data["confidences"] = [float(r.get("confidence", 0)) for r in self._confidence_rows]

        if extra:
            data.update(extra)

        self._data = data

    def set_graph_paths(self, paths: Dict[str, Path]) -> None:
        self._graph_paths = {k: Path(v) for k, v in paths.items()}

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def generate_report(
        self,
        report_type: ReportType = ReportType.STANDARD,
        author: str = "EADR Research Lab",
        simulation_id: str = "",
        version: str = "1.0.0",
    ) -> Optional[Path]:
        stats = ReportStatistics.compute(self._data)
        meta = ReportMeta(
            author=author,
            simulation_id=simulation_id or datetime.now().strftime("%Y%m%d%H%M%S"),
            version=version,
            report_type=report_type,
            date_str=datetime.now().strftime("%Y-%m-%d %H:%M"),
        )
        return self.export.export_pdf(stats, meta=meta, graph_paths=self._graph_paths or None)

    def export_pdf(self, **kwargs) -> Optional[Path]:
        return self.generate_report(**kwargs)

    def export_csv(self) -> Dict[str, Optional[Path]]:
        stats = ReportStatistics.compute(self._data)
        return self.export.export_csv(
            recovery=self._recovery_rows or None,
            learning=self._learning_rows or None,
            landmarks=self._landmark_rows or None,
            decisions=self._decision_rows or None,
            confidence=self._confidence_rows or None,
            statistics=stats,
        )

    def export_all(self, **kwargs) -> Dict[str, Any]:
        pdf = self.generate_report(**kwargs)
        csvs = self.export_csv()
        return {"pdf": pdf, "csv": csvs}

    def preview_report(self) -> Dict[str, Any]:
        """Return the computed statistics without writing files."""
        return ReportStatistics.compute(self._data)

    def open_output_directory(self) -> bool:
        return self.export.open_output_directory()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stats": self.preview_report(),
            "graph_count": len(self._graph_paths),
            "recovery_rows": len(self._recovery_rows),
            "learning_rows": len(self._learning_rows),
            "landmark_rows": len(self._landmark_rows),
            "decision_rows": len(self._decision_rows),
            "last_pdf": str(self.export.last_pdf) if self.export.last_pdf else None,
        }
