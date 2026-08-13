"""
AnalyticsManager – top-level façade for metrics, statistics, trends and graphs.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from analytics.graph_manager import GraphManager
from analytics.metrics_collector import MetricsCollector
from analytics.statistics_engine import StatisticsEngine
from analytics.trend_analyzer import TrendAnalyzer


class AnalyticsManager:
    """
    Single entry-point for the analytics subsystem.
    Call collect_metrics() / update() every frame or at a fixed interval;
    call generate_graph() or export_* when reports are needed.
    """

    def __init__(
        self,
        capacity: int = 10_000,
        graph_interval: float = 2.0,
    ) -> None:
        self.collector = MetricsCollector(capacity=capacity)
        self.stats = StatisticsEngine(self.collector)
        self.trends = TrendAnalyzer(self.collector)
        self.graphs = GraphManager(self.collector, update_interval=graph_interval)
        self._enabled = True
        self._last_collect = 0.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def enable(self) -> None:
        self._enabled = True
        self.collector.resume()
        self.graphs.resume()

    def disable(self) -> None:
        self._enabled = False
        self.collector.pause()
        self.graphs.pause()

    def reset(self) -> None:
        self.collector.reset()
        self.graphs.reset()

    # ------------------------------------------------------------------
    # Data collection
    # ------------------------------------------------------------------

    def collect_metrics(self, **kwargs) -> None:
        if not self._enabled:
            return
        self.collector.collect(**kwargs)

    def update(self, data: Optional[Dict[str, Any]] = None, force_graphs: bool = False) -> None:
        """
        Convenience: collect from a data dict then refresh graphs if due.
        """
        if data:
            self.collect_metrics(**data)
            if "confidence_gain" in data:
                self.graphs.record_confidence_gain(float(data["confidence_gain"]))
            if "top_landmarks" in data:
                self.graphs.set_top_landmarks(data["top_landmarks"])
        self.graphs.update(force=force_graphs)

    def refresh(self) -> None:
        self.graphs.update(force=True)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_statistics(self, window: int = 500) -> Dict:
        return self.stats.compute(window)

    def get_summary(self, window: int = 500) -> Dict:
        return self.stats.summary_panel(window)

    def get_trends(self) -> Dict[str, str]:
        return self.trends.full_analysis()

    def get_latest(self) -> Optional[Dict]:
        s = self.collector.latest
        if s is None:
            return None
        return {
            "sim_time": s.sim_time,
            "drift": s.drift,
            "confidence": s.confidence,
            "pose_error": s.pose_error,
            "reliability": s.reliability,
            "recovery_count": s.recovery_count,
            "success_rate": s.success_rate,
            "learning_reward": s.learning_reward,
        }

    def generate_graph(self, name: str):
        self.graphs.update(force=True)
        return self.graphs.get_graph(name)

    def list_graphs(self) -> List[str]:
        return self.graphs.list_available()

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_csv(self, path: Path, count: int = 5000) -> bool:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.collector.to_dicts(count)
        if not rows:
            return False
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return True

    def export_image(self, graph_name: str, path: Path) -> bool:
        self.graphs.update(force=True)
        return self.graphs.export_image(graph_name, path)

    def export_all_images(self, directory: Path) -> int:
        self.graphs.update(force=True)
        return self.graphs.export_all_images(directory)

    # ------------------------------------------------------------------
    # Database sync helpers (read-only views)
    # ------------------------------------------------------------------

    def sync_from_memory(
        self,
        recovery_history: Optional[Sequence[dict]] = None,
        learning_history: Optional[Sequence[dict]] = None,
        landmarks: Optional[Sequence] = None,
    ) -> None:
        """
        Optionally inject historical rows from the Landmark Memory Bank
        so graphs reflect past runs after a restart.
        """
        if recovery_history:
            for i, row in enumerate(recovery_history):
                self.collect_metrics(
                    recovery_time=float(row.get("recovery_duration", 0)),
                    recovery_success=1 if row.get("success") else 0,
                    recovery_failure=0 if row.get("success") else 1,
                    confidence=float(row.get("confidence_after", 50)),
                    pose_error=float(row.get("pose_error_after", 0)),
                    run_index=i,
                    sim_time=float(row.get("timestamp", i)),
                )
        if landmarks:
            top = []
            for lm in list(landmarks)[:10]:
                if isinstance(lm, dict):
                    top.append(lm)
                else:
                    top.append({
                        "name": getattr(lm, "name", "?"),
                        "reliability": float(getattr(lm, "reliability_score", 0.5)),
                    })
            self.graphs.set_top_landmarks(top)

    def to_dict(self) -> Dict:
        return {
            "sample_count": len(self.collector),
            "statistics": self.get_statistics(),
            "trends": self.get_trends(),
            "latest": self.get_latest(),
            "graphs": self.list_graphs(),
        }
