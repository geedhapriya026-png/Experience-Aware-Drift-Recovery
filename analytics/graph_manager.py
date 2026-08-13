"""
Graph manager – orchestrates generation, caching and export of live graphs.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from analytics.live_graphs import LiveGraphs
from analytics.metrics_collector import MetricsCollector


class GraphManager:
    """
    Builds and caches all analytics graphs from the metrics collector.
    Supports timed auto-refresh, pause/resume and image/CSV export.
    """

    def __init__(
        self,
        collector: Optional[MetricsCollector] = None,
        update_interval: float = 2.0,
    ) -> None:
        self.collector = collector or MetricsCollector()
        self.graphs = LiveGraphs()
        self.update_interval = update_interval
        self._last_update = 0.0
        self._paused = False
        self._cache: Dict[str, object] = {}
        self._top_landmarks: List[dict] = []
        self._conf_gains: List[float] = []

    def set_collector(self, collector: MetricsCollector) -> None:
        self.collector = collector

    def set_top_landmarks(self, landmarks: Sequence[dict]) -> None:
        self._top_landmarks = list(landmarks)[:10]

    def record_confidence_gain(self, gain: float) -> None:
        self._conf_gains.append(gain)
        if len(self._conf_gains) > 200:
            self._conf_gains = self._conf_gains[-200:]

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def reset(self) -> None:
        self._cache.clear()
        self._conf_gains.clear()
        self._last_update = 0.0

    def update(self, force: bool = False) -> None:
        if self._paused and not force:
            return
        now = time.perf_counter()
        if not force and (now - self._last_update) < self.update_interval:
            return
        self._last_update = now
        self._rebuild_all()

    def _rebuild_all(self) -> None:
        c = self.collector
        times = c.timestamps(400)
        runs = c.series("run_index", 400)
        self._cache["recovery_time"] = self.graphs.recovery_time_vs_run(
            runs, c.series("recovery_time", 400)
        )
        self._cache["reliability"] = self.graphs.reliability_vs_run(
            runs, c.series("reliability", 400)
        )
        self._cache["confidence"] = self.graphs.confidence_vs_time(
            times, c.series("confidence", 400)
        )
        self._cache["success_rate"] = self.graphs.success_rate_vs_run(
            runs, c.series("success_rate", 400)
        )
        rewards = c.series("learning_reward", 400)
        steps = list(range(len(rewards)))
        self._cache["learning_curve"] = self.graphs.learning_curve(steps, rewards)
        self._cache["drift"] = self.graphs.drift_vs_time(times, c.series("drift", 400))
        self._cache["pose_error"] = self.graphs.pose_error_vs_time(
            times, c.series("pose_error", 400)
        )
        if self._conf_gains:
            idxs = list(range(1, len(self._conf_gains) + 1))
            self._cache["conf_gain"] = self.graphs.confidence_improvement(
                idxs, self._conf_gains
            )
        if self._top_landmarks:
            names = [str(lm.get("name", "?"))[:14] for lm in self._top_landmarks]
            scores = [float(lm.get("reliability", 0)) for lm in self._top_landmarks]
            self._cache["top_trusted"] = self.graphs.top_trusted_landmarks(names, scores)

        latest = c.latest
        if latest:
            self._cache["distribution"] = self.graphs.recovery_distribution(
                latest.recovery_success, latest.recovery_failure
            )

    def get_graph(self, name: str):
        return self._cache.get(name)

    def get_all_graphs(self) -> Dict[str, object]:
        return dict(self._cache)

    def export_image(self, name: str, path: Path) -> bool:
        fig = self._cache.get(name)
        return self.graphs.save_figure(fig, path)  # type: ignore

    def export_all_images(self, directory: Path) -> int:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        count = 0
        for name, fig in self._cache.items():
            if self.graphs.save_figure(fig, directory / f"{name}.png"):  # type: ignore
                count += 1
        return count

    def list_available(self) -> List[str]:
        return list(self._cache.keys())
