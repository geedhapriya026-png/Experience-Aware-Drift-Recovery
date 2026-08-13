"""
Live graph definitions – produce matplotlib Figure objects from metric series.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    Figure = object  # type: ignore


class LiveGraphs:
    """
    Builds individual analytics graphs.
    Returns matplotlib Figure instances (or None if matplotlib unavailable).
    """

    STYLE = {
        "facecolor": "#1c1f26",
        "axis_color": "#a0aab8",
        "grid_color": "#2d3440",
        "line_blue": "#3884ff",
        "line_green": "#2ecc71",
        "line_orange": "#f39c12",
        "line_red": "#e74c3c",
        "line_purple": "#9b59b6",
        "line_cyan": "#1abc9c",
    }

    def __init__(self, dpi: int = 100) -> None:
        self.dpi = dpi

    def _new_fig(self, title: str, xlabel: str, ylabel: str) -> Optional["Figure"]:
        if not HAS_MPL:
            return None
        fig, ax = plt.subplots(figsize=(6, 3.2), dpi=self.dpi)
        fig.patch.set_facecolor(self.STYLE["facecolor"])
        ax.set_facecolor(self.STYLE["facecolor"])
        ax.set_title(title, color=self.STYLE["axis_color"], fontsize=11)
        ax.set_xlabel(xlabel, color=self.STYLE["axis_color"], fontsize=9)
        ax.set_ylabel(ylabel, color=self.STYLE["axis_color"], fontsize=9)
        ax.tick_params(colors=self.STYLE["axis_color"], labelsize=8)
        ax.grid(True, color=self.STYLE["grid_color"], linewidth=0.6)
        for spine in ax.spines.values():
            spine.set_color(self.STYLE["grid_color"])
        return fig

    def recovery_time_vs_run(
        self, run_indices: Sequence[float], times: Sequence[float]
    ) -> Optional["Figure"]:
        fig = self._new_fig("Recovery Time vs Run", "Simulation Run", "Time (s)")
        if fig is None or not times:
            return fig
        ax = fig.axes[0]
        ax.plot(run_indices, times, color=self.STYLE["line_purple"], linewidth=1.5)
        ax.fill_between(run_indices, times, alpha=0.15, color=self.STYLE["line_purple"])
        fig.tight_layout()
        return fig

    def reliability_vs_run(
        self, run_indices: Sequence[float], values: Sequence[float]
    ) -> Optional["Figure"]:
        fig = self._new_fig("Reliability vs Run", "Simulation Run", "Reliability")
        if fig is None or not values:
            return fig
        ax = fig.axes[0]
        ax.plot(run_indices, values, color=self.STYLE["line_green"], linewidth=1.5)
        ax.set_ylim(0, 1.05)
        fig.tight_layout()
        return fig

    def confidence_vs_time(
        self, times: Sequence[float], values: Sequence[float]
    ) -> Optional["Figure"]:
        fig = self._new_fig("Confidence vs Time", "Time (s)", "Confidence %")
        if fig is None or not values:
            return fig
        ax = fig.axes[0]
        ax.plot(times, values, color=self.STYLE["line_blue"], linewidth=1.4)
        ax.axhline(40, color=self.STYLE["line_orange"], linestyle="--", linewidth=0.8, label="Threshold")
        ax.set_ylim(0, 105)
        ax.legend(facecolor=self.STYLE["facecolor"], labelcolor=self.STYLE["axis_color"], fontsize=8)
        fig.tight_layout()
        return fig

    def success_rate_vs_run(
        self, run_indices: Sequence[float], rates: Sequence[float]
    ) -> Optional["Figure"]:
        fig = self._new_fig("Success Rate vs Run", "Simulation Run", "Success Rate")
        if fig is None or not rates:
            return fig
        ax = fig.axes[0]
        ax.plot(run_indices, rates, color=self.STYLE["line_cyan"], linewidth=1.5)
        ax.set_ylim(0, 1.05)
        fig.tight_layout()
        return fig

    def learning_curve(
        self, steps: Sequence[float], rewards: Sequence[float]
    ) -> Optional["Figure"]:
        fig = self._new_fig("Learning Curve", "Learning Step", "Average Reward")
        if fig is None or not rewards:
            return fig
        ax = fig.axes[0]
        ax.plot(steps, rewards, color=self.STYLE["line_orange"], linewidth=1.5)
        fig.tight_layout()
        return fig

    def drift_vs_time(
        self, times: Sequence[float], values: Sequence[float]
    ) -> Optional["Figure"]:
        fig = self._new_fig("Drift Magnitude vs Time", "Time (s)", "Drift (px)")
        if fig is None or not values:
            return fig
        ax = fig.axes[0]
        ax.plot(times, values, color=self.STYLE["line_red"], linewidth=1.4)
        fig.tight_layout()
        return fig

    def pose_error_vs_time(
        self, times: Sequence[float], values: Sequence[float]
    ) -> Optional["Figure"]:
        fig = self._new_fig("Pose Error vs Time", "Time (s)", "Error (px)")
        if fig is None or not values:
            return fig
        ax = fig.axes[0]
        ax.plot(times, values, color=self.STYLE["line_orange"], linewidth=1.4)
        fig.tight_layout()
        return fig

    def confidence_improvement(
        self, indices: Sequence[float], gains: Sequence[float]
    ) -> Optional["Figure"]:
        fig = self._new_fig("Confidence Gain After Recovery", "Recovery #", "Δ Confidence")
        if fig is None or not gains:
            return fig
        ax = fig.axes[0]
        colors = [self.STYLE["line_green"] if g >= 0 else self.STYLE["line_red"] for g in gains]
        ax.bar(indices, gains, color=colors, width=0.7)
        fig.tight_layout()
        return fig

    def top_trusted_landmarks(
        self, names: Sequence[str], scores: Sequence[float]
    ) -> Optional["Figure"]:
        fig = self._new_fig("Top Trusted Landmarks", "Reliability", "Landmark")
        if fig is None or not names:
            return fig
        ax = fig.axes[0]
        y = np.arange(len(names))
        ax.barh(y, scores, color=self.STYLE["line_green"], height=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels(list(names), fontsize=8, color=self.STYLE["axis_color"])
        ax.set_xlim(0, 1.05)
        fig.tight_layout()
        return fig

    def recovery_distribution(
        self, successes: int, failures: int
    ) -> Optional["Figure"]:
        fig = self._new_fig("Recovery Distribution", "", "")
        if fig is None:
            return fig
        ax = fig.axes[0]
        sizes = [max(0, successes), max(0, failures)]
        if sum(sizes) == 0:
            sizes = [1, 0]
        ax.pie(
            sizes,
            labels=["Success", "Failure"],
            colors=[self.STYLE["line_green"], self.STYLE["line_red"]],
            autopct="%1.0f%%",
            textprops={"color": self.STYLE["axis_color"], "fontsize": 9},
        )
        fig.tight_layout()
        return fig

    def save_figure(self, fig: Optional["Figure"], path: Path) -> bool:
        if fig is None or not HAS_MPL:
            return False
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(path), facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        return True
