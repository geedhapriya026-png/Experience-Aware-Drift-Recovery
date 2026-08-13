"""
Main Dashboard – orchestrates all panels into a professional HMI layout.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pygame

from ui.dashboard_layout import DashboardLayout, LayoutRects
from ui.robot_panel import LocalizationPanel, RobotPanel
from ui.simulation_panel import BottomBar, SimulationPanel, TopBar
from ui.status_panel import (
    ConfidencePanel,
    DecisionPanel,
    DriftPanel,
    LandmarkSummaryPanel,
    LearningPanel,
    RecoveryPanel,
)


class Dashboard:
    """
    Professional robotics dashboard.
    Call resize() on window changes, update() with a data dict, then draw().
    """

    def __init__(self, width: int = 1600, height: int = 900) -> None:
        self.layout_engine = DashboardLayout()
        self.rects: LayoutRects = self.layout_engine.compute(width, height)

        self.top_bar = TopBar(self.rects.top_bar)
        self.bottom_bar = BottomBar(self.rects.bottom_bar)

        self.robot_panel = RobotPanel(self.rects.robot_panel)
        self.loc_panel = LocalizationPanel(self.rects.localization_panel)
        self.conf_panel = ConfidencePanel(self.rects.confidence_panel)
        self.drift_panel = DriftPanel(self.rects.drift_panel)
        self.recovery_panel = RecoveryPanel(self.rects.recovery_panel)

        self.learning_panel = LearningPanel(self.rects.learning_panel)
        self.landmark_panel = LandmarkSummaryPanel(self.rects.landmark_panel)
        self.decision_panel = DecisionPanel(self.rects.decision_panel)
        self.sim_panel = SimulationPanel(self.rects.simulation_panel)

        self._panels_visible = {
            "robot": True,
            "localization": True,
            "confidence": True,
            "drift": True,
            "recovery": True,
            "learning": True,
            "landmarks": True,
            "decision": True,
            "simulation": True,
        }
        self._message: str = "System ready"

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def resize(self, width: int, height: int) -> None:
        self.rects = self.layout_engine.compute(width, height)
        self.top_bar.resize(self.rects.top_bar)
        self.bottom_bar.resize(self.rects.bottom_bar)
        self.robot_panel.resize(self.rects.robot_panel)
        self.loc_panel.resize(self.rects.localization_panel)
        self.conf_panel.resize(self.rects.confidence_panel)
        self.drift_panel.resize(self.rects.drift_panel)
        self.recovery_panel.resize(self.rects.recovery_panel)
        self.learning_panel.resize(self.rects.learning_panel)
        self.landmark_panel.resize(self.rects.landmark_panel)
        self.decision_panel.resize(self.rects.decision_panel)
        self.sim_panel.resize(self.rects.simulation_panel)

    @property
    def center_rect(self) -> pygame.Rect:
        """Viewport rectangle for the VisualizationEngine."""
        return self.rects.center

    # ------------------------------------------------------------------
    # Data update
    # ------------------------------------------------------------------

    def update(self, data: Optional[Dict] = None, dt: float = 0.016) -> None:
        """
        Refresh all panels from a unified data dictionary.
        Missing keys are ignored (panels keep previous values).
        """
        if not data:
            return
        d = data

        self.top_bar.update_data(
            mode=d.get("mode", "Simulation"),
            status=d.get("status", "Ready"),
            fps=d.get("fps", 0.0),
            sim_time=d.get("sim_time", 0.0),
        )

        self.robot_panel.update_data(
            name=d.get("robot_name", "EADR-1"),
            state=d.get("robot_state", "IDLE"),
            velocity=d.get("velocity", 0.0),
            heading=d.get("heading", 0.0),
            battery=d.get("battery", 100.0),
            goal=d.get("goal", "—"),
            dt=dt,
        )

        self.loc_panel.update_data(
            true_xy=d.get("true_xy", (0.0, 0.0)),
            est_xy=d.get("est_xy", (0.0, 0.0)),
            pos_error=d.get("pos_error", 0.0),
            head_error=d.get("head_error", 0.0),
            uncertainty=d.get("uncertainty", 0.0),
        )

        self.conf_panel.update_data(
            confidence=d.get("confidence", 100.0),
            level=d.get("confidence_level", "Excellent"),
            trend=d.get("confidence_trend", "stable"),
            threshold=d.get("recovery_threshold", 40.0),
            dt=dt,
        )

        self.drift_panel.update_data(
            current=d.get("drift", 0.0),
            maximum=d.get("max_drift", 0.0),
            level=d.get("drift_level", "GREEN"),
            noise=d.get("noise_level", 1.0),
        )

        self.recovery_panel.update_data(
            state=d.get("recovery_state", "IDLE"),
            count=d.get("recovery_count", 0),
            landmark=d.get("recovery_landmark", "—"),
            progress=d.get("recovery_progress", 0.0),
            result=d.get("recovery_result", "—"),
            dt=dt,
        )

        self.learning_panel.update_data(
            steps=d.get("learning_steps", 0),
            best=d.get("best_landmark", "—"),
            improved=d.get("most_improved", "—"),
            avg_reward=d.get("avg_reward", 0.0),
        )

        self.landmark_panel.update_data(d.get("top_landmarks"))

        self.decision_panel.update_data(
            selected=d.get("decision_landmark", "—"),
            score=d.get("decision_score", 0.0),
            rank=d.get("decision_rank", 0),
            reason=d.get("decision_reason", ""),
        )

        self.sim_panel.update_data(
            sim_time=d.get("sim_time", 0.0),
            fps=d.get("fps", 0.0),
            frames=d.get("frames", 0),
            db_ok=d.get("db_ok", True),
        )

        self.bottom_bar.update_data(
            mouse=d.get("mouse_world"),
            robot=d.get("true_xy"),
            estimated=d.get("est_xy"),
            message=d.get("message", self._message),
        )

    def refresh(self, data: Optional[Dict] = None, dt: float = 0.016) -> None:
        self.update(data, dt)

    def show_message(self, msg: str) -> None:
        self._message = msg
        self.bottom_bar.show_message(msg)

    def hide_panel(self, name: str) -> None:
        self._panels_visible[name] = False

    def show_panel(self, name: str) -> None:
        self._panels_visible[name] = True

    # ------------------------------------------------------------------
    # Draw
    # ------------------------------------------------------------------

    def draw(self, surface: pygame.Surface) -> None:
        self.top_bar.draw(surface)

        if self._panels_visible.get("robot", True):
            self.robot_panel.draw(surface)
        if self._panels_visible.get("localization", True):
            self.loc_panel.draw(surface)
        if self._panels_visible.get("confidence", True):
            self.conf_panel.draw(surface)
        if self._panels_visible.get("drift", True):
            self.drift_panel.draw(surface)
        if self._panels_visible.get("recovery", True):
            self.recovery_panel.draw(surface)

        if self._panels_visible.get("learning", True):
            self.learning_panel.draw(surface)
        if self._panels_visible.get("landmarks", True):
            self.landmark_panel.draw(surface)
        if self._panels_visible.get("decision", True):
            self.decision_panel.draw(surface)
        if self._panels_visible.get("simulation", True):
            self.sim_panel.draw(surface)

        self.bottom_bar.draw(surface)
