"""
Module loader – creates and wires all subsystem instances.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import config
from core.logger import AppLogger


@dataclass
class LoadedModules:
    """Container for every subsystem instance used by the application."""
    # Map / world
    world_map: Any = None
    camera: Any = None
    # Robot
    robot: Any = None
    navigator: Any = None
    # Localization & drift
    localization: Any = None
    drift: Any = None
    confidence: Any = None
    # Memory / learning
    landmark_memory: Any = None
    learning_manager: Any = None
    # Recovery / decision
    recovery: Any = None
    decision: Any = None
    # Visualization / UI
    visualization: Any = None
    ui: Any = None
    # Analytics / presentation / reports
    analytics: Any = None
    presentation: Any = None
    reports: Any = None
    # Health flags
    health: Dict[str, bool] = field(default_factory=dict)


class ModuleLoader:
    """
    Instantiates subsystems in dependency order.
    Failures are logged; the application continues with degraded capability.
    """

    def __init__(self) -> None:
        self._logger = AppLogger.get()
        self.modules = LoadedModules()

    def load_all(self) -> LoadedModules:
        self._load_map()
        self._load_robot()
        self._load_localization()
        self._load_drift()
        self._load_confidence()
        self._load_memory()
        self._load_learning()
        self._load_recovery()
        self._load_decision()
        self._load_visualization()
        self._load_ui()
        self._load_analytics()
        self._load_presentation()
        self._load_reports()
        self._logger.info(
            "Module load complete: %s",
            {k: v for k, v in self.modules.health.items()},
        )
        return self.modules

    # ------------------------------------------------------------------
    def _ok(self, name: str, obj: Any) -> Any:
        self.modules.health[name] = obj is not None
        return obj

    def _load_map(self) -> None:
        try:
            from core.map import Map
            from core.camera import Camera
            world = Map()
            if hasattr(world, "generate"):
                world.generate()
            elif hasattr(world, "load"):
                world.load()
            cam = Camera(
                getattr(config, "WINDOW_WIDTH", 1600),
                getattr(config, "WINDOW_HEIGHT", 900),
            )
            if hasattr(cam, "set_world_size"):
                w = getattr(world, "width", 3000)
                h = getattr(world, "height", 2000)
                cam.set_world_size(w, h)
            self.modules.world_map = self._ok("map", world)
            self.modules.camera = self._ok("camera", cam)
        except Exception as exc:
            self._logger.error("Map load failed: %s", exc)
            self.modules.health["map"] = False

    def _load_robot(self) -> None:
        try:
            from core.robot import Robot
            from core.navigator import Navigator
            robot = Robot()
            if self.modules.world_map and hasattr(robot, "set_map"):
                robot.set_map(self.modules.world_map)
            nav = Navigator(robot) if hasattr(Navigator, "__init__") else Navigator()
            self.modules.robot = self._ok("robot", robot)
            self.modules.navigator = self._ok("navigator", nav)
        except Exception as exc:
            self._logger.error("Robot load failed: %s", exc)
            self.modules.health["robot"] = False

    def _load_localization(self) -> None:
        try:
            from core.localization import LocalizationSystem
            loc = LocalizationSystem()
            self.modules.localization = self._ok("localization", loc)
        except Exception as exc:
            self._logger.error("Localization load failed: %s", exc)
            self.modules.health["localization"] = False

    def _load_drift(self) -> None:
        try:
            from core.drift_generator import DriftGenerator
            drift = DriftGenerator()
            self.modules.drift = self._ok("drift", drift)
        except Exception as exc:
            self._logger.error("Drift load failed: %s", exc)
            self.modules.health["drift"] = False

    def _load_confidence(self) -> None:
        try:
            from core.confidence_monitor import ConfidenceMonitor
            conf = ConfidenceMonitor()
            self.modules.confidence = self._ok("confidence", conf)
        except Exception as exc:
            self._logger.error("Confidence load failed: %s", exc)
            self.modules.health["confidence"] = False

    def _load_memory(self) -> None:
        try:
            from learning.landmark_memory import LandmarkMemory
            mem = LandmarkMemory()
            mem.initialize()
            # Import map landmarks if available
            if self.modules.world_map and hasattr(self.modules.world_map, "landmarks"):
                try:
                    mem.import_from_map(self.modules.world_map.landmarks)
                except Exception:
                    pass
            self.modules.landmark_memory = self._ok("memory", mem)
        except Exception as exc:
            self._logger.error("Memory load failed: %s", exc)
            self.modules.health["memory"] = False

    def _load_learning(self) -> None:
        try:
            from learning.learning_manager import LearningManager
            from learning.reliability_engine import ReliabilityLearningEngine
            engine = ReliabilityLearningEngine()
            mgr = LearningManager(
                memory=self.modules.landmark_memory,
                engine=engine,
            )
            mgr.initialize()
            self.modules.learning_manager = self._ok("learning", mgr)
        except Exception as exc:
            self._logger.error("Learning load failed: %s", exc)
            self.modules.health["learning"] = False

    def _load_recovery(self) -> None:
        try:
            from core.recovery_manager import RecoveryManager
            from core.recovery_planner import RecoveryPlanner
            planner = RecoveryPlanner()
            mgr = RecoveryManager(planner=planner)
            self.modules.recovery = self._ok("recovery", mgr)
        except Exception as exc:
            self._logger.error("Recovery load failed: %s", exc)
            self.modules.health["recovery"] = False

    def _load_decision(self) -> None:
        try:
            from core.decision_engine import DecisionEngine
            dec = DecisionEngine()
            self.modules.decision = self._ok("decision", dec)
        except Exception as exc:
            self._logger.error("Decision load failed: %s", exc)
            self.modules.health["decision"] = False

    def _load_visualization(self) -> None:
        try:
            from core.visualization_engine import VisualizationEngine
            vis = VisualizationEngine()
            self.modules.visualization = self._ok("visualization", vis)
        except Exception as exc:
            self._logger.error("Visualization load failed: %s", exc)
            self.modules.health["visualization"] = False

    def _load_ui(self) -> None:
        try:
            from ui.ui_manager import UIManager
            ui = UIManager(
                getattr(config, "WINDOW_WIDTH", 1600),
                getattr(config, "WINDOW_HEIGHT", 900),
            )
            self.modules.ui = self._ok("ui", ui)
        except Exception as exc:
            self._logger.error("UI load failed: %s", exc)
            self.modules.health["ui"] = False

    def _load_analytics(self) -> None:
        try:
            from analytics.analytics_manager import AnalyticsManager
            ana = AnalyticsManager()
            self.modules.analytics = self._ok("analytics", ana)
        except Exception as exc:
            self._logger.error("Analytics load failed: %s", exc)
            self.modules.health["analytics"] = False

    def _load_presentation(self) -> None:
        try:
            from presentation.presentation_manager import PresentationManager
            pres = PresentationManager()
            self.modules.presentation = self._ok("presentation", pres)
        except Exception as exc:
            self._logger.error("Presentation load failed: %s", exc)
            self.modules.health["presentation"] = False

    def _load_reports(self) -> None:
        try:
            from reporting.report_generator import ReportGenerator
            rep = ReportGenerator()
            self.modules.reports = self._ok("reports", rep)
        except Exception as exc:
            self._logger.error("Reports load failed: %s", exc)
            self.modules.health["reports"] = False
