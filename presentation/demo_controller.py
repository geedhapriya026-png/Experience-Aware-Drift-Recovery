"""
Demo controller – maps presentation stages to concrete simulation actions.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional

from presentation.scenario_player import Scenario, ScenarioPlayer
from presentation.timeline_manager import Stage


class DemoEvent(Enum):
    NAVIGATION_START = auto()
    DRIFT_INJECTION = auto()
    CONFIDENCE_WARNING = auto()
    RECOVERY_START = auto()
    LANDMARK_SELECTED = auto()
    DECISION_EXPLAINED = auto()
    RECOVERY_SUCCESS = auto()
    LEARNING_COMPLETE = auto()
    REPLAY_STARTED = auto()
    PRESENTATION_FINISHED = auto()
    STAGE_CHANGED = auto()


EventCallback = Callable[[DemoEvent, dict], None]


class DemoController:
    """
    Translates stage transitions into high-level simulation commands
    and publishes DemoEvents for the rest of the application.
    """

    def __init__(self, scenario_player: Optional[ScenarioPlayer] = None) -> None:
        self.scenarios = scenario_player or ScenarioPlayer()
        self._listeners: List[EventCallback] = []
        self._stage_actions: Dict[Stage, Callable[[], None]] = {
            Stage.START: self._on_start,
            Stage.NAVIGATION: self._on_navigation,
            Stage.INJECT_DRIFT: self._on_inject_drift,
            Stage.CONFIDENCE_DROP: self._on_confidence_drop,
            Stage.RECOVERY_TRIGGER: self._on_recovery_trigger,
            Stage.SEARCH_LANDMARKS: self._on_search,
            Stage.RANK_LANDMARKS: self._on_rank,
            Stage.DECISION_EXPLANATION: self._on_decision,
            Stage.RECOVERY_MOVEMENT: self._on_recovery_move,
            Stage.RECOVERY_SUCCESS: self._on_recovery_success,
            Stage.LEARNING_UPDATE: self._on_learning,
            Stage.REPLAY_SCENARIO: self._on_replay,
            Stage.IMPROVED_RECOVERY: self._on_improved,
            Stage.COMPLETE: self._on_complete,
        }
        # Pending action flags consumed by the application each frame
        self.pending: Dict[str, Any] = {}

    def add_listener(self, callback: EventCallback) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback: EventCallback) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def _emit(self, event: DemoEvent, payload: Optional[dict] = None) -> None:
        data = payload or {}
        for cb in self._listeners:
            try:
                cb(event, data)
            except Exception:
                pass

    def on_stage(self, stage: Stage) -> None:
        """Called by PresentationManager when the timeline advances."""
        self.pending.clear()
        action = self._stage_actions.get(stage)
        if action:
            action()
        self._emit(DemoEvent.STAGE_CHANGED, {"stage": stage.name})

    # ------------------------------------------------------------------
    # Stage handlers – set pending flags for the simulation to consume
    # ------------------------------------------------------------------

    def _on_start(self) -> None:
        self.pending["reset_simulation"] = True
        self.pending["start_navigation"] = True

    def _on_navigation(self) -> None:
        self.pending["navigate"] = True
        self._emit(DemoEvent.NAVIGATION_START, {})

    def _on_inject_drift(self) -> None:
        sc = self.scenarios.get_active()
        self.pending["inject_drift"] = sc.drift_level
        self.pending["drift_magnitude"] = sc.drift_magnitude
        self._emit(DemoEvent.DRIFT_INJECTION, {
            "level": sc.drift_level,
            "magnitude": sc.drift_magnitude,
        })

    def _on_confidence_drop(self) -> None:
        sc = self.scenarios.get_active()
        self.pending["force_confidence_drop"] = sc.confidence_drop_rate
        self._emit(DemoEvent.CONFIDENCE_WARNING, {"rate": sc.confidence_drop_rate})

    def _on_recovery_trigger(self) -> None:
        self.pending["request_recovery"] = True
        self._emit(DemoEvent.RECOVERY_START, {})

    def _on_search(self) -> None:
        self.pending["search_landmarks"] = True

    def _on_rank(self) -> None:
        self.pending["rank_landmarks"] = True

    def _on_decision(self) -> None:
        self.pending["explain_decision"] = True
        self._emit(DemoEvent.DECISION_EXPLAINED, {})
        self._emit(DemoEvent.LANDMARK_SELECTED, {})

    def _on_recovery_move(self) -> None:
        self.pending["execute_recovery_path"] = True

    def _on_recovery_success(self) -> None:
        self.pending["complete_recovery"] = True
        self._emit(DemoEvent.RECOVERY_SUCCESS, {})

    def _on_learning(self) -> None:
        self.pending["update_learning"] = True
        self._emit(DemoEvent.LEARNING_COMPLETE, {})

    def _on_replay(self) -> None:
        self.pending["start_replay"] = True
        self._emit(DemoEvent.REPLAY_STARTED, {})

    def _on_improved(self) -> None:
        self.pending["run_improved_recovery"] = True

    def _on_complete(self) -> None:
        self.pending["presentation_finished"] = True
        self._emit(DemoEvent.PRESENTATION_FINISHED, {})

    def consume_pending(self) -> Dict[str, Any]:
        """Return and clear pending action flags."""
        actions = dict(self.pending)
        self.pending.clear()
        return actions
