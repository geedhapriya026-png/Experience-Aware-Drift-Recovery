"""
RecoveryManager – orchestrates the full recovery lifecycle,
state machine, planner and event publishing.
"""

from __future__ import annotations

import time
from enum import Enum, auto
from typing import Callable, List, Optional, Sequence, Tuple

from core.recovery_path import RecoveryPath
from core.recovery_planner import RecoveryPlanner
from core.recovery_state_machine import RecoveryState, RecoveryStateMachine
from core.recovery_strategy import RankedCandidate, RecoveryStrategy, StrategyType


class RecoveryEvent(Enum):
    RECOVERY_REQUESTED = auto()
    RECOVERY_STARTED = auto()
    LANDMARK_SELECTED = auto()
    RECOVERY_PROGRESS = auto()
    RECOVERY_COMPLETED = auto()
    RECOVERY_FAILED = auto()
    RECOVERY_CANCELLED = auto()
    RECOVERY_PAUSED = auto()
    RECOVERY_RESUMED = auto()


EventCallback = Callable[[RecoveryEvent, dict], None]


class RecoveryManager:
    """
    Top-level recovery controller.
    Accepts recovery requests (from ConfidenceMonitor or manual trigger),
    drives the state machine, and exposes progress / status to the UI.
    """

    def __init__(
        self,
        planner: Optional[RecoveryPlanner] = None,
        strategy: Optional[RecoveryStrategy] = None,
    ) -> None:
        self.strategy = strategy or RecoveryStrategy()
        self.planner = planner or RecoveryPlanner(strategy=self.strategy)
        self.fsm = RecoveryStateMachine()

        self._listeners: List[EventCallback] = []
        self._landmarks: Sequence = []
        self._robot_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)

        # Statistics
        self.recovery_count: int = 0
        self.success_count: int = 0
        self.failure_count: int = 0
        self._current_start_time: float = 0.0
        self._last_duration: float = 0.0

    # ------------------------------------------------------------------
    # Event system
    # ------------------------------------------------------------------

    def add_listener(self, callback: EventCallback) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback: EventCallback) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def _emit(self, event: RecoveryEvent, payload: Optional[dict] = None) -> None:
        data = payload or {}
        for cb in self._listeners:
            try:
                cb(event, data)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Public recovery API
    # ------------------------------------------------------------------

    def request_recovery(
        self,
        landmarks: Sequence,
        robot_x: float,
        robot_y: float,
        robot_heading: float = 0.0,
    ) -> bool:
        """
        Begin a recovery cycle.
        Returns True if the request was accepted.
        """
        if self.fsm.is_active and self.fsm.state != RecoveryState.FAILED:
            return False

        self._landmarks = landmarks
        self._robot_pose = (robot_x, robot_y, robot_heading)
        self.planner.reset()
        self.planner.reset_tried()

        if not self.fsm.transition(RecoveryState.RECOVERY_REQUESTED):
            self.fsm.force(RecoveryState.RECOVERY_REQUESTED)

        self._emit(RecoveryEvent.RECOVERY_REQUESTED, {
            "robot_pose": list(self._robot_pose),
        })
        self._current_start_time = time.perf_counter()
        self.recovery_count += 1

        # Immediately advance through search → rank → plan
        return self._run_pipeline()

    def cancel_recovery(self) -> None:
        self.fsm.force(RecoveryState.CANCELLED)
        self.planner.reset()
        self._emit(RecoveryEvent.RECOVERY_CANCELLED, {})
        self.fsm.transition(RecoveryState.IDLE)

    def pause_recovery(self) -> None:
        if self.fsm.state == RecoveryState.MOVING:
            self.fsm.transition(RecoveryState.PAUSED)
            self._emit(RecoveryEvent.RECOVERY_PAUSED, {})

    def resume_recovery(self) -> None:
        if self.fsm.state == RecoveryState.PAUSED:
            self.fsm.transition(RecoveryState.MOVING)
            self._emit(RecoveryEvent.RECOVERY_RESUMED, {})

    def rank_landmarks(
        self,
        landmarks: Sequence,
        robot_x: float,
        robot_y: float,
    ) -> List[RankedCandidate]:
        return self.planner.search_and_rank(landmarks, robot_x, robot_y)

    def plan_path(
        self,
        start_x: float,
        start_y: float,
        candidate: Optional[RankedCandidate] = None,
    ) -> Optional[RecoveryPath]:
        return self.planner.plan_path(start_x, start_y, candidate)

    def execute_strategy(
        self,
        landmarks: Sequence,
        robot_x: float,
        robot_y: float,
    ) -> Optional[RecoveryPath]:
        return self.planner.execute_strategy(landmarks, robot_x, robot_y)

    def get_candidates(self) -> List[RankedCandidate]:
        return self.planner.get_candidates()

    def get_best_candidate(self) -> Optional[RankedCandidate]:
        return self.planner.get_best_candidate()

    def get_recovery_status(self) -> dict:
        return {
            "state": self.fsm.state.name,
            "is_active": self.fsm.is_active,
            "recovery_count": self.recovery_count,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "last_duration": self._last_duration,
            "planner": self.planner.get_status(),
            "fsm": self.fsm.to_dict(),
        }

    def get_recovery_path(self) -> Optional[RecoveryPath]:
        return self.planner.current_path

    def get_visualization_data(self) -> dict:
        """Data package for future UI rendering (no drawing here)."""
        best = self.planner.best_candidate
        path = self.planner.current_path
        return {
            "search_radius": self.planner.search_radius,
            "candidates": [c.to_dict() for c in self.planner.candidates],
            "selected_landmark": best.to_dict() if best else None,
            "recovery_path": path.to_dict() if path else None,
            "waypoints": list(path.waypoints) if path else [],
            "recovery_state": self.fsm.state.name,
            "progress": path.progress if path else 0.0,
        }

    # ------------------------------------------------------------------
    # Progress update (called each frame while recovering)
    # ------------------------------------------------------------------

    def update(
        self,
        robot_x: float,
        robot_y: float,
        arrived_at_waypoint: bool = False,
        landmark_matched: bool = False,
        relocalization_success: bool = False,
    ) -> None:
        """
        Advance the recovery state machine based on navigation feedback.
        """
        state = self.fsm.state

        if state == RecoveryState.MOVING:
            path = self.planner.current_path
            if path is None:
                self._fail("no_path")
                return
            if arrived_at_waypoint:
                if path.is_complete() or not path.advance():
                    self.fsm.transition(RecoveryState.MATCHING)
                    self._emit(RecoveryEvent.RECOVERY_PROGRESS, {
                        "phase": "matching",
                        "progress": 1.0,
                    })
                else:
                    self._emit(RecoveryEvent.RECOVERY_PROGRESS, {
                        "phase": "moving",
                        "progress": path.progress,
                        "waypoint_index": path.current_index,
                    })

        elif state == RecoveryState.MATCHING:
            if landmark_matched:
                self.fsm.transition(RecoveryState.RE_LOCALIZING)
            # Matching timeout / failure handled externally via report_failure

        elif state == RecoveryState.RE_LOCALIZING:
            if relocalization_success:
                self._complete()
            # Failure handled via report_failure

    def report_failure(self, reason: str = "unknown") -> None:
        """Called when the current landmark recovery attempt fails."""
        self.fsm.transition(RecoveryState.FAILED)
        self.failure_count += 1
        self._emit(RecoveryEvent.RECOVERY_FAILED, {"reason": reason})

        # Automatically try the next candidate
        nxt = self.planner.select_next_candidate()
        if nxt is not None:
            self.fsm.transition(RecoveryState.SEARCHING)
            self._run_pipeline(skip_search=True)
        else:
            self.fsm.force(RecoveryState.IDLE)

    def report_success(self) -> None:
        self._complete()

    # ------------------------------------------------------------------
    # Internal pipeline
    # ------------------------------------------------------------------

    def _run_pipeline(self, skip_search: bool = False) -> bool:
        x, y, _ = self._robot_pose

        if not skip_search:
            self.fsm.transition(RecoveryState.SEARCHING)
            self.planner.search_and_rank(self._landmarks, x, y)

        self.fsm.transition(RecoveryState.RANKING)
        best = self.planner.get_best_candidate()
        if best is None:
            self._fail("no_candidates")
            return False

        self._emit(RecoveryEvent.LANDMARK_SELECTED, best.to_dict())
        self.fsm.transition(RecoveryState.PLANNING)

        path = self.planner.plan_path(x, y, best)
        if path is None or not path.waypoints:
            self._fail("path_failed")
            return False

        self.fsm.transition(RecoveryState.MOVING)
        self._emit(RecoveryEvent.RECOVERY_STARTED, {
            "landmark_id": best.landmark_id,
            "path_length": path.path_length,
            "estimated_duration": path.estimated_duration,
        })
        return True

    def _complete(self) -> None:
        self.fsm.transition(RecoveryState.RECOVERED)
        self.success_count += 1
        self._last_duration = time.perf_counter() - self._current_start_time
        self._emit(RecoveryEvent.RECOVERY_COMPLETED, {
            "duration": self._last_duration,
            "landmark_id": (
                self.planner.best_candidate.landmark_id
                if self.planner.best_candidate else None
            ),
        })
        self.fsm.transition(RecoveryState.IDLE)

    def _fail(self, reason: str) -> None:
        self.fsm.force(RecoveryState.FAILED)
        self.failure_count += 1
        self._last_duration = time.perf_counter() - self._current_start_time
        self._emit(RecoveryEvent.RECOVERY_FAILED, {"reason": reason})
        self.fsm.force(RecoveryState.IDLE)

    def reset(self) -> None:
        self.fsm.reset()
        self.planner.reset()
        self._landmarks = []
        self._current_start_time = 0.0

    def to_dict(self) -> dict:
        return self.get_recovery_status()
