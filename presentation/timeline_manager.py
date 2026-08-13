"""
Timeline manager – tracks presentation stages, elapsed time and progress.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional


class Stage(Enum):
    START = auto()
    NAVIGATION = auto()
    INJECT_DRIFT = auto()
    CONFIDENCE_DROP = auto()
    RECOVERY_TRIGGER = auto()
    SEARCH_LANDMARKS = auto()
    RANK_LANDMARKS = auto()
    DECISION_EXPLANATION = auto()
    RECOVERY_MOVEMENT = auto()
    RECOVERY_SUCCESS = auto()
    LEARNING_UPDATE = auto()
    REPLAY_SCENARIO = auto()
    IMPROVED_RECOVERY = auto()
    COMPLETE = auto()


STAGE_ORDER: List[Stage] = list(Stage)

STAGE_NAMES: Dict[Stage, str] = {
    Stage.START: "Start Simulation",
    Stage.NAVIGATION: "Robot Navigation",
    Stage.INJECT_DRIFT: "Inject Drift",
    Stage.CONFIDENCE_DROP: "Confidence Drop",
    Stage.RECOVERY_TRIGGER: "Recovery Trigger",
    Stage.SEARCH_LANDMARKS: "Search Landmarks",
    Stage.RANK_LANDMARKS: "Rank Landmarks",
    Stage.DECISION_EXPLANATION: "Decision Explanation",
    Stage.RECOVERY_MOVEMENT: "Recovery Movement",
    Stage.RECOVERY_SUCCESS: "Recovery Success",
    Stage.LEARNING_UPDATE: "Learning Update",
    Stage.REPLAY_SCENARIO: "Replay Scenario",
    Stage.IMPROVED_RECOVERY: "Improved Recovery",
    Stage.COMPLETE: "Presentation Complete",
}

# Default duration (seconds) for each stage at 1× speed
DEFAULT_DURATIONS: Dict[Stage, float] = {
    Stage.START: 2.0,
    Stage.NAVIGATION: 5.0,
    Stage.INJECT_DRIFT: 3.0,
    Stage.CONFIDENCE_DROP: 3.5,
    Stage.RECOVERY_TRIGGER: 2.5,
    Stage.SEARCH_LANDMARKS: 3.0,
    Stage.RANK_LANDMARKS: 3.0,
    Stage.DECISION_EXPLANATION: 4.0,
    Stage.RECOVERY_MOVEMENT: 5.0,
    Stage.RECOVERY_SUCCESS: 3.0,
    Stage.LEARNING_UPDATE: 3.5,
    Stage.REPLAY_SCENARIO: 2.5,
    Stage.IMPROVED_RECOVERY: 5.0,
    Stage.COMPLETE: 2.0,
}


@dataclass
class TimelineManager:
    """Manages stage progression and timing for the presentation."""

    durations: Dict[Stage, float] = field(default_factory=lambda: dict(DEFAULT_DURATIONS))
    speed: float = 1.0
    pause_between: float = 0.4

    def __post_init__(self) -> None:
        self.stage: Stage = Stage.START
        self.stage_index: int = 0
        self.stage_elapsed: float = 0.0
        self.total_elapsed: float = 0.0
        self.paused: bool = True
        self.finished: bool = False
        self._stage_start: float = 0.0

    def start(self) -> None:
        self.stage = Stage.START
        self.stage_index = 0
        self.stage_elapsed = 0.0
        self.total_elapsed = 0.0
        self.paused = False
        self.finished = False
        self._stage_start = time.perf_counter()

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        if not self.finished:
            self.paused = False
            self._stage_start = time.perf_counter() - self.stage_elapsed / max(0.01, self.speed)

    def stop(self) -> None:
        self.paused = True
        self.finished = True

    def restart(self) -> None:
        self.start()

    def set_speed(self, speed: float) -> None:
        self.speed = max(0.1, min(5.0, speed))

    def current_duration(self) -> float:
        return self.durations.get(self.stage, 3.0) / max(0.01, self.speed)

    def remaining(self) -> float:
        return max(0.0, self.current_duration() - self.stage_elapsed)

    def progress(self) -> float:
        """0..1 overall presentation progress."""
        total = sum(self.durations.values()) / max(0.01, self.speed)
        if total <= 0:
            return 1.0
        done = sum(
            self.durations[s] / max(0.01, self.speed)
            for s in STAGE_ORDER[: self.stage_index]
        )
        done += self.stage_elapsed
        return min(1.0, done / total)

    def stage_progress(self) -> float:
        dur = self.current_duration()
        if dur <= 0:
            return 1.0
        return min(1.0, self.stage_elapsed / dur)

    def update(self, dt: float) -> Optional[Stage]:
        """
        Advance the timeline. Returns the new Stage if a transition occurred,
        otherwise None.
        """
        if self.paused or self.finished:
            return None

        self.stage_elapsed += dt * self.speed
        self.total_elapsed += dt * self.speed

        if self.stage_elapsed >= self.current_duration() + self.pause_between:
            return self.next_stage()
        return None

    def next_stage(self) -> Optional[Stage]:
        if self.stage_index >= len(STAGE_ORDER) - 1:
            self.stage = Stage.COMPLETE
            self.finished = True
            self.paused = True
            return Stage.COMPLETE
        self.stage_index += 1
        self.stage = STAGE_ORDER[self.stage_index]
        self.stage_elapsed = 0.0
        self._stage_start = time.perf_counter()
        if self.stage == Stage.COMPLETE:
            self.finished = True
            self.paused = True
        return self.stage

    def previous_stage(self) -> Optional[Stage]:
        if self.stage_index <= 0:
            return None
        self.stage_index -= 1
        self.stage = STAGE_ORDER[self.stage_index]
        self.stage_elapsed = 0.0
        self.finished = False
        return self.stage

    def jump_to_stage(self, stage: Stage) -> None:
        if stage not in STAGE_ORDER:
            return
        self.stage_index = STAGE_ORDER.index(stage)
        self.stage = stage
        self.stage_elapsed = 0.0
        self.finished = stage == Stage.COMPLETE
        self.paused = False

    def stage_name(self) -> str:
        return STAGE_NAMES.get(self.stage, self.stage.name)

    def to_dict(self) -> dict:
        return {
            "stage": self.stage.name,
            "stage_name": self.stage_name(),
            "stage_index": self.stage_index,
            "stage_elapsed": self.stage_elapsed,
            "total_elapsed": self.total_elapsed,
            "remaining": self.remaining(),
            "progress": self.progress(),
            "stage_progress": self.stage_progress(),
            "speed": self.speed,
            "paused": self.paused,
            "finished": self.finished,
        }
