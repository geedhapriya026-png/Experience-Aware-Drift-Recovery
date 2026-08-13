"""
Finite-state machine controlling the recovery lifecycle.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import Callable, Dict, List, Optional, Set


class RecoveryState(Enum):
    IDLE = auto()
    RECOVERY_REQUESTED = auto()
    SEARCHING = auto()
    RANKING = auto()
    PLANNING = auto()
    MOVING = auto()
    MATCHING = auto()
    RE_LOCALIZING = auto()
    RECOVERED = auto()
    FAILED = auto()
    CANCELLED = auto()
    PAUSED = auto()


# Valid transitions
_TRANSITIONS: Dict[RecoveryState, Set[RecoveryState]] = {
    RecoveryState.IDLE: {RecoveryState.RECOVERY_REQUESTED},
    RecoveryState.RECOVERY_REQUESTED: {
        RecoveryState.SEARCHING,
        RecoveryState.CANCELLED,
    },
    RecoveryState.SEARCHING: {
        RecoveryState.RANKING,
        RecoveryState.FAILED,
        RecoveryState.CANCELLED,
    },
    RecoveryState.RANKING: {
        RecoveryState.PLANNING,
        RecoveryState.FAILED,
        RecoveryState.CANCELLED,
    },
    RecoveryState.PLANNING: {
        RecoveryState.MOVING,
        RecoveryState.FAILED,
        RecoveryState.CANCELLED,
    },
    RecoveryState.MOVING: {
        RecoveryState.MATCHING,
        RecoveryState.PAUSED,
        RecoveryState.FAILED,
        RecoveryState.CANCELLED,
    },
    RecoveryState.MATCHING: {
        RecoveryState.RE_LOCALIZING,
        RecoveryState.FAILED,
        RecoveryState.CANCELLED,
    },
    RecoveryState.RE_LOCALIZING: {
        RecoveryState.RECOVERED,
        RecoveryState.FAILED,
        RecoveryState.CANCELLED,
    },
    RecoveryState.RECOVERED: {RecoveryState.IDLE},
    RecoveryState.FAILED: {
        RecoveryState.SEARCHING,  # try next candidate
        RecoveryState.IDLE,
        RecoveryState.CANCELLED,
    },
    RecoveryState.CANCELLED: {RecoveryState.IDLE},
    RecoveryState.PAUSED: {
        RecoveryState.MOVING,
        RecoveryState.CANCELLED,
    },
}


class RecoveryStateMachine:
    """Enforces valid recovery state transitions and notifies listeners."""

    def __init__(self) -> None:
        self.state = RecoveryState.IDLE
        self._listeners: List[Callable[[RecoveryState, RecoveryState], None]] = []
        self._history: List[RecoveryState] = [RecoveryState.IDLE]

    def add_listener(self, callback: Callable[[RecoveryState, RecoveryState], None]) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[RecoveryState, RecoveryState], None]) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def can_transition(self, target: RecoveryState) -> bool:
        return target in _TRANSITIONS.get(self.state, set())

    def transition(self, target: RecoveryState) -> bool:
        if not self.can_transition(target):
            return False
        previous = self.state
        self.state = target
        self._history.append(target)
        for cb in self._listeners:
            try:
                cb(previous, target)
            except Exception:
                pass
        return True

    def force(self, target: RecoveryState) -> None:
        """Force a state change (used for emergency cancel / reset)."""
        previous = self.state
        self.state = target
        self._history.append(target)
        for cb in self._listeners:
            try:
                cb(previous, target)
            except Exception:
                pass

    def reset(self) -> None:
        self.force(RecoveryState.IDLE)
        self._history = [RecoveryState.IDLE]

    @property
    def is_active(self) -> bool:
        return self.state not in (
            RecoveryState.IDLE,
            RecoveryState.RECOVERED,
            RecoveryState.FAILED,
            RecoveryState.CANCELLED,
        )

    @property
    def is_terminal(self) -> bool:
        return self.state in (
            RecoveryState.RECOVERED,
            RecoveryState.FAILED,
            RecoveryState.CANCELLED,
        )

    def to_dict(self) -> dict:
        return {
            "state": self.state.name,
            "is_active": self.is_active,
            "history": [s.name for s in self._history[-20:]],
        }
