"""
PresentationManager – orchestrates the full automated demonstration.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pygame

from presentation.caption_manager import CaptionManager
from presentation.demo_controller import DemoController, DemoEvent
from presentation.replay_manager import ReplayManager
from presentation.scenario_player import ScenarioId, ScenarioPlayer
from presentation.timeline_manager import Stage, TimelineManager


class PresentationManager:
    """
    Top-level presentation controller.
    Call start() then update(dt) / draw(surface) every frame.
    Consume get_pending_actions() to drive the simulation.
    """

    def __init__(
        self,
        caption_duration: float = 3.0,
        playback_speed: float = 1.0,
        auto_replay: bool = True,
    ) -> None:
        self.timeline = TimelineManager()
        self.timeline.set_speed(playback_speed)
        self.captions = CaptionManager()
        self.scenarios = ScenarioPlayer()
        self.demo = DemoController(self.scenarios)
        self.replay = ReplayManager()

        self.auto_replay = auto_replay
        self._running = False
        self._highlights: Dict[str, bool] = {
            "robot": False,
            "landmark": False,
            "path": False,
            "decision": False,
            "trust": False,
            "confidence": False,
            "analytics": False,
        }

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------

    def start(self, scenario: Optional[ScenarioId] = None) -> None:
        if scenario is not None:
            self.scenarios.select(scenario)
        self.timeline.start()
        self.captions.set_stage(Stage.START)
        self.demo.on_stage(Stage.START)
        self._running = True
        self._set_highlights(robot=True)

    def pause(self) -> None:
        self.timeline.pause()
        self.replay.pause()

    def resume(self) -> None:
        self.timeline.resume()
        self.replay.resume()

    def stop(self) -> None:
        self.timeline.stop()
        self.replay.stop()
        self._running = False
        self._clear_highlights()

    def restart(self) -> None:
        self.replay.stop()
        self.start()

    def next_stage(self) -> None:
        stage = self.timeline.next_stage()
        if stage:
            self._on_stage_change(stage)

    def previous_stage(self) -> None:
        stage = self.timeline.previous_stage()
        if stage:
            self._on_stage_change(stage)

    def jump_to_stage(self, stage: Stage) -> None:
        self.timeline.jump_to_stage(stage)
        self._on_stage_change(stage)

    def set_speed(self, speed: float) -> None:
        self.timeline.set_speed(speed)
        self.replay.set_speed(speed)

    def select_scenario(self, scenario_id: ScenarioId) -> None:
        self.scenarios.select(scenario_id)

    # ------------------------------------------------------------------
    # Frame loop
    # ------------------------------------------------------------------

    def update(self, dt: float) -> None:
        if not self._running:
            return

        new_stage = self.timeline.update(dt)
        if new_stage is not None:
            self._on_stage_change(new_stage)

        self.captions.update(dt)

        # Replay segment
        if self.replay.playing:
            finished = self.replay.update(dt)
            if finished and self.timeline.stage == Stage.REPLAY_SCENARIO:
                self.next_stage()

    def draw(
        self,
        surface: pygame.Surface,
        caption_rect: Optional[pygame.Rect] = None,
    ) -> None:
        self.captions.draw(surface, caption_rect)

    def get_pending_actions(self) -> Dict[str, Any]:
        return self.demo.consume_pending()

    # ------------------------------------------------------------------
    # Status / highlights
    # ------------------------------------------------------------------

    def get_status(self) -> dict:
        return {
            "running": self._running,
            "timeline": self.timeline.to_dict(),
            "scenario": self.scenarios.to_dict(),
            "replay": self.replay.to_dict(),
            "highlights": dict(self._highlights),
            "caption": self.captions.state.text,
        }

    def get_highlights(self) -> Dict[str, bool]:
        return dict(self._highlights)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _on_stage_change(self, stage: Stage) -> None:
        self.captions.set_stage(stage)
        self.demo.on_stage(stage)
        self._update_highlights_for_stage(stage)

        if stage == Stage.REPLAY_SCENARIO:
            self.replay.start_before_replay()
        elif stage == Stage.IMPROVED_RECOVERY:
            self.replay.start_after_replay()
        elif stage == Stage.COMPLETE:
            self._running = False

    def _update_highlights_for_stage(self, stage: Stage) -> None:
        self._clear_highlights()
        mapping = {
            Stage.NAVIGATION: {"robot": True},
            Stage.INJECT_DRIFT: {"robot": True, "confidence": True},
            Stage.CONFIDENCE_DROP: {"confidence": True},
            Stage.RECOVERY_TRIGGER: {"confidence": True, "robot": True},
            Stage.SEARCH_LANDMARKS: {"landmark": True},
            Stage.RANK_LANDMARKS: {"landmark": True, "trust": True},
            Stage.DECISION_EXPLANATION: {"decision": True, "landmark": True},
            Stage.RECOVERY_MOVEMENT: {"robot": True, "path": True, "landmark": True},
            Stage.RECOVERY_SUCCESS: {"robot": True, "landmark": True},
            Stage.LEARNING_UPDATE: {"trust": True, "analytics": True},
            Stage.REPLAY_SCENARIO: {"robot": True},
            Stage.IMPROVED_RECOVERY: {"robot": True, "path": True, "landmark": True},
        }
        flags = mapping.get(stage, {})
        self._set_highlights(**flags)

    def _set_highlights(self, **kwargs) -> None:
        for k, v in kwargs.items():
            if k in self._highlights:
                self._highlights[k] = bool(v)

    def _clear_highlights(self) -> None:
        for k in self._highlights:
            self._highlights[k] = False

    def to_dict(self) -> dict:
        return self.get_status()
