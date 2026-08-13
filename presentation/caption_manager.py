"""
Caption manager – time-synchronised animated presentation captions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pygame

from presentation.timeline_manager import Stage


# Default captions keyed by stage
DEFAULT_CAPTIONS: Dict[Stage, str] = {
    Stage.START: "Starting Experience-Aware Drift Recovery demonstration.",
    Stage.NAVIGATION: "Robot is navigating normally through the indoor environment.",
    Stage.INJECT_DRIFT: "Wheel slip has introduced localization drift.",
    Stage.CONFIDENCE_DROP: "Localization confidence is decreasing.",
    Stage.RECOVERY_TRIGGER: "Recovery mode activated — confidence below threshold.",
    Stage.SEARCH_LANDMARKS: "Searching nearby landmarks for re-localization…",
    Stage.RANK_LANDMARKS: "Ranking landmarks by reliability, distance and success rate.",
    Stage.DECISION_EXPLANATION: "Landmark selected based on historical reliability.",
    Stage.RECOVERY_MOVEMENT: "Navigating to the selected recovery landmark…",
    Stage.RECOVERY_SUCCESS: "Recovery completed successfully. Pose re-aligned.",
    Stage.LEARNING_UPDATE: "Learning landmark reliability from this recovery experience.",
    Stage.REPLAY_SCENARIO: "Replaying the same scenario after learning…",
    Stage.IMPROVED_RECOVERY: "Robot recovers faster due to accumulated experience.",
    Stage.COMPLETE: "Presentation complete. The robot has demonstrated experience-aware recovery.",
}


@dataclass
class CaptionState:
    text: str = ""
    alpha: float = 0.0
    target_alpha: float = 0.0
    lines: List[str] = field(default_factory=list)


class CaptionManager:
    """Fades captions in/out and renders them as an overlay."""

    def __init__(
        self,
        captions: Optional[Dict[Stage, str]] = None,
        fade_speed: float = 2.5,
        font_size: int = 20,
    ) -> None:
        self.captions = captions or dict(DEFAULT_CAPTIONS)
        self.fade_speed = fade_speed
        self.state = CaptionState()
        self._font = None
        self._font_size = font_size
        self.visible = True

    def _ensure_font(self) -> pygame.font.Font:
        if self._font is None:
            self._font = pygame.font.SysFont("Segoe UI", self._font_size, bold=True)
        return self._font

    def set_caption(self, text: str) -> None:
        self.state.text = text
        self.state.lines = self._wrap(text, 70)
        self.state.target_alpha = 255.0

    def set_stage(self, stage: Stage) -> None:
        text = self.captions.get(stage, "")
        if text:
            self.set_caption(text)

    def hide(self) -> None:
        self.state.target_alpha = 0.0

    def update(self, dt: float) -> None:
        diff = self.state.target_alpha - self.state.alpha
        step = self.fade_speed * 255.0 * dt
        if abs(diff) <= step:
            self.state.alpha = self.state.target_alpha
        else:
            self.state.alpha += step if diff > 0 else -step

    def draw(
        self,
        surface: pygame.Surface,
        rect: Optional[pygame.Rect] = None,
    ) -> None:
        if not self.visible or self.state.alpha < 1:
            return
        font = self._ensure_font()
        alpha = int(max(0, min(255, self.state.alpha)))

        lines = self.state.lines or [self.state.text]
        line_surfs = [font.render(ln, True, (230, 234, 242)) for ln in lines]
        total_h = sum(s.get_height() for s in line_surfs) + 8 * (len(line_surfs) - 1)
        max_w = max((s.get_width() for s in line_surfs), default=100)

        pad = 16
        box_w = max_w + pad * 2
        box_h = total_h + pad * 2

        if rect is None:
            bx = (surface.get_width() - box_w) // 2
            by = surface.get_height() - box_h - 50
        else:
            bx = rect.centerx - box_w // 2
            by = rect.bottom - box_h - 20

        box = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
        pygame.draw.rect(box, (20, 24, 32, min(200, alpha)), box.get_rect(), border_radius=10)
        pygame.draw.rect(box, (56, 132, 255, alpha), box.get_rect(), 1, border_radius=10)

        y = pad
        for s in line_surfs:
            s.set_alpha(alpha)
            box.blit(s, ((box_w - s.get_width()) // 2, y))
            y += s.get_height() + 8

        surface.blit(box, (bx, by))

    @staticmethod
    def _wrap(text: str, width: int) -> List[str]:
        words = text.split()
        lines: List[str] = []
        current = ""
        for w in words:
            trial = f"{current} {w}".strip()
            if len(trial) <= width:
                current = trial
            else:
                if current:
                    lines.append(current)
                current = w
        if current:
            lines.append(current)
        return lines or [text]
