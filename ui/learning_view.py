"""
Learning statistics view for the landmark trust panel.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pygame


class LearningView:
    """Displays learning engine summary metrics."""

    def __init__(self, rect: pygame.Rect) -> None:
        self.rect = rect
        self.data: Dict[str, Any] = {}
        self._font_title = pygame.font.SysFont("Segoe UI", 13, bold=True)
        self._font = pygame.font.SysFont("Segoe UI", 12)
        self._font_small = pygame.font.SysFont("Segoe UI", 11)

    def set_rect(self, rect: pygame.Rect) -> None:
        self.rect = rect

    def update_data(self, data: Optional[Dict[str, Any]] = None) -> None:
        if data:
            self.data = data

    def draw(self, surface: pygame.Surface) -> None:
        pygame.draw.rect(surface, (32, 36, 44), self.rect, border_radius=8)
        pygame.draw.rect(surface, (55, 62, 75), self.rect, 1, border_radius=8)

        title = self._font_title.render("LEARNING VIEW", True, (56, 132, 255))
        surface.blit(title, (self.rect.x + 10, self.rect.y + 8))

        d = self.data
        lines = [
            ("Steps", str(d.get("total_steps", 0))),
            ("Avg Reward", f"{d.get('average_reward', 0):.3f}"),
            ("Best", self._name(d.get("best_landmark"))),
            ("Worst", self._name(d.get("worst_landmark"))),
            ("Improved", self._name(d.get("most_improved"))),
            ("Most Failed", self._name(d.get("most_failed"))),
        ]

        y = self.rect.y + 30
        for label, value in lines:
            ls = self._font_small.render(label, True, (140, 150, 165))
            vs = self._font.render(str(value)[:16], True, (220, 230, 240))
            surface.blit(ls, (self.rect.x + 10, y))
            surface.blit(vs, (self.rect.right - vs.get_width() - 10, y))
            y += 18

    @staticmethod
    def _name(entry) -> str:
        if entry is None:
            return "—"
        if isinstance(entry, dict):
            return str(entry.get("name", entry.get("id", "—")))[:14]
        return str(entry)[:14]
