"""
Trend arrow indicator for landmark reliability changes.
"""

from __future__ import annotations

from typing import Tuple

import pygame


Color = Tuple[int, int, int]


class TrendIndicator:
    """Draws an up / flat / down arrow with optional label."""

    COLORS = {
        "improving": (46, 204, 113),
        "rapid_improvement": (27, 140, 70),
        "stable": (241, 196, 15),
        "declining": (243, 156, 18),
        "rapid_decline": (231, 76, 60),
        "degrading": (231, 76, 60),
    }

    def __init__(
        self,
        rect: pygame.Rect,
        trend: str = "stable",
        show_label: bool = False,
    ) -> None:
        self.rect = rect
        self.trend = trend
        self.show_label = show_label
        self._font = pygame.font.SysFont("Segoe UI", 11)

    def set_trend(self, trend: str) -> None:
        self.trend = trend

    def draw(self, surface: pygame.Surface) -> None:
        color = self.COLORS.get(self.trend, (180, 180, 180))
        cx, cy = self.rect.centerx, self.rect.centery
        s = min(self.rect.width, self.rect.height) // 2 - 1

        t = self.trend.lower()
        if t in ("improving", "rapid_improvement"):
            pts = [(cx, cy - s), (cx - s, cy + s), (cx + s, cy + s)]
            pygame.draw.polygon(surface, color, pts)
        elif t in ("declining", "rapid_decline", "degrading"):
            pts = [(cx, cy + s), (cx - s, cy - s), (cx + s, cy - s)]
            pygame.draw.polygon(surface, color, pts)
        else:
            pygame.draw.line(surface, color, (cx - s, cy), (cx + s, cy), 2)

        if self.show_label:
            label = self.trend.replace("_", " ")[:8]
            txt = self._font.render(label, True, color)
            surface.blit(txt, (self.rect.right + 4, cy - txt.get_height() // 2))
