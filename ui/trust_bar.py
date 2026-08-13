"""
Animated trust / reliability progress bar with colour coding.
"""

from __future__ import annotations

from typing import Tuple

import pygame


Color = Tuple[int, int, int]


def trust_color(score: float) -> Color:
    """Return colour for a reliability score in [0, 1]."""
    if score >= 0.90:
        return (27, 140, 70)      # Dark green – Highly Trusted
    if score >= 0.70:
        return (46, 204, 113)     # Green – Trusted
    if score >= 0.50:
        return (241, 196, 15)     # Yellow – Moderate
    if score >= 0.30:
        return (243, 156, 18)     # Orange – Low Trust
    return (231, 76, 60)          # Red – Avoid


def trust_label(score: float) -> str:
    if score >= 0.90:
        return "Highly Trusted"
    if score >= 0.70:
        return "Trusted"
    if score >= 0.50:
        return "Moderate"
    if score >= 0.30:
        return "Low Trust"
    return "Avoid"


class TrustBar:
    """Smooth animated bar representing landmark reliability (0–1)."""

    def __init__(
        self,
        rect: pygame.Rect,
        value: float = 0.5,
        show_text: bool = True,
    ) -> None:
        self.rect = rect
        self.target = max(0.0, min(1.0, value))
        self.display = self.target
        self.show_text = show_text
        self._font = pygame.font.SysFont("Segoe UI", 11, bold=True)
        self.track_color = (45, 52, 65)
        self.border_color = (70, 78, 92)

    def set_value(self, value: float) -> None:
        self.target = max(0.0, min(1.0, value))

    def update(self, dt: float = 0.016) -> None:
        self.display += (self.target - self.display) * min(1.0, 10.0 * dt)

    def draw(self, surface: pygame.Surface) -> None:
        pygame.draw.rect(surface, self.track_color, self.rect, border_radius=5)
        fill_w = int(self.rect.width * self.display)
        if fill_w > 2:
            fill = pygame.Rect(self.rect.x, self.rect.y, fill_w, self.rect.height)
            pygame.draw.rect(surface, trust_color(self.display), fill, border_radius=5)
        pygame.draw.rect(surface, self.border_color, self.rect, 1, border_radius=5)
        if self.show_text:
            txt = self._font.render(f"{self.display:.2f}", True, (230, 234, 242))
            surface.blit(
                txt,
                (self.rect.centerx - txt.get_width() // 2,
                 self.rect.centery - txt.get_height() // 2),
            )
