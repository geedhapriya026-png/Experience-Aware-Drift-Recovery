"""
Single landmark card widget showing reliability, trust and trend.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import pygame

from ui.trend_indicator import TrendIndicator
from ui.trust_bar import TrustBar, trust_color, trust_label


class LandmarkCard:
    """Compact card for one landmark inside the trust panel."""

    HEIGHT = 72

    def __init__(self, rect: pygame.Rect, data: Optional[Dict[str, Any]] = None) -> None:
        self.rect = rect
        self.data = data or {}
        self.highlighted = False
        self.selected = False
        self._pulse = 0.0
        self._last_update = 0.0

        self._font_name = pygame.font.SysFont("Segoe UI", 13, bold=True)
        self._font = pygame.font.SysFont("Segoe UI", 11)
        self._font_small = pygame.font.SysFont("Segoe UI", 10)

        bar_rect = pygame.Rect(rect.x + 10, rect.y + 28, rect.width - 50, 12)
        self.trust_bar = TrustBar(bar_rect, float(self.data.get("reliability", 0.5)))
        trend_rect = pygame.Rect(rect.right - 28, rect.y + 26, 16, 16)
        self.trend = TrendIndicator(trend_rect, str(self.data.get("trend", "stable")))

    def set_data(self, data: Dict[str, Any]) -> None:
        old_rel = float(self.data.get("reliability", 0.5))
        self.data = data
        new_rel = float(data.get("reliability", 0.5))
        self.trust_bar.set_value(new_rel)
        self.trend.set_trend(str(data.get("trend", "stable")))
        if abs(new_rel - old_rel) > 0.001:
            self._last_update = time.perf_counter()
            self.highlighted = True

    def set_rect(self, rect: pygame.Rect) -> None:
        self.rect = rect
        self.trust_bar.rect = pygame.Rect(rect.x + 10, rect.y + 28, rect.width - 50, 12)
        self.trend.rect = pygame.Rect(rect.right - 28, rect.y + 26, 16, 16)

    def update(self, dt: float = 0.016) -> None:
        self.trust_bar.update(dt)
        if self.highlighted:
            age = time.perf_counter() - self._last_update
            self._pulse = max(0.0, 1.0 - age / 1.5)
            if age > 1.5:
                self.highlighted = False
                self._pulse = 0.0

    def draw(self, surface: pygame.Surface) -> None:
        bg = (36, 40, 50) if not self.selected else (40, 55, 80)
        if self.highlighted and self._pulse > 0:
            # Soft glow
            glow = pygame.Surface((self.rect.width, self.rect.height), pygame.SRCALPHA)
            alpha = int(60 * self._pulse)
            pygame.draw.rect(glow, (255, 255, 120, alpha), glow.get_rect(), border_radius=8)
            surface.blit(glow, self.rect.topleft)

        pygame.draw.rect(surface, bg, self.rect, border_radius=8)
        border = (100, 140, 200) if self.selected else (55, 62, 75)
        pygame.draw.rect(surface, border, self.rect, 1, border_radius=8)

        name = str(self.data.get("name", "Unknown"))[:18]
        category = str(self.data.get("category", ""))[:12]
        rel = float(self.data.get("reliability", 0.5))
        success = float(self.data.get("success_rate", 0.0))
        attempts = int(self.data.get("recovery_attempts", 0))
        avg_time = float(self.data.get("avg_recovery_time", 0.0))
        rank = int(self.data.get("rank", 0))

        # Rank badge
        if rank > 0:
            badge = self._font_small.render(f"#{rank}", True, (200, 210, 220))
            surface.blit(badge, (self.rect.x + 8, self.rect.y + 6))

        # Name
        name_surf = self._font_name.render(name, True, (230, 234, 242))
        surface.blit(name_surf, (self.rect.x + (28 if rank else 10), self.rect.y + 5))

        # Category
        cat_surf = self._font_small.render(category, True, (140, 150, 165))
        surface.blit(cat_surf, (self.rect.right - cat_surf.get_width() - 8, self.rect.y + 6))

        # Trust bar
        self.trust_bar.draw(surface)
        self.trend.draw(surface)

        # Stats row
        trust = trust_label(rel)
        stats = f"{trust}  |  Succ {success * 100:.0f}%  |  n={attempts}"
        if avg_time > 0:
            stats += f"  |  {avg_time:.1f}s"
        stats_surf = self._font_small.render(stats, True, trust_color(rel))
        surface.blit(stats_surf, (self.rect.x + 10, self.rect.y + 46))
