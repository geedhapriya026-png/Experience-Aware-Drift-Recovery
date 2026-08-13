"""
Visualization helpers for confidence bars, gauges, trend arrows and history graphs.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import pygame


class ConfidenceVisualizer:
    """Renders confidence UI elements for the robotics dashboard."""

    LEVEL_COLORS = {
        "Excellent": (46, 204, 113),
        "Good": (39, 174, 96),
        "Moderate": (241, 196, 15),
        "Poor": (243, 156, 18),
        "Critical": (231, 76, 60),
    }

    def __init__(self) -> None:
        self.bg_color = (32, 36, 44)
        self.border_color = (70, 78, 92)
        self.text_color = (230, 234, 242)
        self.track_color = (45, 52, 65)
        self._display_confidence: float = 100.0  # for smooth animation

    def _lerp(self, a: float, b: float, t: float) -> float:
        return a + (b - a) * max(0.0, min(1.0, t))

    def _color_for_value(self, value: float) -> Tuple[int, int, int]:
        if value >= 90:
            return self.LEVEL_COLORS["Excellent"]
        if value >= 70:
            return self.LEVEL_COLORS["Good"]
        if value >= 50:
            return self.LEVEL_COLORS["Moderate"]
        if value >= 30:
            return self.LEVEL_COLORS["Poor"]
        return self.LEVEL_COLORS["Critical"]

    def draw_confidence_bar(
        self,
        surface: pygame.Surface,
        value: float,
        rect: pygame.Rect,
        animate: bool = True,
    ) -> None:
        """Professional rounded confidence bar with smooth fill."""
        if animate:
            self._display_confidence = self._lerp(self._display_confidence, value, 0.15)
        else:
            self._display_confidence = value

        # Track
        pygame.draw.rect(surface, self.track_color, rect, border_radius=8)
        pygame.draw.rect(surface, self.border_color, rect, 1, border_radius=8)

        fill_w = int(rect.width * max(0.0, min(1.0, self._display_confidence / 100.0)))
        if fill_w > 2:
            fill_rect = pygame.Rect(rect.x, rect.y, fill_w, rect.height)
            color = self._color_for_value(self._display_confidence)
            pygame.draw.rect(surface, color, fill_rect, border_radius=8)

        # Percentage text
        font = pygame.font.SysFont("Segoe UI", 14, bold=True)
        label = f"{self._display_confidence:.0f}%"
        text = font.render(label, True, self.text_color)
        surface.blit(
            text,
            (
                rect.centerx - text.get_width() // 2,
                rect.centery - text.get_height() // 2,
            ),
        )

    def draw_gauge(
        self,
        surface: pygame.Surface,
        value: float,
        center: Tuple[int, int],
        radius: int = 48,
    ) -> None:
        """Semi-circular confidence gauge."""
        cx, cy = center
        # Background arc
        rect = pygame.Rect(cx - radius, cy - radius, radius * 2, radius * 2)
        pygame.draw.arc(surface, self.track_color, rect, math.pi, 2 * math.pi, 8)

        # Value arc
        angle = math.pi + (value / 100.0) * math.pi
        color = self._color_for_value(value)
        pygame.draw.arc(surface, color, rect, math.pi, angle, 8)

        # Needle
        needle_len = radius - 6
        nx = cx + needle_len * math.cos(angle)
        ny = cy + needle_len * math.sin(angle)
        pygame.draw.line(surface, self.text_color, (cx, cy), (int(nx), int(ny)), 2)
        pygame.draw.circle(surface, color, (cx, cy), 5)

        font = pygame.font.SysFont("Segoe UI", 13, bold=True)
        text = font.render(f"{value:.0f}%", True, self.text_color)
        surface.blit(text, (cx - text.get_width() // 2, cy + 8))

    def draw_trend_arrow(
        self,
        surface: pygame.Surface,
        trend: str,
        pos: Tuple[int, int],
        size: int = 16,
    ) -> None:
        """Draw an up / down / flat arrow indicating confidence trend."""
        x, y = pos
        if trend == "improving":
            color = (46, 204, 113)
            points = [(x, y + size // 2), (x + size // 2, y - size // 2), (x + size, y + size // 2)]
        elif trend in ("degrading", "rapid_failure"):
            color = (231, 76, 60)
            points = [(x, y - size // 2), (x + size // 2, y + size // 2), (x + size, y - size // 2)]
        else:
            color = (241, 196, 15)
            points = [(x, y), (x + size, y), (x + size // 2, y)]
            pygame.draw.line(surface, color, (x, y), (x + size, y), 3)
            return
        pygame.draw.polygon(surface, color, points)

    def draw_history_graph(
        self,
        surface: pygame.Surface,
        values: List[float],
        rect: pygame.Rect,
        thresholds: Optional[Tuple[float, float]] = None,
    ) -> None:
        """Simple line graph of recent confidence values."""
        pygame.draw.rect(surface, self.bg_color, rect, border_radius=6)
        pygame.draw.rect(surface, self.border_color, rect, 1, border_radius=6)

        if len(values) < 2:
            return

        # Threshold lines
        if thresholds:
            for thr, col in ((thresholds[0], (243, 156, 18)), (thresholds[1], (231, 76, 60))):
                y = rect.bottom - int((thr / 100.0) * rect.height)
                pygame.draw.line(surface, col, (rect.x + 2, y), (rect.right - 2, y), 1)

        n = len(values)
        points = []
        for i, v in enumerate(values):
            px = rect.x + int(i / (n - 1) * (rect.width - 4)) + 2
            py = rect.bottom - int(max(0.0, min(100.0, v)) / 100.0 * (rect.height - 4)) - 2
            points.append((px, py))

        if len(points) >= 2:
            color = self._color_for_value(values[-1])
            pygame.draw.lines(surface, color, False, points, 2)

    def draw_status_panel(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        confidence: float,
        level: str,
        trend: str,
        drift: float,
        error: float,
        covariance: float,
        recovery_required: bool,
        font: Optional[pygame.font.Font] = None,
    ) -> None:
        """Compact status panel with key metrics."""
        if font is None:
            font = pygame.font.SysFont("Segoe UI", 13)

        pygame.draw.rect(surface, self.bg_color, rect, border_radius=8)
        pygame.draw.rect(surface, self.border_color, rect, 1, border_radius=8)

        level_color = self.LEVEL_COLORS.get(level, self.text_color)
        lines = [
            (f"Confidence  {confidence:.1f}%", level_color),
            (f"Level       {level}", level_color),
            (f"Trend       {trend}", self.text_color),
            (f"Drift       {drift:.1f} px", self.text_color),
            (f"Pos Error   {error:.1f} px", self.text_color),
            (f"Covariance  {covariance:.0f}", self.text_color),
            (
                f"Recovery    {'REQUESTED' if recovery_required else 'OK'}",
                (231, 76, 60) if recovery_required else (46, 204, 113),
            ),
        ]

        y = rect.y + 8
        for text, color in lines:
            surf = font.render(text, True, color)
            surface.blit(surf, (rect.x + 10, y))
            y += 20

    def draw_recovery_indicator(
        self,
        surface: pygame.Surface,
        active: bool,
        pos: Tuple[int, int],
        font: Optional[pygame.font.Font] = None,
    ) -> None:
        """Flashing recovery-requested badge."""
        if not active:
            return
        if font is None:
            font = pygame.font.SysFont("Segoe UI", 14, bold=True)
        label = "RECOVERY REQUESTED"
        text = font.render(label, True, (255, 255, 255))
        pad = 8
        rect = pygame.Rect(
            pos[0], pos[1],
            text.get_width() + pad * 2,
            text.get_height() + pad,
        )
        pygame.draw.rect(surface, (180, 40, 40), rect, border_radius=6)
        pygame.draw.rect(surface, (255, 100, 100), rect, 1, border_radius=6)
        surface.blit(text, (pos[0] + pad, pos[1] + pad // 2))
