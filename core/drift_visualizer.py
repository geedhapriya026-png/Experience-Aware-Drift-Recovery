"""
Visual helpers for rendering drift magnitude, error vectors,
uncertainty ellipses and drift-level indicators.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, TYPE_CHECKING

import pygame

from core.camera import Camera
from core.error_accumulator import ErrorAccumulator
from core.uncertainty import PoseUncertainty

if TYPE_CHECKING:
    from core.drift_generator import DriftLevel


class DriftVisualizer:
    """
    Draws true-vs-estimated error vectors, drift trails,
    uncertainty ellipses and colour-coded drift level indicators.
    Designed for 60 FPS use.
    """

    LEVEL_COLORS = {
        "GREEN": (46, 204, 113),
        "YELLOW": (241, 196, 15),
        "ORANGE": (243, 156, 18),
        "RED": (231, 76, 60),
    }

    def __init__(self) -> None:
        self.error_color = (231, 76, 60)
        self.est_trail_color = (46, 204, 113)
        self.true_trail_color = (56, 132, 255)
        self.ellipse_color = (243, 156, 18)
        self.text_color = (220, 230, 240)
        self.arrow_color = (255, 120, 80)

    def draw_error_vector(
        self,
        surface: pygame.Surface,
        camera: Camera,
        true_x: float,
        true_y: float,
        est_x: float,
        est_y: float,
        offset: Tuple[int, int] = (0, 0),
    ) -> None:
        """Draw a line + arrow from true pose to estimated pose."""
        ox, oy = offset
        sx1, sy1 = camera.world_to_screen(true_x, true_y)
        sx2, sy2 = camera.world_to_screen(est_x, est_y)
        sx1 += ox
        sy1 += oy
        sx2 += ox
        sy2 += oy

        pygame.draw.line(surface, self.error_color, (sx1, sy1), (sx2, sy2), 2)
        pygame.draw.circle(surface, self.error_color, (sx2, sy2), 5, 1)

        # Arrow head
        angle = math.atan2(sy2 - sy1, sx2 - sx1)
        size = 9
        p1 = (
            sx2 - size * math.cos(angle - 0.4),
            sy2 - size * math.sin(angle - 0.4),
        )
        p2 = (
            sx2 - size * math.cos(angle + 0.4),
            sy2 - size * math.sin(angle + 0.4),
        )
        pygame.draw.polygon(surface, self.arrow_color, [(sx2, sy2), p1, p2])

    def draw_uncertainty_ellipse(
        self,
        surface: pygame.Surface,
        camera: Camera,
        x: float,
        y: float,
        uncertainty: PoseUncertainty,
        scale: float = 2.0,
        offset: Tuple[int, int] = (0, 0),
    ) -> None:
        """Draw the 2-D position uncertainty ellipse around the estimated pose."""
        major, minor, angle = uncertainty.ellipse_axes(scale=scale)
        if major < 1.0 and minor < 1.0:
            return

        ox, oy = offset
        sx, sy = camera.world_to_screen(x, y)
        sx += ox
        sy += oy

        w = max(4, int(major * 2 * camera.zoom))
        h = max(4, int(minor * 2 * camera.zoom))
        if w < 3 or h < 3:
            return

        ellipse_surf = pygame.Surface((w + 4, h + 4), pygame.SRCALPHA)
        pygame.draw.ellipse(ellipse_surf, (*self.ellipse_color, 90), (2, 2, w, h), 0)
        pygame.draw.ellipse(ellipse_surf, (*self.ellipse_color, 200), (2, 2, w, h), 1)

        rotated = pygame.transform.rotate(ellipse_surf, -math.degrees(angle))
        rect = rotated.get_rect(center=(sx, sy))
        surface.blit(rotated, rect)

    def draw_error_hud(
        self,
        surface: pygame.Surface,
        accumulator: ErrorAccumulator,
        rect: pygame.Rect,
        font: Optional[pygame.font.Font] = None,
    ) -> None:
        """Draw a compact textual HUD of current drift statistics."""
        if font is None:
            font = pygame.font.SysFont("Segoe UI", 13)

        stats = accumulator.statistics(window=120)
        lines = [
            f"Pos Error : {stats['mean_position_error']:.1f} px",
            f"Peak Pos  : {stats['peak_position_error']:.1f} px",
            f"Head Error: {math.degrees(stats['mean_heading_error']):.2f}°",
            f"Peak Head : {math.degrees(stats['peak_heading_error']):.2f}°",
            f"Samples   : {stats['sample_count']}",
        ]

        y = rect.y + 6
        for line in lines:
            text = font.render(line, True, self.text_color)
            surface.blit(text, (rect.x + 8, y))
            y += 18

    def draw_severity_bar(
        self,
        surface: pygame.Surface,
        severity: float,
        rect: pygame.Rect,
        max_severity: float = 3.0,
    ) -> None:
        """Horizontal bar indicating current overall drift severity."""
        pygame.draw.rect(surface, (40, 45, 55), rect, border_radius=4)
        fill_w = int(rect.width * min(1.0, severity / max_severity))
        if fill_w > 0:
            color = (
                min(255, int(80 + 60 * severity)),
                max(40, int(200 - 50 * severity)),
                50,
            )
            fill_rect = pygame.Rect(rect.x, rect.y, fill_w, rect.height)
            pygame.draw.rect(surface, color, fill_rect, border_radius=4)
        pygame.draw.rect(surface, (90, 100, 120), rect, 1, border_radius=4)

    def draw_drift_level(
        self,
        surface: pygame.Surface,
        level: "DriftLevel",
        rect: pygame.Rect,
        font: Optional[pygame.font.Font] = None,
    ) -> None:
        """Colour-coded drift level badge (GREEN / YELLOW / ORANGE / RED)."""
        if font is None:
            font = pygame.font.SysFont("Segoe UI", 13, bold=True)

        color = self.LEVEL_COLORS.get(level.name, (180, 180, 180))
        pygame.draw.rect(surface, color, rect, border_radius=6)
        pygame.draw.rect(surface, (255, 255, 255), rect, 1, border_radius=6)

        label = f"{level.name} – {level.value.upper()}"
        text = font.render(label, True, (20, 20, 25))
        surface.blit(
            text,
            (
                rect.centerx - text.get_width() // 2,
                rect.centery - text.get_height() // 2,
            ),
        )
