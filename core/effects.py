"""
Special visual effects: selection glow, recovery pulse, drift pulse, etc.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import pygame

from core.animation_manager import AnimationManager
from core.camera import Camera
from core.visual_styles import VisualStyles


class EffectsRenderer:
    """Draws transient visual effects on top of the main scene."""

    def __init__(
        self,
        styles: Optional[VisualStyles] = None,
        anim: Optional[AnimationManager] = None,
    ) -> None:
        self.styles = styles or VisualStyles()
        self.anim = anim or AnimationManager()

    def draw_selection_glow(
        self,
        surface: pygame.Surface,
        camera: Camera,
        world_x: float,
        world_y: float,
        radius: float = 20.0,
        offset: Tuple[int, int] = (0, 0),
    ) -> None:
        intensity = self.anim.glow("selection_glow", self.styles.glow_duration)
        sx, sy = camera.world_to_screen(world_x, world_y)
        sx += offset[0]
        sy += offset[1]
        r = max(4, int((radius + 10 * intensity) * camera.zoom))
        color = self.styles.selection_glow
        alpha = int(color[3] * intensity)
        self._draw_circle_alpha(surface, (color[0], color[1], color[2], alpha), (sx, sy), r)

    def draw_recovery_pulse(
        self,
        surface: pygame.Surface,
        camera: Camera,
        world_x: float,
        world_y: float,
        base_radius: float = 30.0,
        offset: Tuple[int, int] = (0, 0),
    ) -> None:
        pulse = self.anim.pulse("recovery_pulse", self.styles.pulse_duration)
        sx, sy = camera.world_to_screen(world_x, world_y)
        sx += offset[0]
        sy += offset[1]
        r = max(6, int((base_radius + 25 * pulse) * camera.zoom))
        color = self.styles.recovery_pulse
        alpha = int(color[3] * (1.0 - pulse * 0.5))
        self._draw_circle_alpha(surface, (color[0], color[1], color[2], alpha), (sx, sy), r, width=2)

    def draw_drift_pulse(
        self,
        surface: pygame.Surface,
        camera: Camera,
        world_x: float,
        world_y: float,
        magnitude: float,
        offset: Tuple[int, int] = (0, 0),
    ) -> None:
        if magnitude < 5:
            return
        pulse = self.anim.pulse("drift_pulse", 0.6)
        sx, sy = camera.world_to_screen(world_x, world_y)
        sx += offset[0]
        sy += offset[1]
        r = max(5, int((12 + magnitude * 0.15 + 8 * pulse) * camera.zoom))
        color = self.styles.drift_color(magnitude)
        self._draw_circle_alpha(surface, (*color, int(100 * pulse)), (sx, sy), r, width=2)

    def draw_waypoint_pulse(
        self,
        surface: pygame.Surface,
        camera: Camera,
        world_x: float,
        world_y: float,
        offset: Tuple[int, int] = (0, 0),
    ) -> None:
        pulse = self.anim.pulse(f"wp_{world_x:.0f}_{world_y:.0f}", 1.0)
        sx, sy = camera.world_to_screen(world_x, world_y)
        sx += offset[0]
        sy += offset[1]
        r = max(3, int((6 + 4 * pulse) * camera.zoom))
        pygame.draw.circle(surface, self.styles.waypoint, (sx, sy), r, 1)

    def draw_landmark_highlight(
        self,
        surface: pygame.Surface,
        camera: Camera,
        world_x: float,
        world_y: float,
        offset: Tuple[int, int] = (0, 0),
    ) -> None:
        intensity = self.anim.glow("lm_highlight", 1.0)
        sx, sy = camera.world_to_screen(world_x, world_y)
        sx += offset[0]
        sy += offset[1]
        r = max(8, int((18 + 8 * intensity) * camera.zoom))
        self._draw_circle_alpha(
            surface, (*self.styles.landmark_selected, int(90 * intensity)),
            (sx, sy), r, width=2,
        )

    def draw_confidence_pulse(
        self,
        surface: pygame.Surface,
        camera: Camera,
        world_x: float,
        world_y: float,
        confidence: float,
        offset: Tuple[int, int] = (0, 0),
    ) -> None:
        if confidence > 50:
            return
        pulse = self.anim.pulse("conf_pulse", 0.7)
        sx, sy = camera.world_to_screen(world_x, world_y)
        sx += offset[0]
        sy += offset[1]
        r = max(6, int((16 + 12 * pulse) * camera.zoom))
        alpha = int(120 * (1.0 - confidence / 50.0) * pulse)
        self._draw_circle_alpha(surface, (231, 76, 60, alpha), (sx, sy), r, width=2)

    @staticmethod
    def _draw_circle_alpha(
        surface: pygame.Surface,
        color: Tuple[int, ...],
        center: Tuple[int, int],
        radius: int,
        width: int = 0,
    ) -> None:
        if radius < 1:
            return
        size = radius * 2 + 4
        tmp = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(tmp, color, (size // 2, size // 2), radius, width)
        surface.blit(tmp, (center[0] - size // 2, center[1] - size // 2))
