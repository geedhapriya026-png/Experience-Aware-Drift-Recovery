"""
Overlay renderer – grid, axes, FPS, coordinates, simulation HUD.
"""

from __future__ import annotations

from typing import Optional, Tuple

import pygame

from core.camera import Camera
from core.visual_styles import VisualStyles


class OverlayRenderer:
    """Draws HUD overlays on top of the world view."""

    GRID_MINOR = 50
    GRID_MAJOR = 250

    def __init__(self, styles: Optional[VisualStyles] = None) -> None:
        self.styles = styles or VisualStyles()
        self._font_small = None
        self._font_med = None

    def _fonts(self):
        if self._font_small is None:
            self._font_small = pygame.font.SysFont(self.styles.font_name, self.styles.font_small)
            self._font_med = pygame.font.SysFont(self.styles.font_name, self.styles.font_medium, bold=True)
        return self._font_small, self._font_med

    def draw_grid(
        self,
        surface: pygame.Surface,
        camera: Camera,
        offset: Tuple[int, int] = (0, 0),
    ) -> None:
        ox, oy = offset
        view = camera.view_rect
        vx, vy, vw, vh = view

        start_x = int(vx // self.GRID_MINOR) * self.GRID_MINOR
        start_y = int(vy // self.GRID_MINOR) * self.GRID_MINOR

        x = start_x
        while x < vx + vw + self.GRID_MINOR:
            sx, _ = camera.world_to_screen(x, 0)
            sx += ox
            color = self.styles.grid_major if x % self.GRID_MAJOR == 0 else self.styles.grid_minor
            width = 2 if x % self.GRID_MAJOR == 0 else 1
            pygame.draw.line(surface, color, (sx, oy), (sx, oy + camera.viewport_height), width)
            x += self.GRID_MINOR

        y = start_y
        while y < vy + vh + self.GRID_MINOR:
            _, sy = camera.world_to_screen(0, y)
            sy += oy
            color = self.styles.grid_major if y % self.GRID_MAJOR == 0 else self.styles.grid_minor
            width = 2 if y % self.GRID_MAJOR == 0 else 1
            pygame.draw.line(surface, color, (ox, sy), (ox + camera.viewport_width, sy), width)
            y += self.GRID_MINOR

    def draw_axes(
        self,
        surface: pygame.Surface,
        camera: Camera,
        offset: Tuple[int, int] = (0, 0),
    ) -> None:
        ox, oy = offset
        sx, sy = camera.world_to_screen(0, 0)
        sx += ox
        sy += oy
        pygame.draw.circle(surface, (231, 76, 60), (sx, sy), 5)
        pygame.draw.line(surface, (231, 76, 60), (sx - 12, sy), (sx + 12, sy), 2)
        pygame.draw.line(surface, (231, 76, 60), (sx, sy - 12), (sx, sy + 12), 2)

    def draw_hud(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        fps: float = 0.0,
        sim_time: float = 0.0,
        mouse_world: Optional[Tuple[float, float]] = None,
        robot_pos: Optional[Tuple[float, float]] = None,
        robot_heading: float = 0.0,
        confidence: float = 100.0,
        drift: float = 0.0,
        recovery_state: str = "IDLE",
    ) -> None:
        font_s, font_m = self._fonts()
        # Background strip
        pygame.draw.rect(surface, (24, 27, 33), rect)
        pygame.draw.line(
            surface, self.styles.grid_major,
            (rect.x, rect.y), (rect.right, rect.y), 1,
        )

        y = rect.y + 6
        x = rect.x + 12
        items = [
            (f"FPS {fps:.0f}", self.styles.text_primary),
            (f"Time {sim_time:.1f}s", self.styles.text_secondary),
        ]
        if mouse_world:
            items.append((f"Mouse ({mouse_world[0]:.0f}, {mouse_world[1]:.0f})", self.styles.text_secondary))
        if robot_pos:
            items.append((
                f"Robot ({robot_pos[0]:.0f}, {robot_pos[1]:.0f}) θ={robot_heading:.2f}",
                self.styles.text_primary,
            ))
        items.append((f"Conf {confidence:.0f}%", self.styles.drift_color(100 - confidence, (10, 30, 50))))
        items.append((f"Drift {drift:.0f}px", self.styles.drift_color(drift)))
        items.append((f"Recovery {recovery_state}", self.styles.text_secondary))

        for text, color in items:
            surf = font_s.render(text, True, color)
            surface.blit(surf, (x, y))
            x += surf.get_width() + 24

    def draw_landmark(
        self,
        surface: pygame.Surface,
        camera: Camera,
        x: float,
        y: float,
        radius: float,
        color: Tuple[int, int, int],
        label: str = "",
        selected: bool = False,
        detection_radius: float = 0.0,
        visibility_radius: float = 0.0,
        offset: Tuple[int, int] = (0, 0),
    ) -> None:
        sx, sy = camera.world_to_screen(x, y)
        sx += offset[0]
        sy += offset[1]
        r = max(4, int(radius * camera.zoom))

        # Detection / visibility rings
        if visibility_radius > 0 and camera.zoom > 0.4:
            vr = max(4, int(visibility_radius * camera.zoom))
            ring = pygame.Surface((vr * 2 + 4, vr * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(ring, self.styles.visibility_radius_color, (vr + 2, vr + 2), vr, 1)
            surface.blit(ring, (sx - vr - 2, sy - vr - 2))
        if detection_radius > 0 and camera.zoom > 0.4:
            dr = max(4, int(detection_radius * camera.zoom))
            ring = pygame.Surface((dr * 2 + 4, dr * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(ring, self.styles.detection_radius_color, (dr + 2, dr + 2), dr, 1)
            surface.blit(ring, (sx - dr - 2, sy - dr - 2))

        pygame.draw.circle(surface, color, (sx, sy), r)
        pygame.draw.circle(surface, (255, 255, 255), (sx, sy), r, 1)
        if selected:
            pygame.draw.circle(surface, self.styles.landmark_selected, (sx, sy), r + 4, 2)

        if label and camera.zoom > 0.5:
            font_s, _ = self._fonts()
            text = font_s.render(label[:12], True, self.styles.text_primary)
            surface.blit(text, (sx - text.get_width() // 2, sy + r + 2))

    def draw_rank_badge(
        self,
        surface: pygame.Surface,
        camera: Camera,
        x: float,
        y: float,
        rank: int,
        offset: Tuple[int, int] = (0, 0),
    ) -> None:
        sx, sy = camera.world_to_screen(x, y)
        sx += offset[0]
        sy += offset[1]
        font_s, _ = self._fonts()
        text = font_s.render(f"#{rank}", True, self.styles.text_primary)
        bg = pygame.Rect(sx + 10, sy - 18, text.get_width() + 6, text.get_height() + 2)
        pygame.draw.rect(surface, (40, 45, 55), bg, border_radius=3)
        surface.blit(text, (bg.x + 3, bg.y + 1))
