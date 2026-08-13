"""
Camera system providing world-to-screen coordinate conversion,
viewport management and preparation for smooth follow / zoom.
"""

from __future__ import annotations

from typing import Optional, Tuple

import pygame

import config
from utils.geometry import Point, clamp_point_to_rect


class Camera:
    """
    2-D camera that maps world coordinates to the current viewport.
    Supports centering, clamping to map bounds and future zoom.
    """

    def __init__(
        self,
        viewport_width: int,
        viewport_height: int,
        world_width: float = 3000.0,
        world_height: float = 2000.0,
    ) -> None:
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.world_width = world_width
        self.world_height = world_height

        self.x: float = 0.0
        self.y: float = 0.0
        self.zoom: float = 1.0
        self.min_zoom: float = 0.35
        self.max_zoom: float = 2.5

        # Smooth-follow state (used by future navigation modules)
        self._target_x: float = 0.0
        self._target_y: float = 0.0
        self._follow_speed: float = 6.0
        self._following: bool = False

    def set_viewport(self, width: int, height: int) -> None:
        """Update viewport size (e.g. after window resize)."""
        self.viewport_width = max(1, width)
        self.viewport_height = max(1, height)

    def set_world_size(self, width: float, height: float) -> None:
        self.world_width = width
        self.world_height = height

    def center_on(self, world_x: float, world_y: float) -> None:
        """Instantly center the camera on a world position."""
        self.x = world_x - (self.viewport_width / self.zoom) * 0.5
        self.y = world_y - (self.viewport_height / self.zoom) * 0.5
        self._clamp_to_world()
        self._target_x = self.x
        self._target_y = self.y

    def set_follow_target(self, world_x: float, world_y: float) -> None:
        """Set a target for smooth following."""
        self._target_x = world_x - (self.viewport_width / self.zoom) * 0.5
        self._target_y = world_y - (self.viewport_height / self.zoom) * 0.5
        self._following = True

    def stop_follow(self) -> None:
        self._following = False

    def update(self, dt: float) -> None:
        """Advance smooth-follow interpolation."""
        if not self._following:
            return
        t = min(1.0, self._follow_speed * dt)
        self.x += (self._target_x - self.x) * t
        self.y += (self._target_y - self.y) * t
        self._clamp_to_world()

    def _clamp_to_world(self) -> None:
        """Keep the camera view inside world bounds."""
        view_w = self.viewport_width / self.zoom
        view_h = self.viewport_height / self.zoom

        max_x = max(0.0, self.world_width - view_w)
        max_y = max(0.0, self.world_height - view_h)

        self.x = max(0.0, min(self.x, max_x))
        self.y = max(0.0, min(self.y, max_y))

    def world_to_screen(self, world_x: float, world_y: float) -> Tuple[int, int]:
        """Convert world coordinates to screen (viewport) pixel coordinates."""
        sx = int((world_x - self.x) * self.zoom)
        sy = int((world_y - self.y) * self.zoom)
        return sx, sy

    def screen_to_world(self, screen_x: int, screen_y: int) -> Point:
        """Convert screen coordinates to world coordinates."""
        wx = screen_x / self.zoom + self.x
        wy = screen_y / self.zoom + self.y
        return wx, wy

    def world_rect_to_screen(
        self, x: float, y: float, w: float, h: float
    ) -> pygame.Rect:
        """Convert a world-space rectangle to a screen-space pygame.Rect."""
        sx, sy = self.world_to_screen(x, y)
        sw = max(1, int(w * self.zoom))
        sh = max(1, int(h * self.zoom))
        return pygame.Rect(sx, sy, sw, sh)

    def is_visible(
        self,
        world_x: float,
        world_y: float,
        margin: float = 0.0,
    ) -> bool:
        """Return True if a world point (with optional margin) is inside the viewport."""
        view_w = self.viewport_width / self.zoom
        view_h = self.viewport_height / self.zoom
        return (
            self.x - margin <= world_x <= self.x + view_w + margin
            and self.y - margin <= world_y <= self.y + view_h + margin
        )

    def is_rect_visible(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        margin: float = 50.0,
    ) -> bool:
        """Return True if any part of a world rectangle is inside the viewport."""
        view_w = self.viewport_width / self.zoom
        view_h = self.viewport_height / self.zoom
        return not (
            x + w < self.x - margin
            or x > self.x + view_w + margin
            or y + h < self.y - margin
            or y > self.y + view_h + margin
        )

    def set_zoom(self, zoom: float) -> None:
        """Set zoom level, clamped to allowed range."""
        old_cx = self.x + (self.viewport_width / self.zoom) * 0.5
        old_cy = self.y + (self.viewport_height / self.zoom) * 0.5
        self.zoom = max(self.min_zoom, min(zoom, self.max_zoom))
        self.x = old_cx - (self.viewport_width / self.zoom) * 0.5
        self.y = old_cy - (self.viewport_height / self.zoom) * 0.5
        self._clamp_to_world()

    def zoom_at(self, screen_x: int, screen_y: int, factor: float) -> None:
        """Zoom while keeping the world point under the cursor stable."""
        before = self.screen_to_world(screen_x, screen_y)
        self.set_zoom(self.zoom * factor)
        after = self.screen_to_world(screen_x, screen_y)
        self.x += before[0] - after[0]
        self.y += before[1] - after[1]
        self._clamp_to_world()

    @property
    def view_rect(self) -> Tuple[float, float, float, float]:
        """Current view rectangle in world coordinates (x, y, w, h)."""
        return (
            self.x,
            self.y,
            self.viewport_width / self.zoom,
            self.viewport_height / self.zoom,
        )

    @property
    def position(self) -> Point:
        return self.x, self.y
