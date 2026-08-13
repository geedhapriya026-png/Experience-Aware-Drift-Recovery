"""
Map renderer – draws the indoor environment with professional robotics styling.
Only visible geometry is drawn for performance.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

import pygame

from core.theme import ThemeManager
from utils.constants import GRID_SPACING

if TYPE_CHECKING:
    from core.camera import Camera
    from core.map import Map
    from core.asset_manager import AssetManager


class MapRenderer:
    """Renders walls, rooms, doors, obstacles, landmarks and grid."""

    GRID_MINOR = 50
    GRID_MAJOR = 250

    def __init__(
        self,
        theme: ThemeManager,
        assets: Optional["AssetManager"] = None,
    ) -> None:
        self.theme = theme
        self.assets = assets
        self._font_small = None
        self._font_label = None
        self._init_fonts()

    def _init_fonts(self) -> None:
        if self.assets is not None:
            self._font_small = self.assets.get_font(12)
            self._font_label = self.assets.get_font(13, bold=True)
        else:
            self._font_small = pygame.font.SysFont("Segoe UI", 12)
            self._font_label = pygame.font.SysFont("Segoe UI", 13, bold=True)

    def draw(
        self,
        surface: pygame.Surface,
        map_obj: "Map",
        camera: "Camera",
        viewport_rect: Optional[pygame.Rect] = None,
    ) -> None:
        """
        Draw the entire visible portion of the map onto the given surface.
        If viewport_rect is supplied, drawing is clipped to that area.
        """
        if viewport_rect is not None:
            prev_clip = surface.get_clip()
            surface.set_clip(viewport_rect)
            offset_x, offset_y = viewport_rect.topleft
        else:
            offset_x = offset_y = 0
            prev_clip = None

        # Background
        bg = self.theme.get("viewport_bg")
        if viewport_rect is not None:
            pygame.draw.rect(surface, bg, viewport_rect)
        else:
            surface.fill(bg)

        self._draw_grid(surface, camera, offset_x, offset_y)
        self._draw_rooms(surface, map_obj, camera, offset_x, offset_y)
        self._draw_corridors(surface, map_obj, camera, offset_x, offset_y)
        self._draw_intersections(surface, map_obj, camera, offset_x, offset_y)
        self._draw_walls(surface, map_obj, camera, offset_x, offset_y)
        self._draw_doors(surface, map_obj, camera, offset_x, offset_y)
        self._draw_obstacles(surface, map_obj, camera, offset_x, offset_y)
        self._draw_landmarks(surface, map_obj, camera, offset_x, offset_y)
        self._draw_origin(surface, camera, offset_x, offset_y)
        self._draw_room_labels(surface, map_obj, camera, offset_x, offset_y)

        if prev_clip is not None:
            surface.set_clip(prev_clip)

    # ------------------------------------------------------------------
    # Individual layers
    # ------------------------------------------------------------------

    def _draw_grid(
        self,
        surface: pygame.Surface,
        camera: "Camera",
        ox: int,
        oy: int,
    ) -> None:
        view = camera.view_rect
        vx, vy, vw, vh = view

        minor_color = self.theme.get("grid")
        major_color = self.theme.get("grid_major")

        start_x = int(vx // self.GRID_MINOR) * self.GRID_MINOR
        start_y = int(vy // self.GRID_MINOR) * self.GRID_MINOR

        x = start_x
        while x < vx + vw + self.GRID_MINOR:
            sx, _ = camera.world_to_screen(x, 0)
            sx += ox
            color = major_color if x % self.GRID_MAJOR == 0 else minor_color
            width = 2 if x % self.GRID_MAJOR == 0 else 1
            pygame.draw.line(
                surface,
                color,
                (sx, oy),
                (sx, oy + camera.viewport_height),
                width,
            )
            x += self.GRID_MINOR

        y = start_y
        while y < vy + vh + self.GRID_MINOR:
            _, sy = camera.world_to_screen(0, y)
            sy += oy
            color = major_color if y % self.GRID_MAJOR == 0 else minor_color
            width = 2 if y % self.GRID_MAJOR == 0 else 1
            pygame.draw.line(
                surface,
                color,
                (ox, sy),
                (ox + camera.viewport_width, sy),
                width,
            )
            y += self.GRID_MINOR

    def _draw_rooms(
        self,
        surface: pygame.Surface,
        map_obj: "Map",
        camera: "Camera",
        ox: int,
        oy: int,
    ) -> None:
        for room in map_obj.rooms:
            if not camera.is_rect_visible(room.x, room.y, room.width, room.height):
                continue
            rect = camera.world_rect_to_screen(room.x, room.y, room.width, room.height)
            rect.move_ip(ox, oy)
            pygame.draw.rect(surface, room.color, rect)
            pygame.draw.rect(surface, self.theme.get("border"), rect, 1)

    def _draw_corridors(
        self,
        surface: pygame.Surface,
        map_obj: "Map",
        camera: "Camera",
        ox: int,
        oy: int,
    ) -> None:
        for corr in map_obj.corridors:
            if not camera.is_rect_visible(corr.x, corr.y, corr.width, corr.height):
                continue
            rect = camera.world_rect_to_screen(corr.x, corr.y, corr.width, corr.height)
            rect.move_ip(ox, oy)
            pygame.draw.rect(surface, corr.color, rect)

    def _draw_intersections(
        self,
        surface: pygame.Surface,
        map_obj: "Map",
        camera: "Camera",
        ox: int,
        oy: int,
    ) -> None:
        for inter in map_obj.intersections:
            if not camera.is_rect_visible(inter.x, inter.y, inter.width, inter.height):
                continue
            rect = camera.world_rect_to_screen(inter.x, inter.y, inter.width, inter.height)
            rect.move_ip(ox, oy)
            pygame.draw.rect(surface, inter.color, rect)

    def _draw_walls(
        self,
        surface: pygame.Surface,
        map_obj: "Map",
        camera: "Camera",
        ox: int,
        oy: int,
    ) -> None:
        wall_color = self.theme.get("accent_blue")
        for wall in map_obj.walls:
            if not camera.is_rect_visible(wall.x, wall.y, wall.width, wall.height):
                continue
            rect = camera.world_rect_to_screen(wall.x, wall.y, wall.width, wall.height)
            rect.move_ip(ox, oy)
            pygame.draw.rect(surface, wall_color, rect)

    def _draw_doors(
        self,
        surface: pygame.Surface,
        map_obj: "Map",
        camera: "Camera",
        ox: int,
        oy: int,
    ) -> None:
        for door in map_obj.doors:
            if not camera.is_rect_visible(door.x, door.y, door.width, door.height):
                continue
            rect = camera.world_rect_to_screen(door.x, door.y, door.width, door.height)
            rect.move_ip(ox, oy)
            pygame.draw.rect(surface, door.color, rect)
            pygame.draw.rect(surface, (220, 180, 80), rect, 1)

    def _draw_obstacles(
        self,
        surface: pygame.Surface,
        map_obj: "Map",
        camera: "Camera",
        ox: int,
        oy: int,
    ) -> None:
        for obs in map_obj.obstacles:
            if not camera.is_rect_visible(obs.x, obs.y, obs.width, obs.height):
                continue
            rect = camera.world_rect_to_screen(obs.x, obs.y, obs.width, obs.height)
            rect.move_ip(ox, oy)
            pygame.draw.rect(surface, obs.color, rect, border_radius=3)
            pygame.draw.rect(surface, (200, 120, 20), rect, 1, border_radius=3)

    def _draw_landmarks(
        self,
        surface: pygame.Surface,
        map_obj: "Map",
        camera: "Camera",
        ox: int,
        oy: int,
    ) -> None:
        for lm in map_obj.landmarks:
            if not camera.is_visible(lm.position[0], lm.position[1], margin=30):
                continue
            sx, sy = camera.world_to_screen(lm.position[0], lm.position[1])
            sx += ox
            sy += oy
            r = max(4, int(lm.radius * camera.zoom))
            pygame.draw.circle(surface, lm.color, (sx, sy), r)
            pygame.draw.circle(surface, (255, 255, 255), (sx, sy), r, 1)

            # Small label
            if camera.zoom > 0.6 and self._font_small is not None:
                label = self._font_small.render(lm.category[:10], True, (200, 230, 200))
                surface.blit(label, (sx - label.get_width() // 2, sy + r + 2))

    def _draw_origin(
        self,
        surface: pygame.Surface,
        camera: "Camera",
        ox: int,
        oy: int,
    ) -> None:
        sx, sy = camera.world_to_screen(0, 0)
        sx += ox
        sy += oy
        pygame.draw.circle(surface, (231, 76, 60), (sx, sy), 6)
        pygame.draw.line(surface, (231, 76, 60), (sx - 12, sy), (sx + 12, sy), 2)
        pygame.draw.line(surface, (231, 76, 60), (sx, sy - 12), (sx, sy + 12), 2)

    def _draw_room_labels(
        self,
        surface: pygame.Surface,
        map_obj: "Map",
        camera: "Camera",
        ox: int,
        oy: int,
    ) -> None:
        if self._font_label is None or camera.zoom < 0.5:
            return
        for room in map_obj.rooms:
            if not camera.is_rect_visible(room.x, room.y, room.width, room.height):
                continue
            cx, cy = room.center
            sx, sy = camera.world_to_screen(cx, cy)
            sx += ox
            sy += oy
            text = self._font_label.render(room.name, True, room.label_color)
            surface.blit(text, (sx - text.get_width() // 2, sy - text.get_height() // 2))
