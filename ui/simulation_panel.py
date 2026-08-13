"""
Simulation status panel and bottom status bar.
"""

from __future__ import annotations

from typing import Optional, Tuple

import pygame

from ui.widgets import Label, PanelBackground, StatusIndicator, ValueBox


class SimulationPanel:
    def __init__(self, rect: pygame.Rect) -> None:
        self.bg = PanelBackground(rect, title="SIMULATION")
        self._build(rect)

    def _build(self, rect: pygame.Rect) -> None:
        pad = 12
        y = rect.y + 30
        self.sim_time = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Time", "0.0 s"
        )
        y += 20
        self.fps = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "FPS", "0"
        )
        y += 20
        self.frames = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Frames", "0"
        )
        y += 20
        self.db = StatusIndicator(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "DB Ready"
        )

    def resize(self, rect: pygame.Rect) -> None:
        self.bg.set_rect(rect)
        self._build(rect)

    def update_data(
        self,
        sim_time: float = 0.0,
        fps: float = 0.0,
        frames: int = 0,
        db_ok: bool = True,
    ) -> None:
        self.sim_time.set_value(f"{sim_time:.1f} s")
        self.fps.set_value(f"{fps:.0f}")
        self.frames.set_value(str(frames))
        self.db.set(
            "DB Ready" if db_ok else "DB Error",
            (46, 204, 113) if db_ok else (231, 76, 60),
        )

    def draw(self, surface: pygame.Surface) -> None:
        self.bg.draw(surface)
        self.sim_time.draw(surface)
        self.fps.draw(surface)
        self.frames.draw(surface)
        self.db.draw(surface)


class TopBar:
    def __init__(self, rect: pygame.Rect) -> None:
        self.rect = rect
        self.title = "Experience-Aware Drift Recovery"
        self.mode = "Simulation"
        self.status = "Ready"
        self.fps = 0.0
        self.sim_time = 0.0
        self._font_title = pygame.font.SysFont("Segoe UI", 16, bold=True)
        self._font = pygame.font.SysFont("Segoe UI", 13)

    def resize(self, rect: pygame.Rect) -> None:
        self.rect = rect

    def update_data(
        self,
        mode: str = "Simulation",
        status: str = "Ready",
        fps: float = 0.0,
        sim_time: float = 0.0,
    ) -> None:
        self.mode = mode
        self.status = status
        self.fps = fps
        self.sim_time = sim_time

    def draw(self, surface: pygame.Surface) -> None:
        pygame.draw.rect(surface, (24, 27, 33), self.rect)
        pygame.draw.line(
            surface, (55, 62, 75),
            (0, self.rect.bottom - 1), (self.rect.right, self.rect.bottom - 1), 1,
        )
        title = self._font_title.render(self.title, True, (230, 234, 242))
        surface.blit(title, (16, self.rect.centery - title.get_height() // 2))

        right_items = [
            f"Mode: {self.mode}",
            f"Status: {self.status}",
            f"FPS: {self.fps:.0f}",
            f"T: {self.sim_time:.1f}s",
        ]
        x = self.rect.right - 16
        for item in reversed(right_items):
            surf = self._font.render(item, True, (160, 170, 185))
            x -= surf.get_width()
            surface.blit(surf, (x, self.rect.centery - surf.get_height() // 2))
            x -= 20


class BottomBar:
    def __init__(self, rect: pygame.Rect) -> None:
        self.rect = rect
        self.mouse: Optional[Tuple[float, float]] = None
        self.robot: Optional[Tuple[float, float]] = None
        self.estimated: Optional[Tuple[float, float]] = None
        self.message: str = "System ready"
        self._font = pygame.font.SysFont("Segoe UI", 12)

    def resize(self, rect: pygame.Rect) -> None:
        self.rect = rect

    def update_data(
        self,
        mouse: Optional[Tuple[float, float]] = None,
        robot: Optional[Tuple[float, float]] = None,
        estimated: Optional[Tuple[float, float]] = None,
        message: str = "",
    ) -> None:
        if mouse is not None:
            self.mouse = mouse
        if robot is not None:
            self.robot = robot
        if estimated is not None:
            self.estimated = estimated
        if message:
            self.message = message

    def show_message(self, msg: str) -> None:
        self.message = msg

    def draw(self, surface: pygame.Surface) -> None:
        pygame.draw.rect(surface, (24, 27, 33), self.rect)
        pygame.draw.line(
            surface, (55, 62, 75),
            (0, self.rect.y), (self.rect.right, self.rect.y), 1,
        )
        parts = []
        if self.mouse:
            parts.append(f"Mouse ({self.mouse[0]:.0f}, {self.mouse[1]:.0f})")
        if self.robot:
            parts.append(f"Robot ({self.robot[0]:.0f}, {self.robot[1]:.0f})")
        if self.estimated:
            parts.append(f"Est ({self.estimated[0]:.0f}, {self.estimated[1]:.0f})")
        parts.append(self.message)

        x = 12
        for i, part in enumerate(parts):
            color = (160, 170, 185) if i < len(parts) - 1 else (46, 204, 113)
            surf = self._font.render(part, True, color)
            surface.blit(surf, (x, self.rect.centery - surf.get_height() // 2))
            x += surf.get_width() + 24
