"""
Professional table view of landmarks with sortable columns.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import pygame

from ui.trust_bar import trust_color


class LandmarkTable:
    """
    Compact table listing landmarks with rank, reliability, trust, etc.
    Supports sorting via set_sort_key().
    """

    COLUMNS = [
        ("#", 28),
        ("Landmark", 110),
        ("Rel", 40),
        ("Trust", 70),
        ("Succ%", 48),
        ("N", 32),
        ("Trend", 50),
    ]

    def __init__(self, rect: pygame.Rect) -> None:
        self.rect = rect
        self.rows: List[Dict[str, Any]] = []
        self.sort_key: str = "reliability"
        self.sort_reverse: bool = True
        self.selected_id: Optional[str] = None
        self._font_header = pygame.font.SysFont("Segoe UI", 11, bold=True)
        self._font = pygame.font.SysFont("Segoe UI", 11)
        self._scroll = 0
        self.row_h = 20

    def set_rect(self, rect: pygame.Rect) -> None:
        self.rect = rect

    def set_data(self, landmarks: List[Dict[str, Any]]) -> None:
        self.rows = list(landmarks)
        self._apply_sort()

    def set_sort_key(self, key: str, reverse: bool = True) -> None:
        self.sort_key = key
        self.sort_reverse = reverse
        self._apply_sort()

    def _apply_sort(self) -> None:
        key = self.sort_key
        if key == "name":
            self.rows.sort(key=lambda r: str(r.get("name", "")).lower(), reverse=False)
        elif key == "success_rate":
            self.rows.sort(key=lambda r: float(r.get("success_rate", 0)), reverse=self.sort_reverse)
        elif key == "recovery_attempts":
            self.rows.sort(key=lambda r: int(r.get("recovery_attempts", 0)), reverse=self.sort_reverse)
        elif key == "avg_recovery_time":
            self.rows.sort(
                key=lambda r: float(r.get("avg_recovery_time", 9999) or 9999),
                reverse=not self.sort_reverse,
            )
        else:
            self.rows.sort(key=lambda r: float(r.get("reliability", 0)), reverse=self.sort_reverse)
        for i, r in enumerate(self.rows):
            r["rank"] = i + 1

    def scroll(self, delta: int) -> None:
        max_scroll = max(0, len(self.rows) * self.row_h - (self.rect.height - 24))
        self._scroll = max(0, min(max_scroll, self._scroll + delta))

    def draw(self, surface: pygame.Surface) -> None:
        pygame.draw.rect(surface, (28, 32, 40), self.rect, border_radius=6)
        pygame.draw.rect(surface, (55, 62, 75), self.rect, 1, border_radius=6)

        # Header
        x = self.rect.x + 4
        y = self.rect.y + 4
        for name, width in self.COLUMNS:
            txt = self._font_header.render(name, True, (140, 150, 170))
            surface.blit(txt, (x, y))
            x += width
        pygame.draw.line(
            surface, (55, 62, 75),
            (self.rect.x + 2, y + 16), (self.rect.right - 2, y + 16), 1,
        )

        # Clip rows
        clip = surface.get_clip()
        row_area = pygame.Rect(self.rect.x, y + 18, self.rect.width, self.rect.height - 22)
        surface.set_clip(row_area)

        y = row_area.y - self._scroll
        visible = 0
        for row in self.rows:
            if y + self.row_h < row_area.y:
                y += self.row_h
                continue
            if y > row_area.bottom:
                break
            self._draw_row(surface, row, y)
            y += self.row_h
            visible += 1

        surface.set_clip(clip)

    def _draw_row(self, surface: pygame.Surface, row: Dict[str, Any], y: int) -> None:
        lid = str(row.get("landmark_id", ""))
        if lid == self.selected_id:
            pygame.draw.rect(
                surface, (40, 55, 80),
                (self.rect.x + 2, y, self.rect.width - 4, self.row_h),
                border_radius=2,
            )

        rel = float(row.get("reliability", 0))
        color = trust_color(rel)
        values = [
            str(row.get("rank", "")),
            str(row.get("name", ""))[:14],
            f"{rel:.2f}",
            str(row.get("trust_level", ""))[:8],
            f"{float(row.get('success_rate', 0)) * 100:.0f}",
            str(row.get("recovery_attempts", 0)),
            str(row.get("trend", "stable"))[:7],
        ]
        x = self.rect.x + 4
        for (name, width), val in zip(self.COLUMNS, values):
            c = color if name in ("Rel", "Trust") else (200, 210, 220)
            txt = self._font.render(val, True, c)
            surface.blit(txt, (x, y + 2))
            x += width
