"""
Landmark Trust Panel – visualises learning progress and landmark reliability.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import pygame

from ui.landmark_card import LandmarkCard
from ui.landmark_table import LandmarkTable
from ui.learning_view import LearningView
from ui.trust_bar import trust_color, trust_label


class LandmarkPanel:
    """
    Full landmark trust UI region.
    Supports card list (default) or table view, sorting, filtering and search.
    """

    def __init__(self, rect: pygame.Rect, max_cards: int = 15) -> None:
        self.rect = rect
        self.max_cards = max_cards
        self.view_mode = "cards"  # "cards" | "table"

        self._all: List[Dict[str, Any]] = []
        self._filtered: List[Dict[str, Any]] = []
        self._sort_key = "reliability"
        self._sort_reverse = True
        self._filter_category: Optional[str] = None
        self._filter_min_rel = 0.0
        self._filter_min_succ = 0.0
        self._filter_trust: Optional[str] = None
        self._search = ""
        self._selected_id: Optional[str] = None
        self._highlight_id: Optional[str] = None
        self._scroll = 0

        self._font_title = pygame.font.SysFont("Segoe UI", 14, bold=True)
        self._font = pygame.font.SysFont("Segoe UI", 12)
        self._font_small = pygame.font.SysFont("Segoe UI", 11)

        # Sub-views
        self.cards: List[LandmarkCard] = []
        self.table = LandmarkTable(pygame.Rect(0, 0, 100, 100))
        self.learning_view = LearningView(pygame.Rect(0, 0, 100, 80))
        self._layout()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def set_rect(self, rect: pygame.Rect) -> None:
        self.rect = rect
        self._layout()

    def resize(self, rect: pygame.Rect) -> None:
        self.set_rect(rect)

    def _layout(self) -> None:
        # Learning view at top
        lv_h = 130
        self.learning_view.set_rect(
            pygame.Rect(self.rect.x + 6, self.rect.y + 28, self.rect.width - 12, lv_h)
        )
        # Cards / table below
        body = pygame.Rect(
            self.rect.x + 6,
            self.rect.y + 28 + lv_h + 6,
            self.rect.width - 12,
            self.rect.height - 28 - lv_h - 12,
        )
        self.table.set_rect(body)
        self._rebuild_cards(body)

    def _rebuild_cards(self, body: pygame.Rect) -> None:
        self.cards.clear()
        y = body.y - self._scroll
        for i, data in enumerate(self._filtered[: self.max_cards]):
            card_rect = pygame.Rect(body.x, y, body.width, LandmarkCard.HEIGHT)
            card = LandmarkCard(card_rect, data)
            card.selected = data.get("landmark_id") == self._selected_id
            card.highlighted = data.get("landmark_id") == self._highlight_id
            self.cards.append(card)
            y += LandmarkCard.HEIGHT + 4

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def set_landmarks(self, landmarks: Sequence[Any]) -> None:
        """Accept LandmarkModel objects or plain dicts."""
        self._all = []
        for lm in landmarks:
            if isinstance(lm, dict):
                self._all.append(dict(lm))
            else:
                self._all.append({
                    "landmark_id": getattr(lm, "landmark_id", ""),
                    "name": getattr(lm, "name", "Unknown"),
                    "category": getattr(lm, "category", ""),
                    "reliability": float(getattr(lm, "reliability_score", 0.5)),
                    "trust_level": str(getattr(lm, "trust_level", "unknown")),
                    "success_rate": float(getattr(lm, "success_rate", 0.0)),
                    "recovery_attempts": int(getattr(lm, "recovery_attempts", 0)),
                    "avg_recovery_time": float(getattr(lm, "avg_recovery_time", 0.0)),
                    "trend": str(getattr(lm, "trend", "stable")),
                })
        self._apply_filters()

    def set_learning_stats(self, stats: Optional[Dict[str, Any]] = None) -> None:
        self.learning_view.update_data(stats)

    def refresh(self, landmarks: Optional[Sequence] = None, stats: Optional[Dict] = None) -> None:
        if landmarks is not None:
            self.set_landmarks(landmarks)
        if stats is not None:
            self.set_learning_stats(stats)

    # ------------------------------------------------------------------
    # Sort / filter / search
    # ------------------------------------------------------------------

    def sort(self, key: str = "reliability", reverse: bool = True) -> None:
        self._sort_key = key
        self._sort_reverse = reverse
        self._apply_filters()

    def filter(
        self,
        category: Optional[str] = None,
        min_reliability: float = 0.0,
        min_success_rate: float = 0.0,
        trust_level: Optional[str] = None,
    ) -> None:
        self._filter_category = category
        self._filter_min_rel = min_reliability
        self._filter_min_succ = min_success_rate
        self._filter_trust = trust_level
        self._apply_filters()

    def search(self, query: str) -> None:
        self._search = query.strip().lower()
        self._apply_filters()

    def _apply_filters(self) -> None:
        result = list(self._all)
        if self._filter_category:
            result = [r for r in result if r.get("category") == self._filter_category]
        if self._filter_trust:
            result = [r for r in result if self._filter_trust.lower() in str(r.get("trust_level", "")).lower()]
        result = [r for r in result if float(r.get("reliability", 0)) >= self._filter_min_rel]
        result = [r for r in result if float(r.get("success_rate", 0)) >= self._filter_min_succ]
        if self._search:
            q = self._search
            result = [
                r for r in result
                if q in str(r.get("name", "")).lower()
                or q in str(r.get("category", "")).lower()
                or q in str(r.get("landmark_id", "")).lower()
            ]
        # Sort
        key = self._sort_key
        if key == "name":
            result.sort(key=lambda r: str(r.get("name", "")).lower())
        elif key == "success_rate":
            result.sort(key=lambda r: float(r.get("success_rate", 0)), reverse=self._sort_reverse)
        elif key == "recovery_attempts":
            result.sort(key=lambda r: int(r.get("recovery_attempts", 0)), reverse=self._sort_reverse)
        elif key == "avg_recovery_time":
            result.sort(
                key=lambda r: float(r.get("avg_recovery_time", 9999) or 9999),
                reverse=not self._sort_reverse,
            )
        else:
            result.sort(key=lambda r: float(r.get("reliability", 0)), reverse=self._sort_reverse)

        for i, r in enumerate(result):
            r["rank"] = i + 1
        self._filtered = result
        self.table.set_data(self._filtered)
        self.table.selected_id = self._selected_id
        self._layout()

    def highlight_landmark(self, landmark_id: str) -> None:
        self._highlight_id = landmark_id
        self._selected_id = landmark_id
        for card in self.cards:
            lid = card.data.get("landmark_id")
            card.selected = lid == landmark_id
            card.highlighted = lid == landmark_id
        self.table.selected_id = landmark_id

    # ------------------------------------------------------------------
    # Update / draw
    # ------------------------------------------------------------------

    def update(self, dt: float = 0.016) -> None:
        for card in self.cards:
            card.update(dt)

    def draw(self, surface: pygame.Surface) -> None:
        # Panel background
        pygame.draw.rect(surface, (28, 31, 38), self.rect, border_radius=10)
        pygame.draw.rect(surface, (55, 62, 75), self.rect, 1, border_radius=10)

        title = self._font_title.render("LANDMARK TRUST", True, (56, 132, 255))
        surface.blit(title, (self.rect.x + 12, self.rect.y + 8))

        # Stats strip
        stats = self._stats_line()
        stats_surf = self._font_small.render(stats, True, (140, 150, 165))
        surface.blit(stats_surf, (self.rect.right - stats_surf.get_width() - 12, self.rect.y + 10))

        self.learning_view.draw(surface)

        if self.view_mode == "table":
            self.table.draw(surface)
        else:
            # Clip card area
            body_top = self.learning_view.rect.bottom + 4
            clip = surface.get_clip()
            surface.set_clip(pygame.Rect(
                self.rect.x + 4, body_top,
                self.rect.width - 8, self.rect.bottom - body_top - 4,
            ))
            for card in self.cards:
                if card.rect.bottom < body_top or card.rect.y > self.rect.bottom:
                    continue
                card.draw(surface)
            surface.set_clip(clip)

    def _stats_line(self) -> str:
        if not self._filtered:
            return "0 landmarks"
        rels = [float(r.get("reliability", 0)) for r in self._filtered]
        avg = sum(rels) / len(rels)
        return f"{len(self._filtered)} lm  avg={avg:.2f}  max={max(rels):.2f}"

    def scroll(self, delta: int) -> None:
        self._scroll = max(0, self._scroll + delta)
        if self.view_mode == "table":
            self.table.scroll(delta)
        else:
            self._layout()

    def set_view_mode(self, mode: str) -> None:
        if mode in ("cards", "table"):
            self.view_mode = mode
