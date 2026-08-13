"""
Status panels: confidence, drift, recovery, learning, decision, landmark summary.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pygame

from ui.widgets import (
    Badge,
    Label,
    PanelBackground,
    ProgressBar,
    StatusIndicator,
    TrendArrow,
    ValueBox,
)


def _confidence_color(v: float) -> Tuple[int, int, int]:
    if v >= 70:
        return (46, 204, 113)
    if v >= 50:
        return (241, 196, 15)
    if v >= 30:
        return (243, 156, 18)
    return (231, 76, 60)


def _drift_color(v: float) -> Tuple[int, int, int]:
    if v < 15:
        return (46, 204, 113)
    if v < 45:
        return (241, 196, 15)
    if v < 100:
        return (243, 156, 18)
    return (231, 76, 60)


class ConfidencePanel:
    def __init__(self, rect: pygame.Rect) -> None:
        self.bg = PanelBackground(rect, title="CONFIDENCE")
        self._build(rect)

    def _build(self, rect: pygame.Rect) -> None:
        pad = 12
        y = rect.y + 30
        self.bar = ProgressBar(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), 100.0
        )
        y += 26
        self.level = StatusIndicator(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Excellent"
        )
        y += 22
        self.trend = TrendArrow(pygame.Rect(rect.x + pad, y, 20, 18))
        self.trend_label = Label(
            pygame.Rect(rect.x + pad + 24, y, 120, 18), "stable", font_size=12
        )
        y += 22
        self.threshold = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18),
            "Threshold", "40%",
        )

    def resize(self, rect: pygame.Rect) -> None:
        self.bg.set_rect(rect)
        self._build(rect)

    def update_data(
        self,
        confidence: float = 100.0,
        level: str = "Excellent",
        trend: str = "stable",
        threshold: float = 40.0,
        dt: float = 0.016,
    ) -> None:
        color = _confidence_color(confidence)
        self.bar.set_value(confidence, color)
        self.bar.update(dt)
        self.level.set(level, color)
        self.trend.set_trend(trend)
        self.trend_label.set_text(trend)
        self.threshold.set_value(f"{threshold:.0f}%")

    def draw(self, surface: pygame.Surface) -> None:
        self.bg.draw(surface)
        self.bar.draw(surface)
        self.level.draw(surface)
        self.trend.draw(surface)
        self.trend_label.draw(surface)
        self.threshold.draw(surface)


class DriftPanel:
    def __init__(self, rect: pygame.Rect) -> None:
        self.bg = PanelBackground(rect, title="DRIFT")
        self._build(rect)

    def _build(self, rect: pygame.Rect) -> None:
        pad = 12
        y = rect.y + 30
        self.current = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Current", "0 px"
        )
        y += 20
        self.maximum = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Maximum", "0 px"
        )
        y += 20
        self.level = StatusIndicator(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "GREEN"
        )
        y += 22
        self.noise = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Noise", "1.0"
        )

    def resize(self, rect: pygame.Rect) -> None:
        self.bg.set_rect(rect)
        self._build(rect)

    def update_data(
        self,
        current: float = 0.0,
        maximum: float = 0.0,
        level: str = "GREEN",
        noise: float = 1.0,
    ) -> None:
        self.current.set_value(f"{current:.1f} px")
        self.maximum.set_value(f"{maximum:.1f} px")
        self.level.set(level, _drift_color(current))
        self.noise.set_value(f"{noise:.2f}")

    def draw(self, surface: pygame.Surface) -> None:
        self.bg.draw(surface)
        self.current.draw(surface)
        self.maximum.draw(surface)
        self.level.draw(surface)
        self.noise.draw(surface)


class RecoveryPanel:
    def __init__(self, rect: pygame.Rect) -> None:
        self.bg = PanelBackground(rect, title="RECOVERY")
        self._build(rect)

    def _build(self, rect: pygame.Rect) -> None:
        pad = 12
        y = rect.y + 30
        self.state = StatusIndicator(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "IDLE"
        )
        y += 22
        self.count = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Count", "0"
        )
        y += 20
        self.landmark = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Landmark", "—"
        )
        y += 20
        self.progress = ProgressBar(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 16), 0.0,
            color=(155, 89, 182),
        )
        y += 24
        self.result = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Result", "—"
        )

    def resize(self, rect: pygame.Rect) -> None:
        self.bg.set_rect(rect)
        self._build(rect)

    def update_data(
        self,
        state: str = "IDLE",
        count: int = 0,
        landmark: str = "—",
        progress: float = 0.0,
        result: str = "—",
        dt: float = 0.016,
    ) -> None:
        color = (46, 204, 113) if state == "IDLE" else (155, 89, 182)
        if state in ("FAILED", "CANCELLED"):
            color = (231, 76, 60)
        self.state.set(state, color)
        self.count.set_value(str(count))
        self.landmark.set_value(landmark[:16])
        self.progress.set_value(progress * 100.0)
        self.progress.update(dt)
        self.result.set_value(result)

    def draw(self, surface: pygame.Surface) -> None:
        self.bg.draw(surface)
        self.state.draw(surface)
        self.count.draw(surface)
        self.landmark.draw(surface)
        self.progress.draw(surface)
        self.result.draw(surface)


class LearningPanel:
    def __init__(self, rect: pygame.Rect) -> None:
        self.bg = PanelBackground(rect, title="LEARNING")
        self._build(rect)

    def _build(self, rect: pygame.Rect) -> None:
        pad = 12
        y = rect.y + 30
        self.steps = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Steps", "0"
        )
        y += 20
        self.best = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Best", "—"
        )
        y += 20
        self.improved = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Improved", "—"
        )
        y += 20
        self.reward = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Avg Reward", "0.00"
        )

    def resize(self, rect: pygame.Rect) -> None:
        self.bg.set_rect(rect)
        self._build(rect)

    def update_data(
        self,
        steps: int = 0,
        best: str = "—",
        improved: str = "—",
        avg_reward: float = 0.0,
    ) -> None:
        self.steps.set_value(str(steps))
        self.best.set_value(best[:14])
        self.improved.set_value(improved[:14])
        self.reward.set_value(f"{avg_reward:.2f}")

    def draw(self, surface: pygame.Surface) -> None:
        self.bg.draw(surface)
        self.steps.draw(surface)
        self.best.draw(surface)
        self.improved.draw(surface)
        self.reward.draw(surface)


class LandmarkSummaryPanel:
    def __init__(self, rect: pygame.Rect) -> None:
        self.bg = PanelBackground(rect, title="TOP LANDMARKS")
        self.rect = rect
        self._entries: List[dict] = []
        self._font = pygame.font.SysFont("Segoe UI", 12)

    def resize(self, rect: pygame.Rect) -> None:
        self.bg.set_rect(rect)
        self.rect = rect

    def update_data(self, landmarks: Optional[List[dict]] = None) -> None:
        self._entries = (landmarks or [])[:5]

    def draw(self, surface: pygame.Surface) -> None:
        self.bg.draw(surface)
        y = self.rect.y + 30
        for i, e in enumerate(self._entries):
            name = str(e.get("name", "?"))[:12]
            rel = float(e.get("reliability", 0))
            trust = str(e.get("trust_level", ""))[:8]
            line = f"{i + 1}. {name}  {rel:.2f}  {trust}"
            color = (46, 204, 113) if rel >= 0.7 else (241, 196, 15) if rel >= 0.4 else (231, 76, 60)
            surf = self._font.render(line, True, color)
            surface.blit(surf, (self.rect.x + 12, y))
            y += 18


class DecisionPanel:
    def __init__(self, rect: pygame.Rect) -> None:
        self.bg = PanelBackground(rect, title="DECISION")
        self._build(rect)

    def _build(self, rect: pygame.Rect) -> None:
        pad = 12
        y = rect.y + 30
        self.selected = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Selected", "—"
        )
        y += 20
        self.score = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Score", "—"
        )
        y += 20
        self.rank = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Rank", "—"
        )
        y += 20
        self.reason = Label(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 36),
            "", font_size=11, color=(160, 170, 185),
        )

    def resize(self, rect: pygame.Rect) -> None:
        self.bg.set_rect(rect)
        self._build(rect)

    def update_data(
        self,
        selected: str = "—",
        score: float = 0.0,
        rank: int = 0,
        reason: str = "",
    ) -> None:
        self.selected.set_value(selected[:14])
        self.score.set_value(f"{score:.3f}" if score else "—")
        self.rank.set_value(f"#{rank}" if rank else "—")
        self.reason.set_text(reason[:40])

    def draw(self, surface: pygame.Surface) -> None:
        self.bg.draw(surface)
        self.selected.draw(surface)
        self.score.draw(surface)
        self.rank.draw(surface)
        self.reason.draw(surface)
