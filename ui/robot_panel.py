"""
Robot status and localization panels.
"""

from __future__ import annotations

from typing import Tuple

import pygame

from ui.widgets import Label, PanelBackground, ProgressBar, StatusIndicator, ValueBox


class RobotPanel:
    def __init__(self, rect: pygame.Rect) -> None:
        self.bg = PanelBackground(rect, title="ROBOT")
        self._build(rect)

    def _build(self, rect: pygame.Rect) -> None:
        pad = 12
        y = rect.y + 30
        self.name = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Name", "EADR-1"
        )
        y += 20
        self.state = StatusIndicator(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "IDLE"
        )
        y += 22
        self.velocity = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Velocity", "0.0"
        )
        y += 20
        self.heading = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Heading", "0.00"
        )
        y += 20
        self.battery = ProgressBar(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 14), 100.0,
            color=(46, 204, 113),
        )
        y += 22
        self.goal = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Goal", "—"
        )

    def resize(self, rect: pygame.Rect) -> None:
        self.bg.set_rect(rect)
        self._build(rect)

    def update_data(
        self,
        name: str = "EADR-1",
        state: str = "IDLE",
        velocity: float = 0.0,
        heading: float = 0.0,
        battery: float = 100.0,
        goal: str = "—",
        dt: float = 0.016,
    ) -> None:
        self.name.set_value(name)
        color = (46, 204, 113)
        if state in ("NAVIGATING", "MOVING"):
            color = (56, 132, 255)
        elif state in ("RECOVERING",):
            color = (155, 89, 182)
        elif state in ("EMERGENCY_STOP", "STOPPED"):
            color = (231, 76, 60)
        self.state.set(state, color)
        self.velocity.set_value(f"{velocity:.1f}")
        self.heading.set_value(f"{heading:.2f}")
        bat_color = (46, 204, 113) if battery > 40 else (243, 156, 18) if battery > 15 else (231, 76, 60)
        self.battery.set_value(battery, bat_color)
        self.battery.update(dt)
        self.goal.set_value(goal[:14])

    def draw(self, surface: pygame.Surface) -> None:
        self.bg.draw(surface)
        self.name.draw(surface)
        self.state.draw(surface)
        self.velocity.draw(surface)
        self.heading.draw(surface)
        self.battery.draw(surface)
        self.goal.draw(surface)


class LocalizationPanel:
    def __init__(self, rect: pygame.Rect) -> None:
        self.bg = PanelBackground(rect, title="LOCALIZATION")
        self._build(rect)

    def _build(self, rect: pygame.Rect) -> None:
        pad = 12
        y = rect.y + 30
        self.true_pos = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "True", "0, 0"
        )
        y += 20
        self.est_pos = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Estimated", "0, 0"
        )
        y += 20
        self.pos_err = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Pos Error", "0.0"
        )
        y += 20
        self.head_err = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Head Error", "0.00"
        )
        y += 20
        self.uncertainty = ValueBox(
            pygame.Rect(rect.x + pad, y, rect.width - pad * 2, 18), "Uncertainty", "0.0"
        )

    def resize(self, rect: pygame.Rect) -> None:
        self.bg.set_rect(rect)
        self._build(rect)

    def update_data(
        self,
        true_xy: Tuple[float, float] = (0.0, 0.0),
        est_xy: Tuple[float, float] = (0.0, 0.0),
        pos_error: float = 0.0,
        head_error: float = 0.0,
        uncertainty: float = 0.0,
    ) -> None:
        self.true_pos.set_value(f"{true_xy[0]:.0f}, {true_xy[1]:.0f}")
        self.est_pos.set_value(f"{est_xy[0]:.0f}, {est_xy[1]:.0f}")
        self.pos_err.set_value(f"{pos_error:.1f}")
        self.head_err.set_value(f"{head_error:.3f}")
        self.uncertainty.set_value(f"{uncertainty:.1f}")

    def draw(self, surface: pygame.Surface) -> None:
        self.bg.draw(surface)
        self.true_pos.draw(surface)
        self.est_pos.draw(surface)
        self.pos_err.draw(surface)
        self.head_err.draw(surface)
        self.uncertainty.draw(surface)
