"""
Dashboard layout calculator – computes panel rectangles from window size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pygame


@dataclass
class LayoutRects:
    """All major regions of the dashboard."""
    top_bar: pygame.Rect
    left_sidebar: pygame.Rect
    center: pygame.Rect
    right_sidebar: pygame.Rect
    bottom_bar: pygame.Rect
    # Sub-panels inside left sidebar
    robot_panel: pygame.Rect
    localization_panel: pygame.Rect
    confidence_panel: pygame.Rect
    drift_panel: pygame.Rect
    recovery_panel: pygame.Rect
    # Sub-panels inside right sidebar
    learning_panel: pygame.Rect
    landmark_panel: pygame.Rect
    decision_panel: pygame.Rect
    simulation_panel: pygame.Rect


class DashboardLayout:
    """
    Computes a responsive layout given the current window size.
    """

    TOP_H = 44
    BOTTOM_H = 30
    LEFT_W = 240
    RIGHT_W = 260
    MARGIN = 8
    GAP = 6

    def compute(self, width: int, height: int) -> LayoutRects:
        top = pygame.Rect(0, 0, width, self.TOP_H)
        bottom = pygame.Rect(0, height - self.BOTTOM_H, width, self.BOTTOM_H)

        content_top = self.TOP_H + self.MARGIN
        content_h = height - self.TOP_H - self.BOTTOM_H - self.MARGIN * 2

        left = pygame.Rect(self.MARGIN, content_top, self.LEFT_W, content_h)
        right = pygame.Rect(
            width - self.RIGHT_W - self.MARGIN, content_top, self.RIGHT_W, content_h
        )
        center = pygame.Rect(
            self.MARGIN + self.LEFT_W + self.GAP,
            content_top,
            width - self.LEFT_W - self.RIGHT_W - self.MARGIN * 2 - self.GAP * 2,
            content_h,
        )

        # Left sub-panels (5 equal-ish rows)
        lh = (content_h - self.GAP * 4) // 5
        ly = content_top
        robot = pygame.Rect(left.x, ly, left.width, lh)
        ly += lh + self.GAP
        loc = pygame.Rect(left.x, ly, left.width, lh)
        ly += lh + self.GAP
        conf = pygame.Rect(left.x, ly, left.width, lh)
        ly += lh + self.GAP
        drift = pygame.Rect(left.x, ly, left.width, lh)
        ly += lh + self.GAP
        recovery = pygame.Rect(left.x, ly, left.width, content_h - (ly - content_top))

        # Right sub-panels (4 rows)
        rh = (content_h - self.GAP * 3) // 4
        ry = content_top
        learning = pygame.Rect(right.x, ry, right.width, rh)
        ry += rh + self.GAP
        landmark = pygame.Rect(right.x, ry, right.width, rh)
        ry += rh + self.GAP
        decision = pygame.Rect(right.x, ry, right.width, rh)
        ry += rh + self.GAP
        sim = pygame.Rect(right.x, ry, right.width, content_h - (ry - content_top))

        return LayoutRects(
            top_bar=top,
            left_sidebar=left,
            center=center,
            right_sidebar=right,
            bottom_bar=bottom,
            robot_panel=robot,
            localization_panel=loc,
            confidence_panel=conf,
            drift_panel=drift,
            recovery_panel=recovery,
            learning_panel=learning,
            landmark_panel=landmark,
            decision_panel=decision,
            simulation_panel=sim,
        )
