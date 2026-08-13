"""
General-purpose helper utilities used across the application.
"""

from __future__ import annotations

import math
import time
from typing import Tuple

import pygame


def clamp(value: float, min_value: float, max_value: float) -> float:
    """Clamp a value between min_value and max_value."""
    return max(min_value, min(value, max_value))


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation between a and b by factor t (0..1)."""
    return a + (b - a) * clamp(t, 0.0, 1.0)


def inverse_lerp(a: float, b: float, value: float) -> float:
    """Return the interpolation factor of value between a and b."""
    if abs(b - a) < 1e-9:
        return 0.0
    return clamp((value - a) / (b - a), 0.0, 1.0)


def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Euclidean distance between two 2-D points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def distance_squared(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Squared Euclidean distance (avoids sqrt when only comparison is needed)."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return dx * dx + dy * dy


def angle_between(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Angle in radians from p1 to p2."""
    return math.atan2(p2[1] - p1[1], p2[0] - p1[0])


def normalize_angle(angle: float) -> float:
    """Normalize an angle to the range [-pi, pi]."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def angle_difference(a: float, b: float) -> float:
    """Smallest signed difference between two angles (radians)."""
    return normalize_angle(b - a)


def degrees_to_radians(degrees: float) -> float:
    return math.radians(degrees)


def radians_to_degrees(radians: float) -> float:
    return math.degrees(radians)


def world_to_screen(
    world_x: float,
    world_y: float,
    camera_x: float,
    camera_y: float,
    scale: float,
    screen_center: Tuple[int, int],
) -> Tuple[int, int]:
    """Convert world coordinates to screen coordinates."""
    sx = int((world_x - camera_x) * scale + screen_center[0])
    sy = int((world_y - camera_y) * scale + screen_center[1])
    return sx, sy


def screen_to_world(
    screen_x: int,
    screen_y: int,
    camera_x: float,
    camera_y: float,
    scale: float,
    screen_center: Tuple[int, int],
) -> Tuple[float, float]:
    """Convert screen coordinates to world coordinates."""
    wx = (screen_x - screen_center[0]) / scale + camera_x
    wy = (screen_y - screen_center[1]) / scale + camera_y
    return wx, wy


def color_lerp(
    color_a: Tuple[int, int, int] | Tuple[int, int, int, int],
    color_b: Tuple[int, int, int] | Tuple[int, int, int, int],
    t: float,
) -> Tuple[int, ...]:
    """Interpolate between two RGB(A) colors."""
    t = clamp(t, 0.0, 1.0)
    result = []
    length = min(len(color_a), len(color_b))
    for i in range(length):
        result.append(int(lerp(color_a[i], color_b[i], t)))
    return tuple(result)


def now_ms() -> int:
    """Current time in milliseconds."""
    return int(time.time() * 1000)


def elapsed_ms(start_ms: int) -> int:
    """Milliseconds elapsed since start_ms."""
    return now_ms() - start_ms


def format_fps(fps: float) -> str:
    """Format FPS value for display."""
    return f"{fps:.1f}"


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Division that returns default when denominator is near zero."""
    if abs(denominator) < 1e-12:
        return default
    return numerator / denominator


def point_in_rect(point: Tuple[int, int], rect: pygame.Rect) -> bool:
    """Check whether a point lies inside a pygame.Rect."""
    return rect.collidepoint(point)
