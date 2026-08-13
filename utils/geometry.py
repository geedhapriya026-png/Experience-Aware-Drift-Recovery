"""
Reusable geometry utilities for robotics simulation.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]
Rect = Tuple[float, float, float, float]  # x, y, w, h


def distance(p1: Point, p2: Point) -> float:
    """Euclidean distance between two points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def distance_squared(p1: Point, p2: Point) -> float:
    """Squared Euclidean distance."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return dx * dx + dy * dy


def angle_between(p1: Point, p2: Point) -> float:
    """Angle in radians from p1 to p2."""
    return math.atan2(p2[1] - p1[1], p2[0] - p1[0])


def normalize_angle(angle: float) -> float:
    """Normalize angle to [-pi, pi]."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def normalize_vector(vx: float, vy: float) -> Point:
    """Return unit vector. Returns (0, 0) for zero-length input."""
    length = math.hypot(vx, vy)
    if length < 1e-12:
        return 0.0, 0.0
    return vx / length, vy / length


def rotate_point(point: Point, origin: Point, angle: float) -> Point:
    """Rotate a point around an origin by angle (radians)."""
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    dx = point[0] - origin[0]
    dy = point[1] - origin[1]
    rx = origin[0] + dx * cos_a - dy * sin_a
    ry = origin[1] + dx * sin_a + dy * cos_a
    return rx, ry


def clamp_point_to_rect(point: Point, rect: Rect) -> Point:
    """Clamp a point to lie inside a rectangle (x, y, w, h)."""
    x, y, w, h = rect
    return (
        max(x, min(point[0], x + w)),
        max(y, min(point[1], y + h)),
    )


def point_in_rect(point: Point, rect: Rect) -> bool:
    """Test whether a point lies inside an axis-aligned rectangle."""
    x, y, w, h = rect
    return x <= point[0] <= x + w and y <= point[1] <= y + h


def point_in_circle(point: Point, center: Point, radius: float) -> bool:
    """Test whether a point lies inside a circle."""
    return distance_squared(point, center) <= radius * radius


def rect_intersects_rect(a: Rect, b: Rect) -> bool:
    """Axis-aligned rectangle intersection test."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def circle_intersects_rect(center: Point, radius: float, rect: Rect) -> bool:
    """Circle vs axis-aligned rectangle intersection."""
    x, y, w, h = rect
    nearest_x = max(x, min(center[0], x + w))
    nearest_y = max(y, min(center[1], y + h))
    return distance_squared(center, (nearest_x, nearest_y)) <= radius * radius


def circle_intersects_circle(
    c1: Point, r1: float, c2: Point, r2: float
) -> bool:
    """Circle vs circle intersection."""
    return distance(c1, c2) <= (r1 + r2)


def line_intersects_line(
    p1: Point, p2: Point, p3: Point, p4: Point
) -> Optional[Point]:
    """
    Return intersection point of two line segments, or None if they do not intersect.
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-12:
        return None

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom

    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        ix = x1 + t * (x2 - x1)
        iy = y1 + t * (y2 - y1)
        return ix, iy
    return None


def line_intersects_rect(p1: Point, p2: Point, rect: Rect) -> bool:
    """Test whether a line segment intersects an axis-aligned rectangle."""
    x, y, w, h = rect
    if point_in_rect(p1, rect) or point_in_rect(p2, rect):
        return True
    corners = [
        (x, y),
        (x + w, y),
        (x + w, y + h),
        (x, y + h),
    ]
    edges = [
        (corners[0], corners[1]),
        (corners[1], corners[2]),
        (corners[2], corners[3]),
        (corners[3], corners[0]),
    ]
    for e1, e2 in edges:
        if line_intersects_line(p1, p2, e1, e2) is not None:
            return True
    return False


def expand_rect(rect: Rect, margin: float) -> Rect:
    """Expand a rectangle by a uniform margin on all sides."""
    x, y, w, h = rect
    return x - margin, y - margin, w + 2.0 * margin, h + 2.0 * margin


def rect_center(rect: Rect) -> Point:
    """Return the center point of a rectangle."""
    x, y, w, h = rect
    return x + w * 0.5, y + h * 0.5


def closest_point_on_rect(point: Point, rect: Rect) -> Point:
    """Return the closest point on the boundary or interior of a rect to the given point."""
    x, y, w, h = rect
    return (
        max(x, min(point[0], x + w)),
        max(y, min(point[1], y + h)),
    )


def vector_length(vx: float, vy: float) -> float:
    return math.hypot(vx, vy)


def lerp_point(a: Point, b: Point, t: float) -> Point:
    """Linear interpolation between two points."""
    t = max(0.0, min(1.0, t))
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
