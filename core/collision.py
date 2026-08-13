"""
Reusable collision detection system for the indoor map engine.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from utils.geometry import (
    Point,
    Rect,
    circle_intersects_circle,
    circle_intersects_rect,
    distance,
    distance_squared,
    point_in_circle,
    point_in_rect,
    rect_intersects_rect,
)


class CollisionSystem:
    """
    Central collision utility used by the map, robot navigation and recovery modules.
    All methods are static / pure for easy reuse.
    """

    @staticmethod
    def rect_vs_rect(a: Rect, b: Rect) -> bool:
        return rect_intersects_rect(a, b)

    @staticmethod
    def circle_vs_rect(center: Point, radius: float, rect: Rect) -> bool:
        return circle_intersects_rect(center, radius, rect)

    @staticmethod
    def circle_vs_circle(c1: Point, r1: float, c2: Point, r2: float) -> bool:
        return circle_intersects_circle(c1, r1, c2, r2)

    @staticmethod
    def point_vs_rect(point: Point, rect: Rect) -> bool:
        return point_in_rect(point, rect)

    @staticmethod
    def point_vs_circle(point: Point, center: Point, radius: float) -> bool:
        return point_in_circle(point, center, radius)

    @staticmethod
    def robot_vs_wall(
        robot_pos: Point,
        robot_radius: float,
        wall_rect: Rect,
    ) -> bool:
        """Circle (robot) against axis-aligned wall rectangle."""
        return circle_intersects_rect(robot_pos, robot_radius, wall_rect)

    @staticmethod
    def robot_vs_obstacle(
        robot_pos: Point,
        robot_radius: float,
        obstacle_rect: Rect,
    ) -> bool:
        """Circle (robot) against obstacle rectangle."""
        return circle_intersects_rect(robot_pos, robot_radius, obstacle_rect)

    @staticmethod
    def robot_vs_any_wall(
        robot_pos: Point,
        robot_radius: float,
        walls: Sequence[Rect],
    ) -> bool:
        for wall in walls:
            if circle_intersects_rect(robot_pos, robot_radius, wall):
                return True
        return False

    @staticmethod
    def robot_vs_any_obstacle(
        robot_pos: Point,
        robot_radius: float,
        obstacles: Sequence[Rect],
    ) -> bool:
        for obs in obstacles:
            if circle_intersects_rect(robot_pos, robot_radius, obs):
                return True
        return False

    @staticmethod
    def is_position_free(
        position: Point,
        robot_radius: float,
        walls: Sequence[Rect],
        obstacles: Sequence[Rect],
        margin: float = 2.0,
    ) -> bool:
        """
        Return True if a robot of given radius can occupy the position
        without colliding with walls or obstacles.
        """
        effective_radius = robot_radius + margin
        if CollisionSystem.robot_vs_any_wall(position, effective_radius, walls):
            return False
        if CollisionSystem.robot_vs_any_obstacle(position, effective_radius, obstacles):
            return False
        return True

    @staticmethod
    def nearest_collision_distance(
        position: Point,
        walls: Sequence[Rect],
        obstacles: Sequence[Rect],
    ) -> float:
        """
        Approximate distance from position to the nearest wall or obstacle surface.
        Returns a large value when nothing is nearby.
        """
        min_dist = 1e9
        for rect in list(walls) + list(obstacles):
            x, y, w, h = rect
            nearest_x = max(x, min(position[0], x + w))
            nearest_y = max(y, min(position[1], y + h))
            d = distance(position, (nearest_x, nearest_y))
            if d < min_dist:
                min_dist = d
        return min_dist

    @staticmethod
    def resolve_circle_rect(
        center: Point,
        radius: float,
        rect: Rect,
    ) -> Point:
        """
        Push a circle out of a rectangle along the shortest axis.
        Returns the corrected center position.
        """
        if not circle_intersects_rect(center, radius, rect):
            return center

        x, y, w, h = rect
        cx, cy = center

        # Distances to each side
        left = cx - x
        right = (x + w) - cx
        top = cy - y
        bottom = (y + h) - cy

        min_pen = min(left, right, top, bottom)

        if min_pen == left:
            return x - radius, cy
        if min_pen == right:
            return x + w + radius, cy
        if min_pen == top:
            return cx, y - radius
        return cx, y + h + radius
