"""
Simple waypoint path planner with optional smoothing.
Produces straight-line and lightly smoothed paths suitable for
differential-drive robots inside the indoor map.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from utils.geometry import Point, distance, lerp_point


class PathPlanner:
    """
    Generates ordered waypoints from a start pose to a goal.
    Future phases can replace the internal planner with A* / RRT*
    while keeping the same public interface.
    """

    def __init__(
        self,
        waypoint_spacing: float = 80.0,
        smoothing_iterations: int = 2,
        smoothing_weight: float = 0.35,
    ) -> None:
        self.waypoint_spacing = waypoint_spacing
        self.smoothing_iterations = smoothing_iterations
        self.smoothing_weight = smoothing_weight

    def plan(
        self,
        start: Point,
        goal: Point,
        obstacles: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    ) -> List[Point]:
        """
        Produce a list of waypoints from start to goal.
        Currently uses straight-line interpolation with optional
        light smoothing. Obstacle awareness is prepared but not
        fully reactive (left for future navigation upgrades).
        """
        dist = distance(start, goal)
        if dist < 5.0:
            return [goal]

        num_segments = max(1, int(math.ceil(dist / self.waypoint_spacing)))
        waypoints: List[Point] = []
        for i in range(1, num_segments + 1):
            t = i / num_segments
            waypoints.append(lerp_point(start, goal, t))

        if self.smoothing_iterations > 0 and len(waypoints) > 2:
            waypoints = self._smooth(waypoints)

        # Ensure exact goal is the final point
        if distance(waypoints[-1], goal) > 1.0:
            waypoints.append(goal)
        else:
            waypoints[-1] = goal

        return waypoints

    def plan_via_points(
        self,
        start: Point,
        via: Sequence[Point],
        goal: Point,
    ) -> List[Point]:
        """Plan a path that must pass through intermediate via-points."""
        path: List[Point] = []
        current = start
        for point in via:
            segment = self.plan(current, point)
            path.extend(segment)
            current = point
        final = self.plan(current, goal)
        path.extend(final)
        return path

    def _smooth(self, points: List[Point]) -> List[Point]:
        """Simple Laplacian-style path smoothing."""
        if len(points) < 3:
            return points

        result = list(points)
        w = self.smoothing_weight
        for _ in range(self.smoothing_iterations):
            new_pts = [result[0]]
            for i in range(1, len(result) - 1):
                px = (1.0 - w) * result[i][0] + w * 0.5 * (result[i - 1][0] + result[i + 1][0])
                py = (1.0 - w) * result[i][1] + w * 0.5 * (result[i - 1][1] + result[i + 1][1])
                new_pts.append((px, py))
            new_pts.append(result[-1])
            result = new_pts
        return result

    def path_length(self, path: Sequence[Point]) -> float:
        """Total Euclidean length of a waypoint list."""
        if len(path) < 2:
            return 0.0
        total = 0.0
        for i in range(1, len(path)):
            total += distance(path[i - 1], path[i])
        return total

    def resample(
        self,
        path: Sequence[Point],
        spacing: float,
    ) -> List[Point]:
        """Re-sample an existing path at approximately constant spacing."""
        if len(path) < 2:
            return list(path)

        result: List[Point] = [path[0]]
        accumulated = 0.0
        for i in range(1, len(path)):
            seg_len = distance(path[i - 1], path[i])
            if seg_len < 1e-6:
                continue
            direction = (
                (path[i][0] - path[i - 1][0]) / seg_len,
                (path[i][1] - path[i - 1][1]) / seg_len,
            )
            while accumulated + seg_len >= spacing:
                step = spacing - accumulated
                new_pt = (
                    path[i - 1][0] + direction[0] * step,
                    path[i - 1][1] + direction[1] * step,
                )
                result.append(new_pt)
                seg_len -= step
                accumulated = 0.0
                # Advance the segment origin
                path = list(path)
                path[i - 1] = new_pt
            accumulated += seg_len
        if distance(result[-1], path[-1]) > 1.0:
            result.append(path[-1])
        return result
