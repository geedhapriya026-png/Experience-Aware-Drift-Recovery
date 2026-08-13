"""
Motion controller providing velocity, heading and waypoint tracking
for a differential-drive robot.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

from utils.geometry import Point, angle_between, distance, normalize_angle


class MotionController:
    """
    Cascaded controller:
    - Outer loop: waypoint / heading
    - Inner loop: linear & angular velocity with acceleration limits
      (handled by kinematics)
    """

    def __init__(
        self,
        linear_gain: float = 1.2,
        angular_gain: float = 3.5,
        waypoint_tolerance: float = 22.0,
        heading_tolerance: float = 0.12,
        slow_down_distance: float = 90.0,
        max_linear_speed: float = 120.0,
        max_angular_speed: float = 2.5,
        min_linear_speed: float = 15.0,
    ) -> None:
        self.linear_gain = linear_gain
        self.angular_gain = angular_gain
        self.waypoint_tolerance = waypoint_tolerance
        self.heading_tolerance = heading_tolerance
        self.slow_down_distance = slow_down_distance
        self.max_linear_speed = max_linear_speed
        self.max_angular_speed = max_angular_speed
        self.min_linear_speed = min_linear_speed

    def compute_velocity_commands(
        self,
        current_pose: Tuple[float, float, float],
        target: Point,
        final_goal: bool = False,
    ) -> Tuple[float, float]:
        """
        Compute (linear_velocity, angular_velocity) commands to approach target.
        current_pose = (x, y, heading)
        """
        x, y, heading = current_pose
        dx = target[0] - x
        dy = target[1] - y
        dist = math.hypot(dx, dy)

        if dist < self.waypoint_tolerance:
            return 0.0, 0.0

        desired_heading = math.atan2(dy, dx)
        heading_error = normalize_angle(desired_heading - heading)

        # Angular command
        angular = self.angular_gain * heading_error
        angular = max(-self.max_angular_speed, min(self.max_angular_speed, angular))

        # If heading error is large, prioritise turning
        if abs(heading_error) > 0.6:
            linear = 0.0
        else:
            # Linear speed proportional to distance, reduced by heading error
            speed_scale = max(0.0, 1.0 - abs(heading_error) / math.pi)
            desired_speed = self.linear_gain * dist * speed_scale

            # Slow-down near final goal
            if final_goal and dist < self.slow_down_distance:
                desired_speed *= dist / self.slow_down_distance

            desired_speed = max(self.min_linear_speed, min(self.max_linear_speed, desired_speed))
            linear = desired_speed

        return linear, angular

    def compute_heading_command(
        self,
        current_heading: float,
        desired_heading: float,
    ) -> float:
        """Pure rotation command toward a desired absolute heading."""
        error = normalize_angle(desired_heading - current_heading)
        angular = self.angular_gain * error
        return max(-self.max_angular_speed, min(self.max_angular_speed, angular))

    def is_heading_aligned(
        self,
        current_heading: float,
        desired_heading: float,
    ) -> bool:
        error = abs(normalize_angle(desired_heading - current_heading))
        return error <= self.heading_tolerance

    def is_at_waypoint(
        self,
        current: Point,
        waypoint: Point,
        tolerance: Optional[float] = None,
    ) -> bool:
        tol = tolerance if tolerance is not None else self.waypoint_tolerance
        return distance(current, waypoint) <= tol

    def required_heading(self, current: Point, target: Point) -> float:
        return angle_between(current, target)
