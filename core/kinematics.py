"""
Differential-drive kinematics for an indoor mobile robot.
Provides frame-independent motion integration with acceleration limits.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


class DifferentialDriveKinematics:
    """
    Classic differential-drive model used by TurtleBot-class robots.
    Integrates linear and angular velocities into pose updates.
    """

    def __init__(
        self,
        wheel_base: float = 0.30,
        max_linear_speed: float = 120.0,
        max_angular_speed: float = 2.5,
        max_linear_accel: float = 80.0,
        max_angular_accel: float = 4.0,
    ) -> None:
        self.wheel_base = wheel_base
        self.max_linear_speed = max_linear_speed
        self.max_angular_speed = max_angular_speed
        self.max_linear_accel = max_linear_accel
        self.max_angular_accel = max_angular_accel

        self.linear_velocity: float = 0.0
        self.angular_velocity: float = 0.0

    def set_velocity_commands(
        self,
        target_linear: float,
        target_angular: float,
        dt: float,
    ) -> None:
        """
        Apply acceleration-limited velocity commands.
        target_linear  – desired forward speed (world units / s)
        target_angular – desired yaw rate (rad / s)
        """
        target_linear = float(np.clip(target_linear, -self.max_linear_speed, self.max_linear_speed))
        target_angular = float(np.clip(target_angular, -self.max_angular_speed, self.max_angular_speed))

        # Linear acceleration limiting
        lin_diff = target_linear - self.linear_velocity
        max_lin_delta = self.max_linear_accel * dt
        if abs(lin_diff) > max_lin_delta:
            lin_diff = math.copysign(max_lin_delta, lin_diff)
        self.linear_velocity += lin_diff

        # Angular acceleration limiting
        ang_diff = target_angular - self.angular_velocity
        max_ang_delta = self.max_angular_accel * dt
        if abs(ang_diff) > max_ang_delta:
            ang_diff = math.copysign(max_ang_delta, ang_diff)
        self.angular_velocity += ang_diff

    def integrate(
        self,
        x: float,
        y: float,
        heading: float,
        dt: float,
    ) -> Tuple[float, float, float]:
        """
        Integrate the current body velocities over dt and return the new pose.
        Uses the exact unicycle integration for constant velocities over the step.
        """
        v = self.linear_velocity
        w = self.angular_velocity

        if abs(w) < 1e-6:
            # Pure translation
            new_x = x + v * math.cos(heading) * dt
            new_y = y + v * math.sin(heading) * dt
            new_heading = heading
        else:
            # Arc motion
            new_heading = heading + w * dt
            new_x = x + (v / w) * (math.sin(new_heading) - math.sin(heading))
            new_y = y - (v / w) * (math.cos(new_heading) - math.cos(heading))

        # Normalize heading to [-pi, pi]
        new_heading = math.atan2(math.sin(new_heading), math.cos(new_heading))
        return new_x, new_y, new_heading

    def stop(self) -> None:
        """Immediately zero all velocities."""
        self.linear_velocity = 0.0
        self.angular_velocity = 0.0

    def get_wheel_speeds(self) -> Tuple[float, float]:
        """
        Convert body velocities to left / right wheel speeds.
        Useful for future visualization or low-level control.
        """
        v = self.linear_velocity
        w = self.angular_velocity
        left = v - w * self.wheel_base * 0.5
        right = v + w * self.wheel_base * 0.5
        return left, right

    @property
    def speed(self) -> float:
        return abs(self.linear_velocity)
