"""
Realistic wheel-odometry simulation for a differential-drive robot.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class OdometryMeasurement:
    """Single odometry reading."""
    linear_displacement: float
    angular_displacement: float
    linear_velocity: float
    angular_velocity: float
    distance_travelled: float
    timestamp: float
    left_wheel_ticks: int
    right_wheel_ticks: int


class WheelOdometry:
    """
    Simulates wheel encoders and integrates body motion into an
    odometric pose. Noise can be added later by the drift module;
    for now the measurement is nearly perfect with only tiny sensor noise.
    """

    def __init__(
        self,
        wheel_radius: float = 0.05,
        wheel_base: float = 0.30,
        ticks_per_revolution: int = 360,
        noise_std_linear: float = 0.002,
        noise_std_angular: float = 0.001,
        seed: Optional[int] = None,
    ) -> None:
        self.wheel_radius = wheel_radius
        self.wheel_base = wheel_base
        self.ticks_per_revolution = ticks_per_revolution
        self.noise_std_linear = noise_std_linear
        self.noise_std_angular = noise_std_angular
        self._rng = np.random.default_rng(seed)

        self.x: float = 0.0
        self.y: float = 0.0
        self.heading: float = 0.0
        self.total_distance: float = 0.0
        self.left_ticks: int = 0
        self.right_ticks: int = 0
        self._last_timestamp: float = time.perf_counter()
        self._last_true_x: float = 0.0
        self._last_true_y: float = 0.0
        self._last_true_heading: float = 0.0

    def reset(self, x: float = 0.0, y: float = 0.0, heading: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.heading = heading
        self.total_distance = 0.0
        self.left_ticks = 0
        self.right_ticks = 0
        self._last_timestamp = time.perf_counter()
        self._last_true_x = x
        self._last_true_y = y
        self._last_true_heading = heading

    def update(
        self,
        true_x: float,
        true_y: float,
        true_heading: float,
        true_linear_vel: float,
        true_angular_vel: float,
    ) -> OdometryMeasurement:
        """
        Produce an odometry measurement from the true motion that occurred
        since the previous call. Tiny Gaussian noise is added to simulate
        encoder quantization / slip at a minimal level.
        """
        now = time.perf_counter()
        dt = max(1e-6, now - self._last_timestamp)
        self._last_timestamp = now

        dx = true_x - self._last_true_x
        dy = true_y - self._last_true_y
        dheading = self._normalize(true_heading - self._last_true_heading)

        linear_disp = math.hypot(dx, dy)
        # Preserve sign of forward motion
        if true_linear_vel < 0:
            linear_disp = -linear_disp

        # Minimal sensor noise (drift module will increase this later)
        linear_noise = float(self._rng.normal(0.0, self.noise_std_linear))
        angular_noise = float(self._rng.normal(0.0, self.noise_std_angular))

        measured_linear = linear_disp + linear_noise
        measured_angular = dheading + angular_noise

        # Integrate into odometric frame
        if abs(measured_angular) < 1e-9:
            self.x += measured_linear * math.cos(self.heading)
            self.y += measured_linear * math.sin(self.heading)
        else:
            self.x += (measured_linear / measured_angular) * (
                math.sin(self.heading + measured_angular) - math.sin(self.heading)
            )
            self.y -= (measured_linear / measured_angular) * (
                math.cos(self.heading + measured_angular) - math.cos(self.heading)
            )
        self.heading = self._normalize(self.heading + measured_angular)
        self.total_distance += abs(measured_linear)

        # Simulated encoder ticks
        left_dist = measured_linear - measured_angular * self.wheel_base * 0.5
        right_dist = measured_linear + measured_angular * self.wheel_base * 0.5
        tick_scale = self.ticks_per_revolution / (2.0 * math.pi * self.wheel_radius)
        d_left = int(round(left_dist * tick_scale))
        d_right = int(round(right_dist * tick_scale))
        self.left_ticks += d_left
        self.right_ticks += d_right

        self._last_true_x = true_x
        self._last_true_y = true_y
        self._last_true_heading = true_heading

        return OdometryMeasurement(
            linear_displacement=measured_linear,
            angular_displacement=measured_angular,
            linear_velocity=measured_linear / dt,
            angular_velocity=measured_angular / dt,
            distance_travelled=self.total_distance,
            timestamp=now,
            left_wheel_ticks=self.left_ticks,
            right_wheel_ticks=self.right_ticks,
        )

    @property
    def pose(self) -> Tuple[float, float, float]:
        return self.x, self.y, self.heading

    @staticmethod
    def _normalize(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))
