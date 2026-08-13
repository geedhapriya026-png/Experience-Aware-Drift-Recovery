"""
Pose estimator that fuses odometry and optional absolute measurements
into a continuous estimated pose.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

from core.odometry import OdometryMeasurement, WheelOdometry
from core.uncertainty import PoseUncertainty


class PoseEstimator:
    """
    Maintains the estimated robot pose.
    Primary update source is wheel odometry; absolute corrections
    (landmarks, etc.) can be applied when available.
    """

    def __init__(
        self,
        initial_x: float = 0.0,
        initial_y: float = 0.0,
        initial_heading: float = 0.0,
    ) -> None:
        self.x: float = initial_x
        self.y: float = initial_y
        self.heading: float = initial_heading
        self.linear_velocity: float = 0.0
        self.angular_velocity: float = 0.0
        self.timestamp: float = 0.0

        self.odometry = WheelOdometry()
        self.odometry.reset(initial_x, initial_y, initial_heading)
        self.uncertainty = PoseUncertainty()

    def reset(self, x: float, y: float, heading: float) -> None:
        self.x = x
        self.y = y
        self.heading = heading
        self.linear_velocity = 0.0
        self.angular_velocity = 0.0
        self.odometry.reset(x, y, heading)
        self.uncertainty.reset()

    def update_from_odometry(
        self,
        true_x: float,
        true_y: float,
        true_heading: float,
        true_linear_vel: float,
        true_angular_vel: float,
        dt: float,
    ) -> OdometryMeasurement:
        """
        Advance the estimated pose using simulated wheel odometry
        derived from the true motion. Returns the raw odometry measurement.
        """
        measurement = self.odometry.update(
            true_x, true_y, true_heading, true_linear_vel, true_angular_vel
        )

        # Estimated pose follows the odometric integration
        self.x, self.y, self.heading = self.odometry.pose
        self.linear_velocity = measurement.linear_velocity
        self.angular_velocity = measurement.angular_velocity
        self.timestamp = measurement.timestamp

        self.uncertainty.predict(dt, linear_vel=true_linear_vel)
        return measurement

    def apply_absolute_correction(
        self,
        measured_x: float,
        measured_y: float,
        measured_heading: Optional[float] = None,
        position_std: float = 3.0,
        heading_std: float = 0.05,
    ) -> None:
        """
        Fuse an absolute pose measurement (e.g. from a landmark fix).
        Simple complementary blend weighted by current uncertainty.
        """
        # Position fusion
        w = self.uncertainty.position_uncertainty
        alpha = w / (w + position_std + 1e-6)
        self.x = (1.0 - alpha) * self.x + alpha * measured_x
        self.y = (1.0 - alpha) * self.y + alpha * measured_y
        self.uncertainty.update_position(position_std)

        if measured_heading is not None:
            # Heading fusion (circular)
            err = self._normalize(measured_heading - self.heading)
            beta = self.uncertainty.std_heading / (
                self.uncertainty.std_heading + heading_std + 1e-6
            )
            self.heading = self._normalize(self.heading + beta * err)
            self.uncertainty.update_heading(heading_std)

        # Keep odometry frame consistent
        self.odometry.x = self.x
        self.odometry.y = self.y
        self.odometry.heading = self.heading

    @property
    def pose(self) -> Tuple[float, float, float]:
        return self.x, self.y, self.heading

    @property
    def position(self) -> Tuple[float, float]:
        return self.x, self.y

    def position_error(self, true_x: float, true_y: float) -> float:
        return math.hypot(self.x - true_x, self.y - true_y)

    def heading_error(self, true_heading: float) -> float:
        return abs(self._normalize(true_heading - self.heading))

    @staticmethod
    def _normalize(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))
