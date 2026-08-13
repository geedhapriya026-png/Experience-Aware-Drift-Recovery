"""
LocalizationSystem – continuous pose estimation for the indoor robot.
Maintains true pose (from robot), estimated pose, error metrics and uncertainty.
"""

from __future__ import annotations

import math
import time
from typing import List, Optional, Sequence, Tuple

from core.odometry import OdometryMeasurement, WheelOdometry
from core.pose_estimator import PoseEstimator
from core.pose_history import PoseHistory
from core.sensor_model import (
    IMUMeasurement,
    LandmarkObservation,
    RangeMeasurement,
    SensorModel,
)
from core.uncertainty import PoseUncertainty
from utils.geometry import Point, distance


class LocalizationSystem:
    """
    High-level localization manager.
    Call update() every frame with the robot's true state; the system
    produces an estimated pose that stays close to truth until drift
    is introduced by a future module.
    """

    def __init__(
        self,
        initial_x: float = 400.0,
        initial_y: float = 980.0,
        initial_heading: float = 0.0,
        seed: Optional[int] = 42,
    ) -> None:
        self.estimator = PoseEstimator(initial_x, initial_y, initial_heading)
        self.sensors = SensorModel(seed=seed)
        self.history = PoseHistory(capacity=12_000)

        # Latest measurements (for UI / debugging)
        self.last_odometry: Optional[OdometryMeasurement] = None
        self.last_imu: Optional[IMUMeasurement] = None
        self.last_ranges: List[RangeMeasurement] = []
        self.last_landmarks: List[LandmarkObservation] = []

        self._initialized = True
        self._last_update_time = time.perf_counter()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(
        self,
        x: float,
        y: float,
        heading: float = 0.0,
    ) -> None:
        self.estimator.reset(x, y, heading)
        self.history.clear()
        self.last_odometry = None
        self.last_imu = None
        self.last_ranges.clear()
        self.last_landmarks.clear()
        self._last_update_time = time.perf_counter()
        self._initialized = True

    def reset(self, x: float, y: float, heading: float = 0.0) -> None:
        self.initialize(x, y, heading)

    # ------------------------------------------------------------------
    # Main update
    # ------------------------------------------------------------------

    def update(
        self,
        true_x: float,
        true_y: float,
        true_heading: float,
        true_linear_vel: float = 0.0,
        true_angular_vel: float = 0.0,
        walls: Optional[Sequence[Tuple[float, float, float, float]]] = None,
        obstacles: Optional[Sequence[Tuple[float, float, float, float]]] = None,
        landmarks: Optional[Sequence] = None,
        dt: Optional[float] = None,
    ) -> None:
        """
        Perform one localization cycle.
        true_* values come directly from the Robot Engine.
        """
        now = time.perf_counter()
        if dt is None:
            dt = max(1e-6, now - self._last_update_time)
        self._last_update_time = now

        # 1. Odometry update → advances estimated pose
        self.last_odometry = self.estimator.update_from_odometry(
            true_x, true_y, true_heading,
            true_linear_vel, true_angular_vel, dt,
        )

        # 2. IMU measurement (stored for future fusion / drift)
        self.last_imu = self.sensors.measure_imu(
            true_angular_vel, true_linear_vel, dt
        )

        # 3. Range sensors
        if walls is not None and obstacles is not None:
            self.last_ranges = self.sensors.measure_ranges(
                true_x, true_y, true_heading, walls, obstacles
            )
        else:
            self.last_ranges = []

        # 4. Landmark observations (placeholder vision)
        if landmarks is not None:
            self.last_landmarks = self.sensors.measure_landmarks(
                true_x, true_y, true_heading, landmarks
            )
            # Optional soft correction from high-confidence landmarks
            self._apply_landmark_corrections(true_heading)
        else:
            self.last_landmarks = []

        # 5. Record history
        self.history.append(
            true_x=true_x,
            true_y=true_y,
            true_heading=true_heading,
            est_x=self.estimator.x,
            est_y=self.estimator.y,
            est_heading=self.estimator.heading,
            uncertainty=self.estimator.uncertainty.total_uncertainty,
            timestamp=now,
        )

    def _apply_landmark_corrections(self, true_heading: float) -> None:
        """
        When a high-confidence landmark is observed, gently pull the
        estimated pose toward the true relative geometry. Because noise
        is still low, this keeps the estimate tightly aligned.
        """
        for obs in self.last_landmarks:
            if obs.confidence < 0.75:
                continue
            # Reconstruct absolute landmark position from estimated pose
            # (in a real system this would use the map landmark position)
            # Here we only reduce uncertainty; position stays odometry-driven
            # until the recovery / learning modules take over.
            self.estimator.uncertainty.update_position(measurement_std=5.0)
            break  # one correction per cycle is enough

    # ------------------------------------------------------------------
    # Accessors – True pose (passed in, not stored permanently)
    # ------------------------------------------------------------------

    def get_estimated_pose(self) -> Tuple[float, float, float]:
        return self.estimator.pose

    def get_estimated_position(self) -> Point:
        return self.estimator.position

    def get_estimated_heading(self) -> float:
        return self.estimator.heading

    def get_position_error(self, true_x: float, true_y: float) -> float:
        return self.estimator.position_error(true_x, true_y)

    def get_heading_error(self, true_heading: float) -> float:
        return self.estimator.heading_error(true_heading)

    def get_uncertainty(self) -> PoseUncertainty:
        return self.estimator.uncertainty

    def get_pose_error(
        self,
        true_x: float,
        true_y: float,
        true_heading: float,
    ) -> dict:
        return {
            "position_error": self.get_position_error(true_x, true_y),
            "heading_error": self.get_heading_error(true_heading),
            "uncertainty": self.estimator.uncertainty.total_uncertainty,
            "std_x": self.estimator.uncertainty.std_x,
            "std_y": self.estimator.uncertainty.std_y,
            "std_heading": self.estimator.uncertainty.std_heading,
        }

    # ------------------------------------------------------------------
    # Sensor data access
    # ------------------------------------------------------------------

    def get_odometry(self) -> Optional[OdometryMeasurement]:
        return self.last_odometry

    def get_imu(self) -> Optional[IMUMeasurement]:
        return self.last_imu

    def get_ranges(self) -> List[RangeMeasurement]:
        return list(self.last_ranges)

    def get_landmark_observations(self) -> List[LandmarkObservation]:
        return list(self.last_landmarks)

    # ------------------------------------------------------------------
    # History & statistics
    # ------------------------------------------------------------------

    def get_history(self) -> PoseHistory:
        return self.history

    def get_error_statistics(self, window: int = 200) -> dict:
        return self.history.error_statistics(window)

    def get_mean_position_error(self, window: int = 100) -> float:
        return self.history.mean_position_error(window)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "estimated_pose": list(self.estimator.pose),
            "linear_velocity": self.estimator.linear_velocity,
            "angular_velocity": self.estimator.angular_velocity,
            "uncertainty": self.estimator.uncertainty.to_dict(),
            "history_length": len(self.history),
            "error_stats": self.get_error_statistics(),
            "landmark_count": len(self.last_landmarks),
            "valid_ranges": sum(1 for r in self.last_ranges if r.valid),
        }
