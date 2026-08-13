"""
Individual physical drift models that corrupt the estimated pose.
Each model returns incremental (dx, dy, dheading) to be applied.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np

from core.noise_models import (
    BiasNoise,
    GaussianNoise,
    OrnsteinUhlenbeck,
    PinkNoise,
    RandomWalk,
)


class DriftModel(ABC):
    """Base class for all drift sources."""

    def __init__(self, enabled: bool = True, severity: float = 1.0) -> None:
        self.enabled = enabled
        self.severity = max(0.0, severity)

    @abstractmethod
    def update(
        self,
        dt: float,
        linear_vel: float,
        angular_vel: float,
        heading: float,
    ) -> Tuple[float, float, float]:
        """Return (dx, dy, dheading) increments in the world frame."""
        ...

    def set_severity(self, value: float) -> None:
        self.severity = max(0.0, value)

    def reset(self) -> None:
        pass


class WheelSlipModel(DriftModel):
    """
    Models random wheel slip that produces forward or lateral displacement
    and unequal left/right wheel motion during turns.
    """

    def __init__(
        self,
        severity: float = 1.0,
        slip_probability: float = 0.04,
        max_slip_ratio: float = 0.12,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(enabled=True, severity=severity)
        self.slip_probability = slip_probability
        self.max_slip_ratio = max_slip_ratio
        self._rng = np.random.default_rng(seed)
        self._ou = OrnsteinUhlenbeck(theta=1.2, sigma=0.25, seed=seed)

    def update(
        self,
        dt: float,
        linear_vel: float,
        angular_vel: float,
        heading: float,
    ) -> Tuple[float, float, float]:
        if not self.enabled or self.severity <= 0.0:
            return 0.0, 0.0, 0.0

        slip = self._ou.update(dt) * self.severity
        # Occasional discrete slip events
        if self._rng.random() < self.slip_probability * self.severity:
            slip += float(self._rng.uniform(-self.max_slip_ratio, self.max_slip_ratio))

        # Longitudinal slip
        long_err = linear_vel * slip * dt
        # Lateral component during turns
        lat_err = angular_vel * self.wheel_base_effect() * slip * dt * 0.4

        dx = long_err * math.cos(heading) - lat_err * math.sin(heading)
        dy = long_err * math.sin(heading) + lat_err * math.cos(heading)
        dheading = angular_vel * slip * 0.35 * dt
        return dx, dy, dheading

    def wheel_base_effect(self) -> float:
        return 25.0  # approximate scale in world units

    def reset(self) -> None:
        self._ou.reset()


class EncoderErrorModel(DriftModel):
    """
    Systematic and random encoder scale-factor errors and tick quantization.
    Produces slowly growing distance and heading bias.
    """

    def __init__(
        self,
        severity: float = 1.0,
        scale_error: float = 0.015,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(enabled=True, severity=severity)
        self.scale_error = scale_error
        self._bias_left = BiasNoise(initial_bias=0.0, drift_rate=0.0008, seed=seed)
        self._bias_right = BiasNoise(initial_bias=0.0, drift_rate=0.0008, seed=(seed or 0) + 7)
        self._noise = GaussianNoise(std=0.01, seed=seed)

    def update(
        self,
        dt: float,
        linear_vel: float,
        angular_vel: float,
        heading: float,
    ) -> Tuple[float, float, float]:
        if not self.enabled or self.severity <= 0.0:
            return 0.0, 0.0, 0.0

        left_bias = self._bias_left.update(dt) * self.severity
        right_bias = self._bias_right.update(dt) * self.severity
        scale = 1.0 + self.scale_error * self.severity

        # Effective linear and angular corruption
        lin_err = linear_vel * (scale - 1.0 + left_bias * 0.5) * dt
        ang_err = angular_vel * (scale - 1.0 + (right_bias - left_bias)) * dt
        ang_err += self._noise.sample() * self.severity * dt

        dx = lin_err * math.cos(heading)
        dy = lin_err * math.sin(heading)
        return dx, dy, ang_err

    def reset(self) -> None:
        self._bias_left.reset()
        self._bias_right.reset()


class IMUDriftModel(DriftModel):
    """
    Gyroscope bias random-walk and accelerometer residual that
    slowly corrupts heading and, to a lesser extent, position.
    """

    def __init__(
        self,
        severity: float = 1.0,
        gyro_bias_std: float = 0.004,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(enabled=True, severity=severity)
        self._gyro_walk = RandomWalk(process_std=gyro_bias_std, seed=seed)
        self._accel_walk = RandomWalk(process_std=gyro_bias_std * 0.6, seed=(seed or 0) + 3)
        self._pink = PinkNoise(std=0.008, seed=seed)

    def update(
        self,
        dt: float,
        linear_vel: float,
        angular_vel: float,
        heading: float,
    ) -> Tuple[float, float, float]:
        if not self.enabled or self.severity <= 0.0:
            return 0.0, 0.0, 0.0

        gyro_bias = self._gyro_walk.update(dt) * self.severity
        accel_bias = self._accel_walk.update(dt) * self.severity
        pink = self._pink.update(dt) * self.severity

        dheading = (gyro_bias + pink * 0.3) * dt
        # Small position drift from integrated accel residual
        lin = (accel_bias * 8.0) * dt
        dx = lin * math.cos(heading)
        dy = lin * math.sin(heading)
        return dx, dy, dheading

    def reset(self) -> None:
        self._gyro_walk.reset()
        self._accel_walk.reset()
        self._pink.reset()


class SensorNoiseModel(DriftModel):
    """High-frequency measurement noise injected each step."""

    def __init__(
        self,
        severity: float = 1.0,
        position_std: float = 0.15,
        heading_std: float = 0.003,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(enabled=True, severity=severity)
        self._pos_noise = GaussianNoise(std=position_std, seed=seed)
        self._head_noise = GaussianNoise(std=heading_std, seed=(seed or 0) + 11)

    def update(
        self,
        dt: float,
        linear_vel: float,
        angular_vel: float,
        heading: float,
    ) -> Tuple[float, float, float]:
        if not self.enabled or self.severity <= 0.0:
            return 0.0, 0.0, 0.0
        dx = self._pos_noise.sample() * self.severity * math.sqrt(dt)
        dy = self._pos_noise.sample() * self.severity * math.sqrt(dt)
        dheading = self._head_noise.sample() * self.severity * math.sqrt(dt)
        return dx, dy, dheading


class SurfaceFrictionModel(DriftModel):
    """
    Models sudden changes in floor friction that cause temporary
    velocity under/over estimation.
    """

    def __init__(
        self,
        severity: float = 1.0,
        change_probability: float = 0.01,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(enabled=True, severity=severity)
        self.change_probability = change_probability
        self._rng = np.random.default_rng(seed)
        self._friction_factor = 1.0
        self._hold_time = 0.0

    def update(
        self,
        dt: float,
        linear_vel: float,
        angular_vel: float,
        heading: float,
    ) -> Tuple[float, float, float]:
        if not self.enabled or self.severity <= 0.0:
            return 0.0, 0.0, 0.0

        self._hold_time -= dt
        if self._hold_time <= 0.0 and self._rng.random() < self.change_probability * self.severity:
            self._friction_factor = float(self._rng.uniform(0.85, 1.18))
            self._hold_time = float(self._rng.uniform(0.8, 3.5))

        err_ratio = (self._friction_factor - 1.0) * self.severity
        lin_err = linear_vel * err_ratio * dt
        ang_err = angular_vel * err_ratio * 0.6 * dt
        dx = lin_err * math.cos(heading)
        dy = lin_err * math.sin(heading)
        return dx, dy, ang_err

    def reset(self) -> None:
        self._friction_factor = 1.0
        self._hold_time = 0.0


class ArtificialDriftModel(DriftModel):
    """
    Deterministic or scripted drift injection for controlled experiments.
    Can apply a constant velocity bias or a sudden jump.
    """

    def __init__(
        self,
        severity: float = 1.0,
        linear_bias: float = 0.0,
        angular_bias: float = 0.0,
        jump_interval: float = 0.0,
        jump_magnitude: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(enabled=True, severity=severity)
        self.linear_bias = linear_bias
        self.angular_bias = angular_bias
        self.jump_interval = jump_interval
        self.jump_magnitude = jump_magnitude
        self._timer = 0.0
        self._rng = np.random.default_rng(seed)

    def update(
        self,
        dt: float,
        linear_vel: float,
        angular_vel: float,
        heading: float,
    ) -> Tuple[float, float, float]:
        if not self.enabled or self.severity <= 0.0:
            return 0.0, 0.0, 0.0

        dx = self.linear_bias * self.severity * math.cos(heading) * dt
        dy = self.linear_bias * self.severity * math.sin(heading) * dt
        dheading = self.angular_bias * self.severity * dt

        if self.jump_interval > 0.0:
            self._timer += dt
            if self._timer >= self.jump_interval:
                self._timer = 0.0
                angle = float(self._rng.uniform(0, 2 * math.pi))
                mag = self.jump_magnitude * self.severity
                dx += mag * math.cos(angle)
                dy += mag * math.sin(angle)
                dheading += float(self._rng.uniform(-0.05, 0.05)) * self.severity

        return dx, dy, dheading

    def reset(self) -> None:
        self._timer = 0.0
