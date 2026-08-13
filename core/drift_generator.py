"""
DriftGenerator – orchestrates all drift models and injects cumulative
error into the estimated robot pose while leaving the true pose untouched.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.drift_models import (
    ArtificialDriftModel,
    DriftModel,
    EncoderErrorModel,
    IMUDriftModel,
    SensorNoiseModel,
    SurfaceFrictionModel,
    WheelSlipModel,
)
from core.error_accumulator import ErrorAccumulator
from core.drift_visualizer import DriftVisualizer


class DriftLevel(Enum):
    """Semantic drift severity levels for UI and recovery triggers."""
    GREEN = "minimal"
    YELLOW = "moderate"
    ORANGE = "high"
    RED = "critical"


class DriftGenerator:
    """
    Central drift engine.
    Call update() every frame with the current true and estimated poses;
    it returns a corrected (drifted) estimated pose that should replace
    the localization estimate.

    True pose is NEVER modified.
    """

    # Position-error thresholds (pixels) that map to DriftLevel
    _LEVEL_THRESHOLDS = (
        (15.0, DriftLevel.GREEN),
        (45.0, DriftLevel.YELLOW),
        (100.0, DriftLevel.ORANGE),
        (float("inf"), DriftLevel.RED),
    )

    def __init__(
        self,
        severity: float = 1.0,
        seed: Optional[int] = 42,
        enable_wheel_slip: bool = True,
        enable_encoder_error: bool = True,
        enable_imu_drift: bool = True,
        enable_sensor_noise: bool = True,
        enable_friction: bool = True,
        enable_artificial: bool = False,
    ) -> None:
        self.severity = max(0.0, severity)
        self.enabled = True
        self._rng = np.random.default_rng(seed)
        self.injection_count: int = 0

        self.models: Dict[str, DriftModel] = {
            "wheel_slip": WheelSlipModel(severity=severity, seed=seed),
            "encoder_error": EncoderErrorModel(severity=severity, seed=seed),
            "imu_drift": IMUDriftModel(severity=severity, seed=seed),
            "sensor_noise": SensorNoiseModel(severity=severity, seed=seed),
            "surface_friction": SurfaceFrictionModel(severity=severity, seed=seed),
            "artificial": ArtificialDriftModel(severity=severity, seed=seed),
        }

        self.models["wheel_slip"].enabled = enable_wheel_slip
        self.models["encoder_error"].enabled = enable_encoder_error
        self.models["imu_drift"].enabled = enable_imu_drift
        self.models["sensor_noise"].enabled = enable_sensor_noise
        self.models["surface_friction"].enabled = enable_friction
        self.models["artificial"].enabled = enable_artificial

        # Accumulated drift offsets applied on top of the clean estimate
        self.drift_x: float = 0.0
        self.drift_y: float = 0.0
        self.drift_heading: float = 0.0

        self.accumulator = ErrorAccumulator()
        self.visualizer = DriftVisualizer()

        self._active_model_count = sum(1 for m in self.models.values() if m.enabled)

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def set_severity(self, value: float) -> None:
        self.severity = max(0.0, value)
        for model in self.models.values():
            model.set_severity(self.severity)

    def set_model_enabled(self, name: str, enabled: bool) -> None:
        if name in self.models:
            self.models[name].enabled = enabled
            self._active_model_count = sum(1 for m in self.models.values() if m.enabled)

    def enable_all(self) -> None:
        for m in self.models.values():
            m.enabled = True
        self._active_model_count = len(self.models)

    def disable_all(self) -> None:
        for m in self.models.values():
            m.enabled = False
        self._active_model_count = 0

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def configure_artificial(
        self,
        linear_bias: float = 0.0,
        angular_bias: float = 0.0,
        jump_interval: float = 0.0,
        jump_magnitude: float = 0.0,
    ) -> None:
        art = self.models["artificial"]
        if isinstance(art, ArtificialDriftModel):
            art.linear_bias = linear_bias
            art.angular_bias = angular_bias
            art.jump_interval = jump_interval
            art.jump_magnitude = jump_magnitude
            art.enabled = True
            self._active_model_count = sum(1 for m in self.models.values() if m.enabled)

    # ------------------------------------------------------------------
    # Core update
    # ------------------------------------------------------------------

    def update(
        self,
        dt: float,
        true_x: float,
        true_y: float,
        true_heading: float,
        est_x: float,
        est_y: float,
        est_heading: float,
        linear_vel: float = 0.0,
        angular_vel: float = 0.0,
    ) -> Tuple[float, float, float]:
        """
        Advance all active drift models and return the drifted estimated pose.
        The true pose is never modified.
        """
        if not self.enabled or self.severity <= 0.0 or self._active_model_count == 0:
            self.accumulator.record(
                true_x, true_y, true_heading,
                est_x, est_y, est_heading,
                severity=0.0,
            )
            return est_x, est_y, est_heading

        total_dx = 0.0
        total_dy = 0.0
        total_dh = 0.0

        for model in self.models.values():
            if not model.enabled:
                continue
            dx, dy, dh = model.update(dt, linear_vel, angular_vel, true_heading)
            total_dx += dx
            total_dy += dy
            total_dh += dh

        self.drift_x += total_dx
        self.drift_y += total_dy
        self.drift_heading = self._normalize(self.drift_heading + total_dh)

        drifted_x = est_x + self.drift_x
        drifted_y = est_y + self.drift_y
        drifted_heading = self._normalize(est_heading + self.drift_heading)

        self.accumulator.record(
            true_x, true_y, true_heading,
            drifted_x, drifted_y, drifted_heading,
            severity=self.severity,
        )
        return drifted_x, drifted_y, drifted_heading

    # ------------------------------------------------------------------
    # Manual injection API (for UI buttons / experiments)
    # ------------------------------------------------------------------

    def inject_small_drift(self) -> None:
        """Inject a small, controlled pose offset."""
        angle = float(self._rng.uniform(0, 2 * math.pi))
        mag = float(self._rng.uniform(8.0, 18.0))
        self.drift_x += mag * math.cos(angle)
        self.drift_y += mag * math.sin(angle)
        self.drift_heading = self._normalize(
            self.drift_heading + float(self._rng.uniform(-0.04, 0.04))
        )
        self.injection_count += 1

    def inject_medium_drift(self) -> None:
        """Inject a moderate pose offset."""
        angle = float(self._rng.uniform(0, 2 * math.pi))
        mag = float(self._rng.uniform(25.0, 55.0))
        self.drift_x += mag * math.cos(angle)
        self.drift_y += mag * math.sin(angle)
        self.drift_heading = self._normalize(
            self.drift_heading + float(self._rng.uniform(-0.12, 0.12))
        )
        self.injection_count += 1

    def inject_severe_drift(self) -> None:
        """Inject a large, critical pose offset."""
        angle = float(self._rng.uniform(0, 2 * math.pi))
        mag = float(self._rng.uniform(70.0, 140.0))
        self.drift_x += mag * math.cos(angle)
        self.drift_y += mag * math.sin(angle)
        self.drift_heading = self._normalize(
            self.drift_heading + float(self._rng.uniform(-0.35, 0.35))
        )
        self.injection_count += 1

    def inject_random_drift(self) -> None:
        """Inject a random-severity drift (small / medium / severe)."""
        choice = int(self._rng.integers(0, 3))
        if choice == 0:
            self.inject_small_drift()
        elif choice == 1:
            self.inject_medium_drift()
        else:
            self.inject_severe_drift()

    def inject_jump(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dheading: float = 0.0,
    ) -> None:
        """Manually inject an instantaneous custom pose jump."""
        self.drift_x += dx
        self.drift_y += dy
        self.drift_heading = self._normalize(self.drift_heading + dheading)
        self.injection_count += 1

    def reset(self) -> None:
        """Clear all accumulated drift and reset every model."""
        self.drift_x = 0.0
        self.drift_y = 0.0
        self.drift_heading = 0.0
        self.injection_count = 0
        for model in self.models.values():
            model.reset()
        self.accumulator.reset()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def current_drift(self) -> Tuple[float, float, float]:
        return self.drift_x, self.drift_y, self.drift_heading

    def get_current_drift(self) -> Tuple[float, float, float]:
        return self.current_drift

    @property
    def position_drift_magnitude(self) -> float:
        return math.hypot(self.drift_x, self.drift_y)

    @property
    def heading_drift_magnitude(self) -> float:
        return abs(self.drift_heading)

    @property
    def drift_level(self) -> DriftLevel:
        """Return the semantic drift level based on current position error."""
        err = self.accumulator.current_position_error
        for threshold, level in self._LEVEL_THRESHOLDS:
            if err < threshold:
                return level
        return DriftLevel.RED

    def get_statistics(self, window: int = 200) -> dict:
        stats = self.accumulator.statistics(window)
        level = self.drift_level
        stats.update({
            "severity": self.severity,
            "enabled": self.enabled,
            "active_models": self._active_model_count,
            "drift_x": self.drift_x,
            "drift_y": self.drift_y,
            "drift_heading": self.drift_heading,
            "position_drift": self.position_drift_magnitude,
            "heading_drift": self.heading_drift_magnitude,
            "injection_count": self.injection_count,
            "drift_level": level.name,
            "drift_level_label": level.value,
            "noise_level": self.severity,
            "models": {
                name: m.enabled for name, m in self.models.items()
            },
        })
        return stats

    def get_model_names(self) -> List[str]:
        return list(self.models.keys())

    # ------------------------------------------------------------------
    # Visualization helpers (delegate)
    # ------------------------------------------------------------------

    def draw_error_vector(self, surface, camera, true_x, true_y, est_x, est_y, offset=(0, 0)):
        self.visualizer.draw_error_vector(
            surface, camera, true_x, true_y, est_x, est_y, offset
        )

    def draw_severity_bar(self, surface, rect, max_severity: float = 3.0):
        self.visualizer.draw_severity_bar(surface, self.severity, rect, max_severity)

    def draw_error_hud(self, surface, rect, font=None):
        self.visualizer.draw_error_hud(surface, self.accumulator, rect, font)

    def draw_drift_level_indicator(self, surface, rect, font=None):
        self.visualizer.draw_drift_level(surface, self.drift_level, rect, font)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "severity": self.severity,
            "enabled": self.enabled,
            "drift": list(self.current_drift),
            "position_drift": self.position_drift_magnitude,
            "heading_drift": self.heading_drift_magnitude,
            "injection_count": self.injection_count,
            "drift_level": self.drift_level.name,
            "statistics": self.get_statistics(),
        }

    @staticmethod
    def _normalize(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))
