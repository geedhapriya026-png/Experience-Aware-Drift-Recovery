"""
Scenario player – predefined demonstration scenarios with drift parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class ScenarioId(Enum):
    NORMAL = "normal_navigation"
    SMALL_DRIFT = "small_drift"
    MEDIUM_DRIFT = "medium_drift"
    SEVERE_DRIFT = "severe_drift"
    MOVED_LANDMARK = "moved_landmark"
    LOW_LIGHT = "low_light"
    NEW_OBSTACLE = "new_obstacle"


@dataclass
class Scenario:
    """Parameters that drive a single demonstration scenario."""
    scenario_id: ScenarioId
    name: str
    description: str
    drift_level: str = "medium"          # none | small | medium | severe
    drift_magnitude: float = 40.0
    confidence_drop_rate: float = 8.0    # % per second once drift is active
    navigation_goal: Optional[tuple] = None
    landmark_offset: Optional[tuple] = None  # for moved_landmark
    noise_scale: float = 1.0
    lighting_factor: float = 1.0          # for low_light
    extra: Dict = field(default_factory=dict)


PRESET_SCENARIOS: Dict[ScenarioId, Scenario] = {
    ScenarioId.NORMAL: Scenario(
        scenario_id=ScenarioId.NORMAL,
        name="Normal Navigation",
        description="Baseline navigation with no intentional drift.",
        drift_level="none",
        drift_magnitude=0.0,
        confidence_drop_rate=0.0,
    ),
    ScenarioId.SMALL_DRIFT: Scenario(
        scenario_id=ScenarioId.SMALL_DRIFT,
        name="Small Drift",
        description="Mild wheel-slip introducing modest localization error.",
        drift_level="small",
        drift_magnitude=25.0,
        confidence_drop_rate=5.0,
    ),
    ScenarioId.MEDIUM_DRIFT: Scenario(
        scenario_id=ScenarioId.MEDIUM_DRIFT,
        name="Medium Drift",
        description="Moderate encoder/IMU drift requiring recovery.",
        drift_level="medium",
        drift_magnitude=55.0,
        confidence_drop_rate=10.0,
    ),
    ScenarioId.SEVERE_DRIFT: Scenario(
        scenario_id=ScenarioId.SEVERE_DRIFT,
        name="Severe Drift",
        description="Large localization failure — critical recovery needed.",
        drift_level="severe",
        drift_magnitude=120.0,
        confidence_drop_rate=18.0,
    ),
    ScenarioId.MOVED_LANDMARK: Scenario(
        scenario_id=ScenarioId.MOVED_LANDMARK,
        name="Moved Landmark",
        description="A previously trusted landmark has been relocated.",
        drift_level="medium",
        drift_magnitude=50.0,
        confidence_drop_rate=9.0,
        landmark_offset=(80.0, -40.0),
    ),
    ScenarioId.LOW_LIGHT: Scenario(
        scenario_id=ScenarioId.LOW_LIGHT,
        name="Low Light",
        description="Reduced visibility degrades landmark detection quality.",
        drift_level="small",
        drift_magnitude=30.0,
        confidence_drop_rate=7.0,
        lighting_factor=0.35,
        noise_scale=1.8,
    ),
    ScenarioId.NEW_OBSTACLE: Scenario(
        scenario_id=ScenarioId.NEW_OBSTACLE,
        name="New Obstacle",
        description="An unexpected obstacle forces path re-planning mid-recovery.",
        drift_level="medium",
        drift_magnitude=45.0,
        confidence_drop_rate=8.0,
        extra={"obstacle": True},
    ),
}


class ScenarioPlayer:
    """Selects and exposes the active demonstration scenario."""

    def __init__(self) -> None:
        self.scenarios: Dict[ScenarioId, Scenario] = dict(PRESET_SCENARIOS)
        self.active: Scenario = self.scenarios[ScenarioId.MEDIUM_DRIFT]
        self._custom_counter = 0

    def select(self, scenario_id: ScenarioId) -> Scenario:
        if scenario_id not in self.scenarios:
            raise KeyError(f"Unknown scenario: {scenario_id}")
        self.active = self.scenarios[scenario_id]
        return self.active

    def select_by_name(self, name: str) -> Scenario:
        for s in self.scenarios.values():
            if s.name.lower() == name.lower() or s.scenario_id.value == name.lower():
                self.active = s
                return s
        raise KeyError(f"Scenario not found: {name}")

    def add_custom(self, scenario: Scenario) -> ScenarioId:
        self._custom_counter += 1
        # Use a unique enum-like key via the value string
        sid = scenario.scenario_id
        self.scenarios[sid] = scenario
        return sid

    def list_scenarios(self) -> List[Dict]:
        return [
            {
                "id": s.scenario_id.value,
                "name": s.name,
                "description": s.description,
                "drift_level": s.drift_level,
            }
            for s in self.scenarios.values()
        ]

    def get_active(self) -> Scenario:
        return self.active

    def to_dict(self) -> dict:
        s = self.active
        return {
            "id": s.scenario_id.value,
            "name": s.name,
            "description": s.description,
            "drift_level": s.drift_level,
            "drift_magnitude": s.drift_magnitude,
            "confidence_drop_rate": s.confidence_drop_rate,
        }
