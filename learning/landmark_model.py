"""
In-memory representation of a landmark and its reliability statistics.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class LandmarkModel:
    """
    Complete landmark record used by the memory bank and recovery modules.
    """

    landmark_id: str
    name: str
    category: str
    position_x: float
    position_y: float
    descriptor: Optional[np.ndarray] = None
    descriptor_length: int = 0
    visibility_radius: float = 180.0
    detection_radius: float = 90.0
    created_time: float = field(default_factory=time.time)
    updated_time: float = field(default_factory=time.time)

    # Reliability block
    reliability_score: float = 0.5
    confidence_score: float = 0.5
    trust_level: str = "unknown"
    success_count: int = 0
    failure_count: int = 0
    recovery_attempts: int = 0
    success_rate: float = 0.0
    trend: str = "stable"
    avg_recovery_time: float = 0.0
    avg_pose_error: float = 0.0
    avg_confidence_gain: float = 0.0

    @property
    def position(self) -> Tuple[float, float]:
        return self.position_x, self.position_y

    @position.setter
    def position(self, value: Tuple[float, float]) -> None:
        self.position_x, self.position_y = value

    def update_success_rate(self) -> None:
        total = self.success_count + self.failure_count
        self.success_rate = self.success_count / total if total > 0 else 0.0

    def recompute_trust(self) -> None:
        """Derive a human-readable trust level from the reliability score."""
        r = self.reliability_score
        if r >= 0.85:
            self.trust_level = "high"
        elif r >= 0.65:
            self.trust_level = "medium"
        elif r >= 0.40:
            self.trust_level = "low"
        else:
            self.trust_level = "untrusted"

    def to_dict(self) -> Dict[str, Any]:
        desc = None
        if self.descriptor is not None:
            desc = self.descriptor.tolist()
        return {
            "landmark_id": self.landmark_id,
            "name": self.name,
            "category": self.category,
            "position_x": self.position_x,
            "position_y": self.position_y,
            "descriptor": desc,
            "descriptor_length": self.descriptor_length,
            "visibility_radius": self.visibility_radius,
            "detection_radius": self.detection_radius,
            "created_time": self.created_time,
            "updated_time": self.updated_time,
            "reliability_score": self.reliability_score,
            "confidence_score": self.confidence_score,
            "trust_level": self.trust_level,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "recovery_attempts": self.recovery_attempts,
            "success_rate": self.success_rate,
            "trend": self.trend,
            "avg_recovery_time": self.avg_recovery_time,
            "avg_pose_error": self.avg_pose_error,
            "avg_confidence_gain": self.avg_confidence_gain,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LandmarkModel":
        desc = data.get("descriptor")
        descriptor = None
        if desc is not None:
            descriptor = np.asarray(desc, dtype=np.float32)
        return cls(
            landmark_id=data["landmark_id"],
            name=data["name"],
            category=data.get("category", "Unknown"),
            position_x=float(data["position_x"]),
            position_y=float(data["position_y"]),
            descriptor=descriptor,
            descriptor_length=int(data.get("descriptor_length", 0)),
            visibility_radius=float(data.get("visibility_radius", 180.0)),
            detection_radius=float(data.get("detection_radius", 90.0)),
            created_time=float(data.get("created_time", time.time())),
            updated_time=float(data.get("updated_time", time.time())),
            reliability_score=float(data.get("reliability_score", 0.5)),
            confidence_score=float(data.get("confidence_score", 0.5)),
            trust_level=data.get("trust_level", "unknown"),
            success_count=int(data.get("success_count", 0)),
            failure_count=int(data.get("failure_count", 0)),
            recovery_attempts=int(data.get("recovery_attempts", 0)),
            success_rate=float(data.get("success_rate", 0.0)),
            trend=data.get("trend", "stable"),
            avg_recovery_time=float(data.get("avg_recovery_time", 0.0)),
            avg_pose_error=float(data.get("avg_pose_error", 0.0)),
            avg_confidence_gain=float(data.get("avg_confidence_gain", 0.0)),
        )

    @classmethod
    def create(
        cls,
        name: str,
        category: str,
        x: float,
        y: float,
        descriptor: Optional[np.ndarray] = None,
        visibility_radius: float = 180.0,
        detection_radius: float = 90.0,
    ) -> "LandmarkModel":
        desc_len = int(descriptor.shape[0]) if descriptor is not None else 0
        return cls(
            landmark_id=str(uuid.uuid4())[:8],
            name=name,
            category=category,
            position_x=x,
            position_y=y,
            descriptor=descriptor,
            descriptor_length=desc_len,
            visibility_radius=visibility_radius,
            detection_radius=detection_radius,
        )
