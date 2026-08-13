"""
Landmark generation system producing realistic indoor landmarks
with simulated computer-vision feature descriptors.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from utils.geometry import Point, distance


LANDMARK_TYPES: List[str] = [
    "Exit Sign",
    "Fire Extinguisher",
    "Printer",
    "Clock",
    "Poster",
    "Emergency Exit",
    "Reception Desk",
    "Water Dispenser",
    "Camera",
    "Elevator",
    "Lab Entrance",
    "Conference Board",
    "Window",
    "Directional Sign",
    "Information Board",
]


@dataclass
class Landmark:
    """A persistent visual landmark used for localization and recovery."""

    landmark_id: str
    name: str
    position: Point
    category: str
    feature_descriptor: np.ndarray
    descriptor_length: int
    descriptor_quality: float
    visibility_radius: float
    detection_radius: float

    # Reserved fields for future experience-learning modules
    reliability_score: float = 0.5
    success_count: int = 0
    failure_count: int = 0
    average_recovery_time: float = 0.0
    last_recovery_time: float = 0.0

    color: Tuple[int, int, int] = (46, 204, 113)
    radius: float = 14.0

    def to_dict(self) -> Dict:
        """Serialize landmark for storage / reporting."""
        return {
            "landmark_id": self.landmark_id,
            "name": self.name,
            "position": list(self.position),
            "category": self.category,
            "descriptor_length": self.descriptor_length,
            "descriptor_quality": self.descriptor_quality,
            "visibility_radius": self.visibility_radius,
            "detection_radius": self.detection_radius,
            "reliability_score": self.reliability_score,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "average_recovery_time": self.average_recovery_time,
            "last_recovery_time": self.last_recovery_time,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Landmark":
        """Deserialize a landmark."""
        desc_len = int(data.get("descriptor_length", 64))
        descriptor = np.random.randn(desc_len).astype(np.float32)
        descriptor /= np.linalg.norm(descriptor) + 1e-8
        return cls(
            landmark_id=data["landmark_id"],
            name=data["name"],
            position=tuple(data["position"]),
            category=data["category"],
            feature_descriptor=descriptor,
            descriptor_length=desc_len,
            descriptor_quality=float(data.get("descriptor_quality", 0.8)),
            visibility_radius=float(data.get("visibility_radius", 180.0)),
            detection_radius=float(data.get("detection_radius", 90.0)),
            reliability_score=float(data.get("reliability_score", 0.5)),
            success_count=int(data.get("success_count", 0)),
            failure_count=int(data.get("failure_count", 0)),
            average_recovery_time=float(data.get("average_recovery_time", 0.0)),
            last_recovery_time=float(data.get("last_recovery_time", 0.0)),
        )


class LandmarkGenerator:
    """
    Generates a set of realistic landmarks placed near doors, corners,
    intersections and open spaces.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)

    def generate(
        self,
        candidate_positions: Sequence[Point],
        count: int = 18,
        min_separation: float = 120.0,
    ) -> List[Landmark]:
        """
        Create between 15–20 landmarks from candidate positions.
        Ensures minimum separation so landmarks are not clustered.
        """
        count = max(15, min(20, count))
        if not candidate_positions:
            return []

        shuffled = list(candidate_positions)
        self._rng.shuffle(shuffled)

        selected: List[Point] = []
        for pos in shuffled:
            if len(selected) >= count:
                break
            if all(distance(pos, s) >= min_separation for s in selected):
                selected.append(pos)

        # Fallback fill if still short
        while len(selected) < count and shuffled:
            pos = self._rng.choice(shuffled)
            if all(distance(pos, s) >= min_separation * 0.6 for s in selected):
                selected.append(pos)
            else:
                # Force add with small jitter
                jittered = (
                    pos[0] + self._rng.uniform(-40, 40),
                    pos[1] + self._rng.uniform(-40, 40),
                )
                selected.append(jittered)
                if len(selected) >= count:
                    break

        landmarks: List[Landmark] = []
        for i, pos in enumerate(selected[:count]):
            landmarks.append(self._create_landmark(i, pos))
        return landmarks

    def _create_landmark(self, index: int, position: Point) -> Landmark:
        category = self._rng.choice(LANDMARK_TYPES)
        name = f"{category} #{index + 1}"

        descriptor_length = self._rng.choice([32, 64, 128])
        descriptor = self._np_rng.standard_normal(descriptor_length).astype(np.float32)
        norm = np.linalg.norm(descriptor)
        if norm > 1e-8:
            descriptor /= norm

        quality = float(self._rng.uniform(0.55, 0.98))
        visibility = float(self._rng.uniform(140.0, 260.0))
        detection = visibility * self._rng.uniform(0.45, 0.65)

        return Landmark(
            landmark_id=str(uuid.uuid4())[:8],
            name=name,
            position=position,
            category=category,
            feature_descriptor=descriptor,
            descriptor_length=descriptor_length,
            descriptor_quality=quality,
            visibility_radius=visibility,
            detection_radius=detection,
            reliability_score=0.5,
            success_count=0,
            failure_count=0,
            average_recovery_time=0.0,
            last_recovery_time=0.0,
            color=(46, 204, 113),
            radius=12.0 + self._rng.uniform(0, 6),
        )

    @staticmethod
    def match_descriptors(
        query: np.ndarray,
        landmarks: Sequence[Landmark],
        threshold: float = 0.65,
    ) -> Optional[Landmark]:
        """
        Simple cosine-similarity matching against stored descriptors.
        Returns the best matching landmark above threshold, or None.
        """
        if query is None or len(landmarks) == 0:
            return None

        best: Optional[Landmark] = None
        best_score = -1.0
        q_norm = np.linalg.norm(query) + 1e-8

        for lm in landmarks:
            if lm.feature_descriptor.shape[0] != query.shape[0]:
                continue
            score = float(np.dot(query, lm.feature_descriptor) / q_norm)
            if score > best_score:
                best_score = score
                best = lm

        if best is not None and best_score >= threshold:
            return best
        return None
