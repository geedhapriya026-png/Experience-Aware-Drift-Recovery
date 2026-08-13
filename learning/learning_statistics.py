"""
Aggregated learning statistics across all landmarks and experiences.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class LearningStatistics:
    """Running statistics maintained by the learning engine."""

    total_steps: int = 0
    total_reward: float = 0.0
    success_steps: int = 0
    failure_steps: int = 0

    # Per-landmark accumulators
    _reward_sum: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    _step_count: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _success_count: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _failure_count: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _rel_before: Dict[str, float] = field(default_factory=dict)
    _rel_after: Dict[str, float] = field(default_factory=dict)
    _names: Dict[str, str] = field(default_factory=dict)

    # Learning curve (mean reward over time)
    reward_curve: List[float] = field(default_factory=list)
    _curve_window: int = 20
    _recent_rewards: List[float] = field(default_factory=list)

    def record(
        self,
        landmark_id: str,
        name: str,
        reward: float,
        success: bool,
        reliability_before: float,
        reliability_after: float,
    ) -> None:
        self.total_steps += 1
        self.total_reward += reward
        if success:
            self.success_steps += 1
            self._success_count[landmark_id] += 1
        else:
            self.failure_steps += 1
            self._failure_count[landmark_id] += 1

        self._reward_sum[landmark_id] += reward
        self._step_count[landmark_id] += 1
        self._names[landmark_id] = name

        if landmark_id not in self._rel_before:
            self._rel_before[landmark_id] = reliability_before
        self._rel_after[landmark_id] = reliability_after

        # Learning curve
        self._recent_rewards.append(reward)
        if len(self._recent_rewards) > self._curve_window:
            self._recent_rewards.pop(0)
        avg = sum(self._recent_rewards) / len(self._recent_rewards)
        self.reward_curve.append(avg)
        if len(self.reward_curve) > 2000:
            self.reward_curve = self.reward_curve[-2000:]

    def reset(self) -> None:
        self.total_steps = 0
        self.total_reward = 0.0
        self.success_steps = 0
        self.failure_steps = 0
        self._reward_sum.clear()
        self._step_count.clear()
        self._success_count.clear()
        self._failure_count.clear()
        self._rel_before.clear()
        self._rel_after.clear()
        self._names.clear()
        self.reward_curve.clear()
        self._recent_rewards.clear()

    @property
    def average_reward(self) -> float:
        if self.total_steps == 0:
            return 0.0
        return self.total_reward / self.total_steps

    def best_landmark(self) -> Optional[Tuple[str, str, float]]:
        """(id, name, mean_reward) of the best landmark."""
        if not self._step_count:
            return None
        best_id = max(
            self._step_count.keys(),
            key=lambda lid: self._reward_sum[lid] / max(1, self._step_count[lid]),
        )
        mean_r = self._reward_sum[best_id] / self._step_count[best_id]
        return best_id, self._names.get(best_id, best_id), mean_r

    def worst_landmark(self) -> Optional[Tuple[str, str, float]]:
        if not self._step_count:
            return None
        worst_id = min(
            self._step_count.keys(),
            key=lambda lid: self._reward_sum[lid] / max(1, self._step_count[lid]),
        )
        mean_r = self._reward_sum[worst_id] / self._step_count[worst_id]
        return worst_id, self._names.get(worst_id, worst_id), mean_r

    def most_improved(self) -> Optional[Tuple[str, str, float]]:
        """Landmark with the largest reliability gain."""
        if not self._rel_before:
            return None
        best_id = max(
            self._rel_before.keys(),
            key=lambda lid: self._rel_after.get(lid, 0) - self._rel_before[lid],
        )
        gain = self._rel_after.get(best_id, 0) - self._rel_before[best_id]
        return best_id, self._names.get(best_id, best_id), gain

    def most_failed(self) -> Optional[Tuple[str, str, int]]:
        if not self._failure_count:
            return None
        worst_id = max(self._failure_count.keys(), key=lambda lid: self._failure_count[lid])
        return worst_id, self._names.get(worst_id, worst_id), self._failure_count[worst_id]

    def to_dict(self) -> dict:
        best = self.best_landmark()
        worst = self.worst_landmark()
        improved = self.most_improved()
        failed = self.most_failed()
        return {
            "total_steps": self.total_steps,
            "average_reward": self.average_reward,
            "success_steps": self.success_steps,
            "failure_steps": self.failure_steps,
            "best_landmark": {
                "id": best[0], "name": best[1], "mean_reward": best[2]
            } if best else None,
            "worst_landmark": {
                "id": worst[0], "name": worst[1], "mean_reward": worst[2]
            } if worst else None,
            "most_improved": {
                "id": improved[0], "name": improved[1], "gain": improved[2]
            } if improved else None,
            "most_failed": {
                "id": failed[0], "name": failed[1], "failures": failed[2]
            } if failed else None,
            "reward_curve_length": len(self.reward_curve),
            "recent_curve": self.reward_curve[-50:],
        }
