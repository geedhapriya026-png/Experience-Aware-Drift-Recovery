"""
Noise generation utilities used by the drift engine.
Provides Gaussian, Uniform, White, Bias, Random-Walk, Brownian and Pink sources.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


class GaussianNoise:
    """Zero-mean Gaussian noise source."""

    def __init__(self, std: float = 1.0, seed: Optional[int] = None) -> None:
        self.std = max(0.0, std)
        self._rng = np.random.default_rng(seed)

    def sample(self) -> float:
        if self.std <= 0.0:
            return 0.0
        return float(self._rng.normal(0.0, self.std))

    def sample_pair(self) -> tuple[float, float]:
        return self.sample(), self.sample()

    def set_std(self, std: float) -> None:
        self.std = max(0.0, std)


class UniformNoise:
    """Zero-mean uniform noise in [-amplitude, +amplitude]."""

    def __init__(self, amplitude: float = 1.0, seed: Optional[int] = None) -> None:
        self.amplitude = max(0.0, amplitude)
        self._rng = np.random.default_rng(seed)

    def sample(self) -> float:
        if self.amplitude <= 0.0:
            return 0.0
        return float(self._rng.uniform(-self.amplitude, self.amplitude))

    def set_amplitude(self, amplitude: float) -> None:
        self.amplitude = max(0.0, amplitude)


class WhiteNoise:
    """Alias for high-frequency Gaussian white noise."""

    def __init__(self, std: float = 1.0, seed: Optional[int] = None) -> None:
        self._gauss = GaussianNoise(std=std, seed=seed)

    def sample(self) -> float:
        return self._gauss.sample()

    def set_std(self, std: float) -> None:
        self._gauss.set_std(std)


class BiasNoise:
    """Constant or slowly varying bias."""

    def __init__(
        self,
        initial_bias: float = 0.0,
        drift_rate: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        self.bias = initial_bias
        self.drift_rate = drift_rate
        self._rng = np.random.default_rng(seed)

    def update(self, dt: float) -> float:
        if self.drift_rate != 0.0:
            self.bias += float(self._rng.normal(0.0, abs(self.drift_rate))) * dt
        return self.bias

    def sample(self) -> float:
        return self.bias

    def reset(self, value: float = 0.0) -> None:
        self.bias = value


class RandomWalk:
    """Integrated white noise – classic random-walk process."""

    def __init__(
        self,
        process_std: float = 0.01,
        seed: Optional[int] = None,
    ) -> None:
        self.process_std = max(0.0, process_std)
        self.value = 0.0
        self._rng = np.random.default_rng(seed)

    def update(self, dt: float) -> float:
        if self.process_std > 0.0:
            self.value += float(self._rng.normal(0.0, self.process_std)) * math.sqrt(max(dt, 1e-9))
        return self.value

    def reset(self) -> None:
        self.value = 0.0


class BrownianMotion:
    """
    Standard Brownian motion (Wiener process).
    Functionally identical to RandomWalk with unit diffusion coefficient scaling.
    """

    def __init__(
        self,
        diffusion: float = 0.01,
        seed: Optional[int] = None,
    ) -> None:
        self.diffusion = max(0.0, diffusion)
        self.value = 0.0
        self._rng = np.random.default_rng(seed)

    def update(self, dt: float) -> float:
        if self.diffusion > 0.0:
            self.value += float(self._rng.normal(0.0, 1.0)) * math.sqrt(max(dt, 1e-9) * self.diffusion)
        return self.value

    def reset(self) -> None:
        self.value = 0.0


class OrnsteinUhlenbeck:
    """
    Mean-reverting noise useful for modelling temporary slip events
    that eventually die out.
    """

    def __init__(
        self,
        theta: float = 0.8,
        sigma: float = 0.15,
        mu: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        self.theta = theta
        self.sigma = sigma
        self.mu = mu
        self.value = 0.0
        self._rng = np.random.default_rng(seed)

    def update(self, dt: float) -> float:
        dW = float(self._rng.normal(0.0, 1.0)) * math.sqrt(max(dt, 1e-9))
        self.value += self.theta * (self.mu - self.value) * dt + self.sigma * dW
        return self.value

    def reset(self) -> None:
        self.value = 0.0


class PinkNoise:
    """Simple 1/f-style noise approximated by summed random walks."""

    def __init__(self, std: float = 0.05, octaves: int = 4, seed: Optional[int] = None) -> None:
        self.std = std
        self._walks = [
            RandomWalk(process_std=std / (i + 1), seed=(seed or 0) + i * 17)
            for i in range(octaves)
        ]

    def update(self, dt: float) -> float:
        total = sum(w.update(dt) for w in self._walks)
        return total / max(1, len(self._walks))

    def reset(self) -> None:
        for w in self._walks:
            w.reset()
