"""
Animation manager providing fade, pulse, glow, scale and interpolation helpers.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, Optional, Tuple


class AnimType(Enum):
    FADE_IN = auto()
    FADE_OUT = auto()
    PULSE = auto()
    GLOW = auto()
    SCALE = auto()
    ROTATE = auto()


@dataclass
class Animation:
    anim_type: AnimType
    duration: float
    start_time: float = field(default_factory=time.perf_counter)
    start_value: float = 0.0
    end_value: float = 1.0
    loop: bool = False
    finished: bool = False

    def progress(self, now: Optional[float] = None) -> float:
        now = now if now is not None else time.perf_counter()
        t = (now - self.start_time) / max(1e-6, self.duration)
        if self.loop:
            t = t % 1.0
        else:
            if t >= 1.0:
                self.finished = True
                t = 1.0
        return t

    def value(self, now: Optional[float] = None) -> float:
        t = self.progress(now)
        # Smoothstep
        t = t * t * (3.0 - 2.0 * t)
        return self.start_value + (self.end_value - self.start_value) * t


class AnimationManager:
    """Tracks named animations and provides common easing helpers."""

    def __init__(self) -> None:
        self._anims: Dict[str, Animation] = {}

    def start(
        self,
        name: str,
        anim_type: AnimType,
        duration: float = 0.5,
        start_value: float = 0.0,
        end_value: float = 1.0,
        loop: bool = False,
    ) -> None:
        self._anims[name] = Animation(
            anim_type=anim_type,
            duration=duration,
            start_value=start_value,
            end_value=end_value,
            loop=loop,
        )

    def stop(self, name: str) -> None:
        self._anims.pop(name, None)

    def get(self, name: str, default: float = 0.0) -> float:
        anim = self._anims.get(name)
        if anim is None:
            return default
        val = anim.value()
        if anim.finished and not anim.loop:
            self._anims.pop(name, None)
        return val

    def is_active(self, name: str) -> bool:
        return name in self._anims and not self._anims[name].finished

    def update(self, dt: float) -> None:
        """Remove finished non-looping animations."""
        finished = [k for k, a in self._anims.items() if a.finished and not a.loop]
        for k in finished:
            del self._anims[k]

    def pulse(self, name: str, duration: float = 0.8) -> float:
        """Return a 0..1..0 pulse value; auto-starts if missing."""
        if name not in self._anims:
            self.start(name, AnimType.PULSE, duration=duration, loop=True)
        t = self._anims[name].progress()
        return 0.5 + 0.5 * math.sin(t * math.pi * 2)

    def glow(self, name: str, duration: float = 1.2) -> float:
        if name not in self._anims:
            self.start(name, AnimType.GLOW, duration=duration, loop=True)
        t = self._anims[name].progress()
        return 0.4 + 0.6 * abs(math.sin(t * math.pi))

    def fade_in(self, name: str, duration: float = 0.35) -> float:
        if name not in self._anims:
            self.start(name, AnimType.FADE_IN, duration=duration, start_value=0.0, end_value=1.0)
        return self.get(name, 1.0)

    def fade_out(self, name: str, duration: float = 0.35) -> float:
        if name not in self._anims:
            self.start(name, AnimType.FADE_OUT, duration=duration, start_value=1.0, end_value=0.0)
        return self.get(name, 0.0)

    def lerp(self, a: float, b: float, t: float) -> float:
        return a + (b - a) * max(0.0, min(1.0, t))

    def reset(self) -> None:
        self._anims.clear()
