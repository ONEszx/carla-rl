"""Streaming robust normalization used by online selection signals."""
from __future__ import annotations
from collections import deque
import numpy as np


class RollingRobustNormalizer:
    def __init__(self, window_size: int = 2048, warmup: int = 32, clip: float = 5.0):
        self.values = deque(maxlen=max(32, int(window_size)))
        self.warmup = max(4, int(warmup))
        self.clip = float(clip)

    def update(self, value: float) -> None:
        if np.isfinite(value):
            self.values.append(float(value))

    def normalize(self, value: float, update: bool = False) -> float:
        value = float(value)
        if len(self.values) < self.warmup:
            result = 0.0 if not np.isfinite(value) else value
        else:
            arr = np.asarray(self.values, dtype=np.float32)
            median = float(np.median(arr))
            q25, q75 = np.percentile(arr, [25.0, 75.0])
            scale = max(float(q75 - q25), 1e-6)
            result = (value - median) / scale
        result = float(np.clip(result, -self.clip, self.clip))
        if update:
            self.update(value)
        return result

    def state_dict(self):
        return {"values": list(self.values), "warmup": self.warmup, "clip": self.clip, "maxlen": self.values.maxlen}
