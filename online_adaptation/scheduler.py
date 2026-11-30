"""Stable offline/online replay scheduling with smoothed performance signals."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class AdaptiveReplayScheduler:
    start_offline_ratio: float = 0.85
    end_offline_ratio: float = 0.50
    warmup_epochs: int = 2
    ramp_epochs: int = 6
    smoothing: float = 0.8
    _reward_ema: float | None = field(default=None, init=False)
    _cost_ema: float | None = field(default=None, init=False)

    def ratio_for_epoch(self, epoch: int, retention_rate: float = 0.0,
                        reward: float | None = None, cost: float | None = None) -> float:
        epoch = max(1, int(epoch))
        progress = 0.0 if epoch <= self.warmup_epochs else min(1.0, (epoch-self.warmup_epochs)/max(1, self.ramp_epochs))
        ratio = self.start_offline_ratio + progress * (self.end_offline_ratio-self.start_offline_ratio)
        reward_delta = cost_delta = 0.0
        if reward is not None:
            old = self._reward_ema
            self._reward_ema = float(reward) if old is None else self.smoothing*old + (1-self.smoothing)*float(reward)
            reward_delta = 0.0 if old is None else self._reward_ema-old
        if cost is not None:
            old = self._cost_ema
            self._cost_ema = float(cost) if old is None else self.smoothing*old + (1-self.smoothing)*float(cost)
            cost_delta = 0.0 if old is None else self._cost_ema-old
        if epoch > 1:
            if retention_rate < 0.05:
                ratio += 0.05
            elif retention_rate > 0.50:
                ratio -= 0.03
        if reward_delta < 0.0:
            ratio += 0.04
        if cost_delta > 0.0:
            ratio += 0.06
        return float(np.clip(ratio, 0.10, 0.95))
