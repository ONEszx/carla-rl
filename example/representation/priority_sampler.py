# -*- coding: utf-8 -*-
"""Priority sampling utilities for Chapter 1 offline training.

The sampler separates a static priority distribution from the training-time
mixture coefficient.  This makes the following two experiments explicit:

* ``static_priority``: lambda=1 from the first epoch;
* ``adaptive_priority``: lambda increases from 0 to 1 during training.

The priority file must contain one score for every transition in the replay
buffer.  A stale or partially indexed score file is rejected instead of being
silently applied to the wrong transitions.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np


class PrioritySampler:
    """Convert precomputed novelty scores into a sampling distribution."""

    def __init__(
        self,
        priority_path: Optional[str] = None,
        priority_power: float = 2.0,
        priority_offset: float = 1e-6,
        max_priority_weight: float = 20.0,
        uniform_mix: float = 0.0,
        device: str = "cpu",
    ):
        self.priority_power = float(priority_power)
        self.priority_offset = float(priority_offset)
        self.max_priority_weight = max_priority_weight
        # Kept for backward compatibility. New code controls the mixture with
        # set_lambda() so that lambda can change with training progress.
        self.uniform_mix = float(np.clip(uniform_mix, 0.0, 1.0))
        self.device = device

        self.priority_scores: Optional[np.ndarray] = None
        self.priority_probs: Optional[np.ndarray] = None
        self.sampling_probs: Optional[np.ndarray] = None
        self.lambda_value = 0.0
        self._enabled = False

        if priority_path is not None and os.path.exists(priority_path):
            self._load_scores(priority_path)
        elif priority_path is not None:
            raise FileNotFoundError(f"Priority score file not found: {priority_path}")

    def _load_scores(self, priority_path: str) -> None:
        with np.load(priority_path, allow_pickle=False) as data:
            if "scores" in data:
                scores = np.asarray(data["scores"], dtype=np.float32).reshape(-1)
            elif "raw_scores" in data:
                raw = np.asarray(data["raw_scores"], dtype=np.float32).reshape(-1)
                lo, hi = float(raw.min()), float(raw.max())
                scores = (raw - lo) / (hi - lo) if hi > lo else np.zeros_like(raw)
            else:
                raise ValueError(f"No 'scores' or 'raw_scores' in {priority_path}")

            if "indices" in data:
                indices = np.asarray(data["indices"]).reshape(-1)
                # A score file with a partial index array is ambiguous: the
                # sampler cannot know which score belongs to which transition.
                if len(indices) != len(scores) or not np.array_equal(
                    indices.astype(np.int64), np.arange(len(scores), dtype=np.int64)
                ):
                    raise ValueError(
                        "Priority file indices are not aligned with scores. "
                        "Regenerate priority_scores.npz for the current dataset."
                    )

        if scores.size == 0 or not np.all(np.isfinite(scores)):
            raise ValueError("Priority scores are empty or contain NaN/Inf")
        scores = np.maximum(scores, 0.0)
        self.priority_scores = scores
        print(f"[PrioritySampler] Loaded {len(scores):,} priority scores from {priority_path}")
        print(f"  Score range: [{scores.min():.4f}, {scores.max():.4f}]")

        self._build_priority_probs()
        # Start disabled until the training loop sets lambda. This prevents a
        # priority file from changing sampling before the schedule is known.
        self.set_lambda(0.0)
        self._enabled = True

    def _build_priority_probs(self) -> None:
        scores = self.priority_scores + self.priority_offset
        weights = np.power(scores, self.priority_power).astype(np.float64)
        if self.max_priority_weight is not None and self.max_priority_weight > 0:
            mean_weight = float(weights.mean())
            if np.isfinite(mean_weight) and mean_weight > 0:
                weights = np.minimum(weights, mean_weight * self.max_priority_weight)
        total = float(weights.sum())
        if total <= 0 or not np.isfinite(total):
            self.priority_probs = np.full(len(weights), 1.0 / len(weights), dtype=np.float64)
        else:
            self.priority_probs = weights / total

    def set_lambda(self, value: float) -> None:
        """Set the priority contribution in ``P=(1-lambda)U+lambda P_priority``."""
        if self.priority_probs is None:
            self.lambda_value = 0.0
            self.sampling_probs = None
            return
        self.lambda_value = float(np.clip(value, 0.0, 1.0))
        uniform = np.full(len(self.priority_probs), 1.0 / len(self.priority_probs))
        self.sampling_probs = (
            (1.0 - self.lambda_value) * uniform
            + self.lambda_value * self.priority_probs
        ).astype(np.float64)
        self.sampling_probs /= self.sampling_probs.sum()

    def sample_indices(self, batch_size: int) -> np.ndarray:
        if self.sampling_probs is None:
            if self.priority_scores is None:
                raise RuntimeError("PrioritySampler has no scores loaded")
            return np.random.randint(0, len(self.priority_scores), size=batch_size)
        return np.random.choice(
            len(self.sampling_probs), size=batch_size, replace=True, p=self.sampling_probs
        )

    def get_weights(self, indices: np.ndarray) -> np.ndarray:
        """Return normalized priority weights for optional diagnostics."""
        if self.priority_probs is None:
            return np.ones(len(indices), dtype=np.float32)
        values = self.priority_probs[np.asarray(indices, dtype=np.int64)]
        return (values / max(values.mean(), 1e-12)).astype(np.float32)

    @property
    def is_enabled(self) -> bool:
        return self._enabled and self.priority_probs is not None and self.priority_power > 0

    def summary(self) -> str:
        if not self._enabled:
            return "PrioritySampler: disabled"
        return (
            f"PrioritySampler: enabled | power={self.priority_power} | "
            f"lambda={self.lambda_value:.3f} | scores={len(self.priority_scores):,}"
        )


class PriorityBuffer:
    """Replay-buffer wrapper that samples according to ``PrioritySampler``."""

    def __init__(self, base_buffer, priority_sampler: Optional[PrioritySampler] = None):
        self.base_buffer = base_buffer
        self.priority_sampler = priority_sampler
        if priority_sampler is not None and priority_sampler.priority_scores is not None:
            if len(priority_sampler.priority_scores) != len(base_buffer):
                raise ValueError(
                    f"Priority score count {len(priority_sampler.priority_scores)} does not "
                    f"match replay buffer size {len(base_buffer)}."
                )

    def sample(self, batch_size: int) -> tuple:
        if self.priority_sampler is not None and self.priority_sampler.is_enabled:
            return self.base_buffer.sample_indices(
                self.priority_sampler.sample_indices(batch_size)
            )
        return self.base_buffer.sample(batch_size)

    def __len__(self) -> int:
        return len(self.base_buffer)

    def add(self, *args, **kwargs):
        return self.base_buffer.add(*args, **kwargs)
