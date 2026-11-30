"""Risk-calibrated active experience selection for Chapter 2."""
from __future__ import annotations
from typing import Dict
import numpy as np
import torch
from .normalization import RollingRobustNormalizer


class ActiveExperienceSelector:
    """Separates safe action execution from informative experience retention."""

    def __init__(self, uncertainty_weight=0.45, novelty_weight=0.30, cost_weight=0.25,
                 retain_threshold=0.5, regular_keep_probability=0.15, max_memory_size=5000,
                 action_risk_penalty=0.35):
        self.uncertainty_weight = float(uncertainty_weight)
        self.novelty_weight = float(novelty_weight)
        self.cost_weight = float(cost_weight)
        self.retain_threshold = float(retain_threshold)
        self.regular_keep_probability = float(np.clip(regular_keep_probability, 0.0, 1.0))
        self.max_memory_size = int(max_memory_size)
        self.action_risk_penalty = float(action_risk_penalty)
        self._reference_embeddings = []
        self._online_embeddings = []
        self.uncertainty_norm = RollingRobustNormalizer()
        self.novelty_norm = RollingRobustNormalizer()
        self.cost_norm = RollingRobustNormalizer()

    def score_actions(self, q_mean: torch.Tensor, uncertainty: torch.Tensor) -> torch.Tensor:
        """Risk-averse candidate score. High uncertainty is penalized, never rewarded."""
        q_scale = q_mean.std(unbiased=False).clamp_min(1e-6)
        u_scale = uncertainty.std(unbiased=False).clamp_min(1e-6)
        q_z = (q_mean - q_mean.mean()) / q_scale
        u_z = (uncertainty - uncertainty.mean()) / u_scale
        return q_z - self.action_risk_penalty * u_z

    def retention_decision(self, uncertainty: float, novelty: float, cost: float) -> Dict[str, float]:
        u = self.uncertainty_norm.normalize(uncertainty, update=True)
        n = self.novelty_norm.normalize(novelty, update=True)
        c = self.cost_norm.normalize(abs(cost), update=True)
        # Positive-part scoring avoids treating unusually safe/common samples as negative evidence.
        score = (self.uncertainty_weight * max(0.0, u)
                 + self.novelty_weight * max(0.0, n)
                 + self.cost_weight * max(0.0, c))
        is_key = bool(score >= self.retain_threshold)
        keep_regular = bool(np.random.random() < self.regular_keep_probability)
        return {"score": float(score), "is_key": is_key, "keep_regular": keep_regular,
                "uncertainty_norm": float(u), "novelty_norm": float(n), "cost_norm": float(c)}

    def update_reference_memory(self, embeddings: np.ndarray) -> None:
        self._reference_embeddings.extend(np.asarray(embeddings, dtype=np.float32))
        self._reference_embeddings = self._reference_embeddings[-self.max_memory_size:]

    def update_online_memory(self, embedding: np.ndarray) -> None:
        self._online_embeddings.append(np.asarray(embedding, dtype=np.float32))
        self._online_embeddings = self._online_embeddings[-self.max_memory_size:]

    def novelty_score(self, embedding: np.ndarray) -> float:
        memories = self._reference_embeddings + self._online_embeddings
        if not memories:
            return 0.0
        query = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        memory = np.asarray(memories, dtype=np.float32)
        return float(np.min(np.linalg.norm(memory - query, axis=1)))

    def summarize(self):
        return {"reference_memory": len(self._reference_embeddings), "online_memory": len(self._online_embeddings)}
