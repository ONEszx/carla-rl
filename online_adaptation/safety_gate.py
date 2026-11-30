"""Safety gate for uncertainty-aware action candidates."""
from __future__ import annotations
import numpy as np
import torch


class SafetyGate:
    def __init__(self, absolute_uncertainty_threshold: float = float("inf"), fallback_brake: float = 0.35):
        self.threshold = float(absolute_uncertainty_threshold)
        self.fallback_brake = float(np.clip(fallback_brake, 0.0, 1.0))

    def choose(self, candidate_actions, risk_scores: torch.Tensor, uncertainties: torch.Tensor):
        best = int(torch.argmax(risk_scores).item())
        gated = False
        if float(uncertainties[best].item()) > self.threshold:
            best = int(torch.argmin(uncertainties).item())
            gated = True
        action = np.asarray(candidate_actions[best], dtype=np.float32).copy()
        # If every candidate is outside the calibrated uncertainty region, reduce acceleration.
        if gated and float(torch.min(uncertainties).item()) > self.threshold:
            action[1] = min(float(action[1]), 0.0)
            action[2] = max(float(action[2]), self.fallback_brake)
        return action, best, gated
