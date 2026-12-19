# -*- coding: utf-8 -*-
"""Shared action-space conversions for the CARLA experiments.

The dataset/environment use the physical CARLA convention
``[throttle, steer, brake]`` = ``[0, 1] x [-1, 1] x [0, 1]``.
Diffusion and the continuous-control baselines optimize in a symmetric
``[-1, 1]^3`` space.  Keeping the conversion here prevents the training and
CARLA evaluation paths from silently using different action conventions.
"""

from __future__ import annotations

import numpy as np
import torch


def normalize_action_numpy(action: np.ndarray) -> np.ndarray:
    """Map CARLA actions to the internal symmetric ``[-1, 1]`` space."""
    out = np.asarray(action, dtype=np.float32).copy()
    if out.shape[-1] != 3:
        raise ValueError(f"Expected action dimension 3, got {out.shape}")
    out[..., 0] = 2.0 * out[..., 0] - 1.0  # throttle [0,1] -> [-1,1]
    out[..., 2] = 2.0 * out[..., 2] - 1.0  # brake [0,1] -> [-1,1]
    return np.clip(out, -1.0, 1.0)


def denormalize_action_numpy(action: np.ndarray) -> np.ndarray:
    """Map internal ``[-1, 1]^3`` actions back to CARLA's action space."""
    out = np.asarray(action, dtype=np.float32).copy()
    if out.shape[-1] != 3:
        raise ValueError(f"Expected action dimension 3, got {out.shape}")
    out[..., 0] = 0.5 * (out[..., 0] + 1.0)  # throttle
    out[..., 2] = 0.5 * (out[..., 2] + 1.0)  # brake
    out[..., 0] = np.clip(out[..., 0], 0.0, 1.0)
    out[..., 1] = np.clip(out[..., 1], -1.0, 1.0)
    out[..., 2] = np.clip(out[..., 2], 0.0, 1.0)
    return out


def normalize_action_tensor(action: torch.Tensor) -> torch.Tensor:
    """Torch equivalent of :func:`normalize_action_numpy`."""
    if action.shape[-1] != 3:
        raise ValueError(f"Expected action dimension 3, got {tuple(action.shape)}")
    out = action.clone()
    out[..., 0] = 2.0 * out[..., 0] - 1.0
    out[..., 2] = 2.0 * out[..., 2] - 1.0
    return out.clamp(-1.0, 1.0)


def denormalize_action_tensor(action: torch.Tensor) -> torch.Tensor:
    """Torch equivalent of :func:`denormalize_action_numpy`."""
    if action.shape[-1] != 3:
        raise ValueError(f"Expected action dimension 3, got {tuple(action.shape)}")
    out = action.clone()
    out[..., 0] = 0.5 * (out[..., 0] + 1.0)
    out[..., 2] = 0.5 * (out[..., 2] + 1.0)
    out[..., 0] = out[..., 0].clamp(0.0, 1.0)
    out[..., 1] = out[..., 1].clamp(-1.0, 1.0)
    out[..., 2] = out[..., 2].clamp(0.0, 1.0)
    return out


ACTION_NORMALIZATION_NAME = "carla_to_symmetric_v1"
