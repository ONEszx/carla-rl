# -*- coding: utf-8 -*-
"""
State Representation Encoder for EasyCarla-RL.

A simple MLP-based encoder that maps raw state vectors (307-dim) into a
compact latent representation (64-dim by default).

This encoder is used in two stages:
- Offline: trained via contrastive learning, then frozen
- Online: reused as a shared representation for multiple Q heads
"""

import torch
import torch.nn as nn
from typing import Optional


class StateEncoder(nn.Module):
    """
    MLP encoder for 307-dim state vectors.

    Architecture:
        Linear(307, 256) -> ReLU -> Linear(256, 256) -> ReLU -> Linear(256, latent_dim)

    Args:
        state_dim:        Input state dimension (307 for EasyCarla).
        latent_dim:       Output embedding dimension (default 64).
        hidden_dim:       Hidden layer dimension (default 256).
        use_layer_norm:   Whether to use layer normalization (default False).
    """

    def __init__(
        self,
        state_dim: int = 307,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        use_layer_norm: bool = False,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        # Normalization is configured from dataset statistics and deliberately
        # kept out of state_dict for backward compatibility with old checkpoints.
        self.register_buffer("input_mean", torch.zeros(state_dim), persistent=False)
        self.register_buffer("input_std", torch.ones(state_dim), persistent=False)
        self.register_buffer("invariant_mask", torch.ones(state_dim), persistent=False)
        self.normalization_enabled = False

        layers = [
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        ]

        if use_layer_norm:
            layers.insert(1, nn.LayerNorm(hidden_dim))
            layers.insert(4, nn.LayerNorm(hidden_dim))

        self.encoder = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of state vectors.

        Args:
            x: (batch_size, state_dim) raw state tensor

        Returns:
            (batch_size, latent_dim) embedding tensor
        """
        x = self.preprocess(x)
        return self.encoder(x)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Standardize inputs and remove map-specific global pose features."""
        if not self.normalization_enabled:
            return x
        x = (x - self.input_mean) / self.input_std
        return x * self.invariant_mask

    def configure_preprocessing(
        self,
        mean,
        std,
        invariant_zero_indices=(0, 1, 2),
    ) -> None:
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.input_mean.device).reshape(-1)
        std_t = torch.as_tensor(std, dtype=torch.float32, device=self.input_std.device).reshape(-1)
        if mean_t.numel() != self.state_dim or std_t.numel() != self.state_dim:
            raise ValueError("Encoder normalization statistics do not match state_dim.")
        self.input_mean.copy_(mean_t)
        self.input_std.copy_(std_t.clamp_min(1e-4))
        self.invariant_mask.fill_(1.0)
        for index in invariant_zero_indices:
            if 0 <= int(index) < self.state_dim:
                self.invariant_mask[int(index)] = 0.0
        self.normalization_enabled = True

    def get_preprocessing_config(self) -> dict:
        return {
            "enabled": bool(self.normalization_enabled),
            "mean": self.input_mean.detach().cpu().numpy(),
            "std": self.input_std.detach().cpu().numpy(),
            "invariant_zero_indices": torch.where(self.invariant_mask == 0)[0].cpu().tolist(),
        }

    def get_config(self) -> dict:
        """Return encoder hyperparameters for logging/checkpointing."""
        return {
            "state_dim": self.state_dim,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "feature_mode": "latent",
            "policy_state_dim": self.latent_dim,
        }


class FeatureFusionEncoder(nn.Module):
    """Preserve normalized raw features while augmenting them with a latent code.

    A pure 64-dimensional bottleneck discarded control-relevant details in the
    original experiments. Concatenating normalized invariant raw state with the
    learned latent representation prevents information loss while retaining the
    representation-learning signal.
    """

    def __init__(self, base_encoder: StateEncoder):
        super().__init__()
        self.base_encoder = base_encoder
        self.state_dim = base_encoder.state_dim
        self.latent_dim = base_encoder.latent_dim
        self.hidden_dim = base_encoder.hidden_dim
        self.output_dim = self.state_dim + self.latent_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.base_encoder.preprocess(x)
        latent = self.base_encoder.encoder(normalized)
        return torch.cat([normalized, latent], dim=-1)

    def get_config(self) -> dict:
        config = self.base_encoder.get_config()
        config.update({"feature_mode": "raw_plus_latent", "policy_state_dim": self.output_dim})
        return config

    def get_preprocessing_config(self) -> dict:
        return self.base_encoder.get_preprocessing_config()


def configure_encoder_from_checkpoint(encoder: StateEncoder, checkpoint: dict) -> StateEncoder:
    """Apply optional normalization metadata while keeping old checkpoints valid."""
    preprocessing = checkpoint.get("preprocessing") or {}
    if preprocessing.get("enabled", False):
        encoder.configure_preprocessing(
            preprocessing["mean"],
            preprocessing["std"],
            preprocessing.get("invariant_zero_indices", (0, 1, 2)),
        )
    return encoder


def build_encoder_from_checkpoint(checkpoint: dict, device, feature_mode=None):
    """Construct a latent or raw+latent encoder from a saved checkpoint."""
    config = checkpoint.get("config", {})
    saved_mode = config.get("feature_mode", "latent")
    mode = feature_mode or saved_mode
    base = StateEncoder(
        state_dim=config.get("state_dim", 307),
        latent_dim=config.get("latent_dim", 64),
        hidden_dim=config.get("hidden_dim", 256),
    ).to(device)

    state_dict = checkpoint["encoder_state_dict"]
    if any(key.startswith("base_encoder.") for key in state_dict):
        base_state = {key[len("base_encoder."):]: value for key, value in state_dict.items() if key.startswith("base_encoder.")}
        base.load_state_dict(base_state)
    else:
        base.load_state_dict(state_dict)
    configure_encoder_from_checkpoint(base, checkpoint)

    if mode == "raw_plus_latent":
        return FeatureFusionEncoder(base).to(device), config
    return base, config


class ContrastiveLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross-Entropy (InfoNCE) loss.

    For a batch of (anchor, positive) pairs, this loss pulls anchors closer
    to their positives and pushes them away from other negatives in the batch.

    Args:
        temperature: Scaling factor for logits (default 0.07).
                     Smaller values make the distribution sharper.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        anchors: torch.Tensor,
        positives: torch.Tensor,
        negatives: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss.

        Args:
            anchors:   (batch_size, latent_dim) anchor embeddings
            positives: (batch_size, latent_dim) positive embeddings
            negatives: (batch_size, num_negatives, latent_dim) optional explicit negatives.
                      If None, use all other embeddings in the batch as negatives.

        Returns:
            Scalar loss
        """
        batch_size = anchors.shape[0]

        # Normalize embeddings
        anchors = torch.nn.functional.normalize(anchors, dim=-1)
        positives = torch.nn.functional.normalize(positives, dim=-1)

        # Compute similarity between anchors and positives
        pos_sim = (anchors * positives).sum(dim=-1)  # (batch_size,)

        if negatives is None:
            # Use in-batch negatives (standard InfoNCE)
            all_embeds = torch.cat([anchors, positives], dim=0)
            all_embeds = torch.nn.functional.normalize(all_embeds, dim=-1)

            # Full similarity matrix
            sim_matrix = torch.mm(all_embeds, all_embeds.T) / self.temperature

            # Mask out self-similarity (diagonal)
            mask = torch.eye(2 * batch_size, device=sim_matrix.device).bool()
            sim_matrix.masked_fill_(mask, float("-inf"))

            # Each anchor's matching positive is already present in the
            # similarity matrix at column batch_size + i. Use that entry as
            # the sole positive class. The previous implementation prepended
            # pos_sim while also leaving the same positive in sim_matrix,
            # which duplicated the positive and incorrectly treated one copy
            # as a negative in the in-batch-negative path.
            target = torch.arange(batch_size, device=sim_matrix.device)
            positive_idx = target + batch_size
            logits = sim_matrix[target]
            target_idx = positive_idx
        else:
            negatives = torch.nn.functional.normalize(negatives, dim=-1)
            neg_sim = (anchors.unsqueeze(1) * negatives).sum(dim=-1)  # (batch, num_neg)

            logits = torch.cat([pos_sim.unsqueeze(-1) / self.temperature, neg_sim / self.temperature], dim=-1)
            target_idx = torch.zeros(batch_size, dtype=torch.long, device=logits.device)

        loss = torch.nn.functional.cross_entropy(logits, target_idx)
        return loss