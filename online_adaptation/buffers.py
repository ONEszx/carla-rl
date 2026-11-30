"""Replay buffers for offline-to-online adaptation.

The online buffers are deliberately separated into a representative stream buffer
and a high-information key buffer. This avoids training only on rare/high-risk
transitions while retaining sample-efficient emphasis on informative events.
"""
from __future__ import annotations

from typing import Iterable, Sequence, Tuple
import numpy as np
import torch

Batch = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class ArrayReplayBuffer:
    """Read-mostly replay backed by dense numpy arrays (normally offline data)."""

    def __init__(self, obs, act, next_obs, rew, done):
        self.obs = np.asarray(obs, dtype=np.float32)
        self.act = np.asarray(act, dtype=np.float32)
        self.next_obs = np.asarray(next_obs, dtype=np.float32)
        self.rew = np.asarray(rew, dtype=np.float32).reshape(-1, 1)
        self.not_done = 1.0 - np.asarray(done, dtype=np.float32).reshape(-1, 1)
        self.device = torch.device("cpu")

    def __len__(self):
        return len(self.obs)

    def to(self, device):
        self.device = torch.device(device)
        return self

    def sample(self, batch_size: int) -> Batch:
        if len(self) == 0:
            raise ValueError("Replay buffer is empty.")
        idx = np.random.randint(0, len(self), size=int(batch_size))
        return self.sample_indices(idx)

    def sample_indices(self, indices) -> Batch:
        idx = np.asarray(indices, dtype=np.int64)
        arrays = (self.obs[idx], self.act[idx], self.next_obs[idx], self.rew[idx], self.not_done[idx])
        return tuple(torch.from_numpy(x).float().to(self.device) for x in arrays)


class OnlineReplayBuffer:
    """Bounded appendable ring buffer without repeated full-array concatenation."""

    def __init__(self, obs_dim: int, action_dim: int, capacity: int = 100_000):
        self.capacity = max(1, int(capacity))
        self.obs = np.empty((self.capacity, int(obs_dim)), dtype=np.float32)
        self.act = np.empty((self.capacity, int(action_dim)), dtype=np.float32)
        self.next_obs = np.empty((self.capacity, int(obs_dim)), dtype=np.float32)
        self.rew = np.empty((self.capacity, 1), dtype=np.float32)
        self.not_done = np.empty((self.capacity, 1), dtype=np.float32)
        self.size = 0
        self.pos = 0
        self.device = torch.device("cpu")

    def __len__(self):
        return self.size

    def to(self, device):
        self.device = torch.device(device)
        return self

    def append(self, obs, act, next_obs, rew, done):
        i = self.pos
        self.obs[i] = np.asarray(obs, dtype=np.float32)
        self.act[i] = np.asarray(act, dtype=np.float32)
        self.next_obs[i] = np.asarray(next_obs, dtype=np.float32)
        self.rew[i, 0] = float(rew)
        self.not_done[i, 0] = 1.0 - float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Batch:
        if self.size == 0:
            raise ValueError("Online replay buffer is empty.")
        idx = np.random.randint(0, self.size, size=int(batch_size))
        arrays = (self.obs[idx], self.act[idx], self.next_obs[idx], self.rew[idx], self.not_done[idx])
        return tuple(torch.from_numpy(x).float().to(self.device) for x in arrays)


class MultiSourceReplayBuffer:
    """Samples offline, regular-online and key-online transitions in one batch."""

    def __init__(self, offline, regular_online, key_online, offline_ratio: float, key_online_ratio: float = 0.6):
        self.offline = offline
        self.regular_online = regular_online
        self.key_online = key_online
        self.offline_ratio = float(np.clip(offline_ratio, 0.0, 1.0))
        self.key_online_ratio = float(np.clip(key_online_ratio, 0.0, 1.0))
        self.device = offline.device

    def __len__(self):
        return len(self.offline) + len(self.regular_online) + len(self.key_online)

    @staticmethod
    def _concat(parts: Sequence[Batch]) -> Batch:
        return tuple(torch.cat(items, dim=0) for items in zip(*parts))

    def sample(self, batch_size: int) -> Batch:
        batch_size = int(batch_size)
        if len(self.regular_online) + len(self.key_online) == 0:
            return self.offline.sample(batch_size)

        n_offline = int(round(batch_size * self.offline_ratio))
        n_online = batch_size - n_offline
        if len(self.key_online) == 0:
            n_key, n_regular = 0, n_online
        elif len(self.regular_online) == 0:
            n_key, n_regular = n_online, 0
        else:
            n_key = int(round(n_online * self.key_online_ratio))
            n_regular = n_online - n_key

        parts = []
        if n_offline > 0:
            parts.append(self.offline.sample(n_offline))
        if n_regular > 0:
            parts.append(self.regular_online.sample(n_regular))
        if n_key > 0:
            parts.append(self.key_online.sample(n_key))
        return self._concat(parts)
