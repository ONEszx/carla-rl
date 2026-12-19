"""Unified continuous offline-RL baselines for the expanded Chapter-1 study.

Implemented methods:
  - td3bc: TD3+BC-style deterministic actor with behavior regularization.
  - cql: Conservative Q-Learning with a squashed Gaussian actor.
  - iql: Implicit Q-Learning with expectile value regression and AWR actor.
  - rebrac: ReBRAC-style behavior-regularized TD3 variant.

The models use the project's 307-D state and [throttle, steer, brake] action
interface. Actions are normalized internally to [-1, 1] and converted back at
evaluation time. This file intentionally does not depend on CARLA.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


STATE_DIM = 307
ACTION_DIM = 3


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_action(action: np.ndarray) -> np.ndarray:
    out = action.astype(np.float32, copy=True)
    out[:, 0] = 2.0 * out[:, 0] - 1.0
    out[:, 2] = 2.0 * out[:, 2] - 1.0
    return out


def denormalize_action(action: np.ndarray) -> np.ndarray:
    out = action.astype(np.float32, copy=True)
    out[:, 0] = (out[:, 0] + 1.0) * 0.5
    out[:, 2] = (out[:, 2] + 1.0) * 0.5
    return np.clip(out, np.array([0.0, -1.0, 0.0], dtype=np.float32), 1.0)


class TensorReplay:
    def __init__(self, data_path: str, device: torch.device, max_samples: int = 0):
        with h5py.File(data_path, "r") as f:
            n = len(f["actions"])
            if max_samples and max_samples < n:
                # A contiguous prefix keeps smoke tests fast; scattered HDF5
                # fancy indexing is prohibitively slow for this dataset.
                sl = slice(0, max_samples)
                self.state = f["observations"][sl].astype(np.float32)
                self.next_state = f["next_observations"][sl].astype(np.float32)
                self.action = f["actions"][sl].astype(np.float32)
                self.reward = f["rewards"][sl].astype(np.float32)
                self.done = f["done"][sl].astype(np.float32)
            else:
                self.state = f["observations"][:].astype(np.float32)
                self.next_state = f["next_observations"][:].astype(np.float32)
                self.action = f["actions"][:].astype(np.float32)
                self.reward = f["rewards"][:].astype(np.float32)
                self.done = f["done"][:].astype(np.float32)
        self.action = normalize_action(self.action)
        self.state_mean = self.state.mean(axis=0, keepdims=True)
        self.state_std = self.state.std(axis=0, keepdims=True)
        self.state_std[self.state_std < 1e-5] = 1.0
        self.state = (self.state - self.state_mean) / self.state_std
        self.next_state = (self.next_state - self.state_mean) / self.state_std
        self.device = device

    def sample(self, batch_size: int):
        idx = np.random.randint(0, len(self.state), size=batch_size)
        return tuple(torch.as_tensor(x[idx], device=self.device) for x in (
            self.state, self.action, self.next_state, self.reward[:, None], self.done[:, None]
        ))

    def __len__(self):
        return len(self.state)


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.Mish(),
            nn.Linear(hidden, hidden), nn.Mish(),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class DeterministicActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = MLP(STATE_DIM, ACTION_DIM)

    def forward(self, state):
        return torch.tanh(self.body(state))


class GaussianActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = MLP(STATE_DIM, 2 * ACTION_DIM)
        self.log_std_min = -5.0
        self.log_std_max = 2.0

    def forward(self, state):
        mean, log_std = self.body(state).chunk(2, dim=-1)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, state):
        mean, log_std = self(state)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        z = dist.rsample()
        action = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1.0 - action.pow(2) + 1e-6)
        return action, log_prob.sum(-1, keepdim=True)

    def deterministic(self, state):
        mean, _ = self(state)
        return torch.tanh(mean)


class TwinCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.q1 = MLP(STATE_DIM + ACTION_DIM, 1)
        self.q2 = MLP(STATE_DIM + ACTION_DIM, 1)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.q1(x), self.q2(x)

    def min(self, state, action):
        q1, q2 = self(state, action)
        return torch.minimum(q1, q2)


@dataclass
class TrainConfig:
    method: str
    data: str
    output_dir: str
    seed: int = 0
    device: str = "cuda"
    batch_size: int = 256
    updates: int = 100000
    eval_interval: int = 5000
    max_samples: int = 0
    discount: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4
    hidden: int = 256
    bc_alpha: float = 2.5
    expectile: float = 0.7
    beta: float = 3.0
    cql_alpha: float = 1.0
    cql_n_actions: int = 10
    target_entropy: float = -3.0


def soft_update(target: nn.Module, source: nn.Module, tau: float):
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.mul_(1.0 - tau).add_(tau * sp.data)


def save_checkpoint(output: Path, method: str, actor: nn.Module, critic: nn.Module,
                    value: nn.Module | None, replay: TensorReplay, step: int, config: TrainConfig):
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": method,
        "step": step,
        "state_mean": replay.state_mean.astype(np.float32),
        "state_std": replay.state_std.astype(np.float32),
        "action_normalization": "throttle/brake mapped from [0,1] to [-1,1]; steer unchanged",
        "config": asdict(config),
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
    }
    if value is not None:
        payload["value"] = value.state_dict()
    torch.save(payload, output / f"{method}_step{step}.pt")
    torch.save(payload, output / f"{method}_latest.pt")


def train_td3bc(replay: TensorReplay, cfg: TrainConfig, rebrac: bool = False):
    value = None
    actor = DeterministicActor().to(replay.device)
    actor_target = copy.deepcopy(actor)
    critic = TwinCritic().to(replay.device)
    critic_target = copy.deepcopy(critic)
    ao = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
    co = torch.optim.Adam(critic.parameters(), lr=cfg.lr)
    history = []
    for step in range(1, cfg.updates + 1):
        s, a, ns, r, done = replay.sample(cfg.batch_size)
        with torch.no_grad():
            noise_scale = 0.15 if not rebrac else 0.10
            noise = (torch.randn_like(a) * noise_scale).clamp(-0.5, 0.5)
            next_a = (actor_target(ns) + noise).clamp(-1.0, 1.0)
            target_q = torch.minimum(*critic_target(ns, next_a))
            target = r + (1.0 - done) * cfg.discount * target_q
        q1, q2 = critic(s, a)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        co.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
        co.step()
        if step % 2 == 0:
            pi = actor(s)
            q = critic.min(s, pi)
            q_scale = cfg.bc_alpha / (q.abs().mean().detach() + 1e-5)
            bc_weight = 2.5 if not rebrac else 5.0
            actor_loss = -q_scale * q.mean() + bc_weight * F.mse_loss(pi, a)
            ao.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
            ao.step()
            soft_update(actor_target, actor, cfg.tau)
            soft_update(critic_target, critic, cfg.tau)
        if step % cfg.eval_interval == 0 or step == cfg.updates:
            row = {"step": step, "critic_loss": float(critic_loss.detach()),
                   "actor_loss": float(actor_loss.detach()) if step % 2 == 0 else None}
            history.append(row)
            save_checkpoint(Path(cfg.output_dir), cfg.method, actor, critic, value, replay, step, cfg)
            print(f"[{cfg.method}] step={step} critic={row['critic_loss']:.5f} actor={row['actor_loss']}")
    return actor, critic, None, history


def train_iql(replay: TensorReplay, cfg: TrainConfig):
    actor = GaussianActor().to(replay.device)
    critic = TwinCritic().to(replay.device)
    critic_target = copy.deepcopy(critic)
    value = MLP(STATE_DIM, 1).to(replay.device)
    ao = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
    co = torch.optim.Adam(critic.parameters(), lr=cfg.lr)
    vo = torch.optim.Adam(value.parameters(), lr=cfg.lr)
    history = []
    for step in range(1, cfg.updates + 1):
        # Reward magnitudes in this dataset are much larger than the
        # normalized offline-RL convention; scale for stable IQL targets.
        s, a, ns, r, done = replay.sample(cfg.batch_size)
        r = 0.01 * r
        q1, q2 = critic(s, a)
        q_min = torch.minimum(q1, q2)
        v = value(s)
        diff = q_min.detach() - v
        weight = torch.where(diff > 0, cfg.expectile, 1.0 - cfg.expectile)
        value_loss = (weight * diff.pow(2)).mean()
        vo.zero_grad(set_to_none=True)
        value_loss.backward()
        vo.step()
        with torch.no_grad():
            target_q = (r + (1.0 - done) * cfg.discount * value(ns)).clamp(-100.0, 100.0)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        co.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
        co.step()
        # Advantage-weighted behavior cloning.
        with torch.no_grad():
            adv = (torch.minimum(*critic(s, a)) - value(s)).clamp(-10.0, 10.0)
            weights = torch.exp(cfg.beta * adv).clamp(max=100.0)
        mean, log_std = actor(s)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        # Inverse tanh target avoids requiring an exact density on the bounded action.
        a_clip = a.clamp(-0.999, 0.999)
        target_z = 0.5 * (torch.log1p(a_clip) - torch.log1p(-a_clip))
        actor_loss = (weights * (-dist.log_prob(target_z).sum(-1, keepdim=True))).mean()
        ao.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        ao.step()
        soft_update(critic_target, critic, cfg.tau)
        if step % cfg.eval_interval == 0 or step == cfg.updates:
            row = {"step": step, "critic_loss": float(critic_loss.detach()),
                   "value_loss": float(value_loss.detach()), "actor_loss": float(actor_loss.detach())}
            history.append(row)
            save_checkpoint(Path(cfg.output_dir), cfg.method, actor, critic, value, replay, step, cfg)
            print(f"[{cfg.method}] step={step} critic={row['critic_loss']:.5f} value={row['value_loss']:.5f} actor={row['actor_loss']:.5f}")
    return actor, critic, value, history


def train_cql(replay: TensorReplay, cfg: TrainConfig):
    value = None
    actor = GaussianActor().to(replay.device)
    critic = TwinCritic().to(replay.device)
    target = copy.deepcopy(critic)
    ao = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
    co = torch.optim.Adam(critic.parameters(), lr=cfg.lr)
    history = []
    for step in range(1, cfg.updates + 1):
        s, a, ns, r, done = replay.sample(cfg.batch_size)
        with torch.no_grad():
            next_a, next_logp = actor.sample(ns)
            next_q = target.min(ns, next_a) - 0.2 * next_logp
            target_q = r + (1.0 - done) * cfg.discount * next_q
        q1, q2 = critic(s, a)
        td_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        random_a = torch.empty((cfg.batch_size, cfg.cql_n_actions, ACTION_DIM), device=s.device).uniform_(-1, 1)
        repeated_s = s[:, None, :].expand(-1, cfg.cql_n_actions, -1).reshape(-1, STATE_DIM)
        flat_random = random_a.reshape(-1, ACTION_DIM)
        policy_a, policy_logp = actor.sample(repeated_s)
        q1_rand, q2_rand = critic(repeated_s, flat_random)
        q1_pi, q2_pi = critic(repeated_s, policy_a)
        def conservative(q_rand, q_pi, logp, q_data):
            # CQL penalty: log-sum-exp over sampled actions minus the
            # critic value of the observed dataset action.
            sampled = torch.cat([q_rand, q_pi - logp], dim=1)
            return (torch.logsumexp(sampled.view(cfg.batch_size, -1), dim=1, keepdim=True)
                    - q_data)
        cql_loss = cfg.cql_alpha * (
            conservative(q1_rand, q1_pi, policy_logp, q1)
            + conservative(q2_rand, q2_pi, policy_logp, q2)).mean()
        critic_loss = td_loss + cql_loss
        co.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
        co.step()
        if step % 2 == 0:
            pi, logp = actor.sample(s)
            actor_loss = (0.2 * logp - critic.min(s, pi)).mean()
            ao.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
            ao.step()
            soft_update(target, critic, cfg.tau)
        if step % cfg.eval_interval == 0 or step == cfg.updates:
            row = {"step": step, "critic_loss": float(critic_loss.detach()),
                   "td_loss": float(td_loss.detach()), "cql_loss": float(cql_loss.detach()),
                   "actor_loss": float(actor_loss.detach()) if step % 2 == 0 else None}
            history.append(row)
            save_checkpoint(Path(cfg.output_dir), cfg.method, actor, critic, value, replay, step, cfg)
            print(f"[{cfg.method}] step={step} critic={row['critic_loss']:.5f} cql={row['cql_loss']:.5f} actor={row['actor_loss']}")
    return actor, critic, None, history


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["td3bc", "cql", "iql", "rebrac"], required=True)
    p.add_argument("--data", default="data/easycarla_offline_dataset.hdf5")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--updates", type=int, default=100000)
    p.add_argument("--eval-interval", type=int, default=5000)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--expectile", type=float, default=0.7)
    p.add_argument("--beta", type=float, default=3.0)
    p.add_argument("--cql-alpha", type=float, default=1.0)
    p.add_argument("--cql-n-actions", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)
    cfg = TrainConfig(**vars(args))
    replay = TensorReplay(args.data, device=device, max_samples=args.max_samples)
    print(f"[data] transitions={len(replay)} state_dim={STATE_DIM} device={device}")
    if args.method == "td3bc":
        actor, critic, value, history = train_td3bc(replay, cfg, rebrac=False)
    elif args.method == "rebrac":
        actor, critic, value, history = train_td3bc(replay, cfg, rebrac=True)
    elif args.method == "iql":
        actor, critic, value, history = train_iql(replay, cfg)
    else:
        actor, critic, value, history = train_cql(replay, cfg)
    output = Path(args.output_dir)
    save_checkpoint(output, args.method, actor, critic, value, replay, args.updates, cfg)
    (output / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (output / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    print(f"[saved] {output.resolve()}")


if __name__ == "__main__":
    main()
