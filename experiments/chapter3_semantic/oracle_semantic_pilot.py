"""Oracle-semantic pilot for Chapter 3.

This is an inexpensive *offline upper-bound/proxy* experiment, not the final
CARLA online-RL result.  It asks whether short-horizon expert semantics derived
from future expert motion improve action-decision prediction on held-out
Town03 episodes.

Compared models:
  1) state-only behavioral policy
  2) state + oracle semantic adapter
  3) the semantic model evaluated with shuffled/zero semantics

If oracle semantics do not help this proxy, conditioning the full Diffusion-QL
policy on the same semantics is unlikely to be worthwhile without redesigning
the labels/reward/fusion.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


MANEUVER_NAMES = ["keep_lane", "lane_change_left", "lane_change_right"]
SPEED_NAMES = ["accelerate", "cruise", "decelerate", "stop"]
ACTION_NAMES = ["throttle", "steer", "brake"]


@dataclass
class Metrics:
    mse: float
    mae: float
    throttle_mae: float
    steer_mae: float
    brake_mae: float
    lateral_decision_accuracy: float
    longitudinal_decision_accuracy: float


class StateOnlyPolicy(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim), nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim), nn.Mish(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, state: torch.Tensor, semantic: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(state)


class SemanticConditionedPolicy(nn.Module):
    """Small semantic adapter plus a residual-style fusion head."""

    def __init__(self, state_dim: int, semantic_dim: int = 7, hidden_dim: int = 256):
        super().__init__()
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim), nn.Mish(),
        )
        self.semantic_adapter = nn.Sequential(
            nn.Linear(semantic_dim, 32), nn.Mish(),
            nn.Linear(32, 64), nn.LayerNorm(64),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + 64, hidden_dim), nn.Mish(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, state: torch.Tensor, semantic: torch.Tensor) -> torch.Tensor:
        h_state = self.state_encoder(state)
        h_semantic = self.semantic_adapter(semantic)
        return self.fusion(torch.cat([h_state, h_semantic], dim=-1))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def episode_ids_from_done(done: np.ndarray) -> np.ndarray:
    # Transition i belongs to the current episode; increment only after its done flag.
    return np.concatenate(([0], np.cumsum(done[:-1].astype(np.int64))))


def make_oracle_semantics(meta: np.ndarray, future_meta: np.ndarray,
                          lateral_threshold: float, speed_delta_threshold: float,
                          stop_speed: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create 7-d one-hot labels from future expert displacement and speed.

    meta columns are [x, y, yaw(rad), speed].  Positive local lateral motion is
    assigned to lane_change_left; the sign convention is only a stable class
    identifier in this pilot and should later be replaced by CARLA lane IDs.
    """
    dx = future_meta[:, 0] - meta[:, 0]
    dy = future_meta[:, 1] - meta[:, 1]
    yaw = meta[:, 2]
    lateral = -np.sin(yaw) * dx + np.cos(yaw) * dy

    maneuver = np.zeros(len(meta), dtype=np.int64)
    maneuver[lateral > lateral_threshold] = 1
    maneuver[lateral < -lateral_threshold] = 2

    speed_now = meta[:, 3]
    speed_future = future_meta[:, 3]
    delta_v = speed_future - speed_now
    speed_mode = np.ones(len(meta), dtype=np.int64)  # cruise
    speed_mode[delta_v > speed_delta_threshold] = 0  # accelerate
    speed_mode[delta_v < -speed_delta_threshold] = 2  # decelerate
    speed_mode[speed_future < stop_speed] = 3  # stop has priority

    semantic = np.zeros((len(meta), 7), dtype=np.float32)
    semantic[np.arange(len(meta)), maneuver] = 1.0
    semantic[np.arange(len(meta)), 3 + speed_mode] = 1.0
    return semantic, maneuver, speed_mode


def balanced_sample(indices: np.ndarray, joint_class: np.ndarray, max_samples: int,
                    rng: np.random.RandomState) -> np.ndarray:
    """Stratified sampling that preserves all rare classes before filling the rest."""
    if max_samples <= 0 or len(indices) <= max_samples:
        return np.sort(indices)
    classes = np.unique(joint_class[indices])
    quota = max(1, max_samples // max(1, len(classes)))
    chosen = []
    remaining = []
    for cls in classes:
        cls_idx = indices[joint_class[indices] == cls]
        rng.shuffle(cls_idx)
        chosen.extend(cls_idx[:quota].tolist())
        remaining.extend(cls_idx[quota:].tolist())
    if len(chosen) < max_samples and remaining:
        remaining = np.asarray(remaining, dtype=np.int64)
        rng.shuffle(remaining)
        chosen.extend(remaining[:max_samples - len(chosen)].tolist())
    chosen = np.asarray(chosen[:max_samples], dtype=np.int64)
    rng.shuffle(chosen)
    return np.sort(chosen)


def read_rows(dataset, indices: np.ndarray) -> np.ndarray:
    # h5py fancy indices must be strictly increasing.
    indices = np.asarray(indices, dtype=np.int64)
    order = np.argsort(indices)
    sorted_idx = indices[order]
    values = dataset[sorted_idx]
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return values[inverse]


def build_dataset(args):
    rng = np.random.RandomState(args.seed)
    with h5py.File(args.data, "r") as f:
        done = f["done"][:].astype(bool)
        # Sequential full-array reads are much faster than tens of thousands of
        # sparse HDF5 fancy-index reads on this multi-GB dataset. The full state
        # array is about 1.37 GB and is released after sampled tensors are built.
        observations_all = f["observations"][:].astype(np.float32)
        actions_all = f["actions"][:].astype(np.float32)
        meta_all = observations_all[:, :4]
        episode_ids = episode_ids_from_done(done)
        n = len(done)
        idx = np.arange(0, n - args.horizon_steps, dtype=np.int64)
        future_idx = idx + args.horizon_steps
        valid = episode_ids[idx] == episode_ids[future_idx]
        idx = idx[valid]
        future_idx = future_idx[valid]

        semantics_all, maneuver_all, speed_all = make_oracle_semantics(
            meta_all[idx], meta_all[future_idx], args.lateral_threshold,
            args.speed_delta_threshold, args.stop_speed,
        )
        joint_all = maneuver_all * len(SPEED_NAMES) + speed_all

        # Split by whole episode to prevent adjacent transitions leaking to test.
        valid_episodes = np.unique(episode_ids[idx])
        rng.shuffle(valid_episodes)
        n_test_ep = max(1, int(round(len(valid_episodes) * args.test_episode_ratio)))
        test_episodes = set(valid_episodes[:n_test_ep].tolist())
        is_test = np.fromiter((int(ep) in test_episodes for ep in episode_ids[idx]), dtype=bool)
        local_train = np.flatnonzero(~is_test)
        local_test = np.flatnonzero(is_test)

        # Stratify on the 12 possible semantic combinations.
        train_local_sel = balanced_sample(local_train, joint_all, args.max_train_samples, rng)
        test_local_sel = balanced_sample(local_test, joint_all, args.max_test_samples, rng)
        train_idx = idx[train_local_sel]
        test_idx = idx[test_local_sel]

        x_train = observations_all[train_idx].copy()
        y_train = actions_all[train_idx].copy()
        x_test = observations_all[test_idx].copy()
        y_test = actions_all[test_idx].copy()

    s_train = semantics_all[train_local_sel]
    s_test = semantics_all[test_local_sel]
    m_train, v_train = maneuver_all[train_local_sel], speed_all[train_local_sel]
    m_test, v_test = maneuver_all[test_local_sel], speed_all[test_local_sel]

    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std[std < 1e-5] = 1.0
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    counts = {
        "train_maneuver": {MANEUVER_NAMES[i]: int((m_train == i).sum()) for i in range(3)},
        "test_maneuver": {MANEUVER_NAMES[i]: int((m_test == i).sum()) for i in range(3)},
        "train_speed_mode": {SPEED_NAMES[i]: int((v_train == i).sum()) for i in range(4)},
        "test_speed_mode": {SPEED_NAMES[i]: int((v_test == i).sum()) for i in range(4)},
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "train_episodes": int(len(set(episode_ids[train_idx].tolist()))),
        "test_episodes": int(len(set(episode_ids[test_idx].tolist()))),
    }
    return (x_train, s_train, y_train), (x_test, s_test, y_test), counts


def action_classes(action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # Lateral: right / neutral / left according to steer; names are not needed for accuracy.
    steer = action[:, 1]
    lateral = torch.ones_like(steer, dtype=torch.long)
    lateral[steer < -0.05] = 0
    lateral[steer > 0.05] = 2
    # Longitudinal: brake / coast / throttle.
    longitudinal = torch.ones_like(steer, dtype=torch.long)
    longitudinal[action[:, 2] > 0.10] = 0
    longitudinal[(action[:, 2] <= 0.10) & (action[:, 0] > 0.10)] = 2
    return lateral, longitudinal


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             semantic_mode: str = "normal", seed: int = 0) -> Metrics:
    model.eval()
    preds, targets = [], []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    with torch.no_grad():
        for state, semantic, action in loader:
            state, semantic = state.to(device), semantic.to(device)
            if semantic_mode == "zero":
                semantic = torch.zeros_like(semantic)
            elif semantic_mode == "shuffle":
                perm = torch.randperm(len(semantic), generator=generator).to(device)
                semantic = semantic[perm]
            pred = model(state, semantic)
            preds.append(pred.cpu())
            targets.append(action)
    pred = torch.cat(preds, dim=0)
    target = torch.cat(targets, dim=0)
    diff = pred - target
    pred_lat, pred_long = action_classes(pred)
    true_lat, true_long = action_classes(target)
    return Metrics(
        mse=float((diff ** 2).mean()),
        mae=float(diff.abs().mean()),
        throttle_mae=float(diff[:, 0].abs().mean()),
        steer_mae=float(diff[:, 1].abs().mean()),
        brake_mae=float(diff[:, 2].abs().mean()),
        lateral_decision_accuracy=float((pred_lat == true_lat).float().mean()),
        longitudinal_decision_accuracy=float((pred_long == true_long).float().mean()),
    )


def train_model(model: nn.Module, train_loader: DataLoader, test_loader: DataLoader,
                device: torch.device, epochs: int, lr: float, name: str) -> Tuple[nn.Module, list]:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    best_state, best_mse = None, float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_n = 0.0, 0
        for state, semantic, action in train_loader:
            state, semantic, action = state.to(device), semantic.to(device), action.to(device)
            pred = model(state, semantic)
            loss = torch.mean((pred - action) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(state)
            total_n += len(state)
        metrics = evaluate(model, test_loader, device)
        row = {"epoch": epoch, "train_mse": total_loss / max(1, total_n), **asdict(metrics)}
        history.append(row)
        print(f"[{name}] epoch={epoch:02d} train_mse={row['train_mse']:.6f} "
              f"test_mse={metrics.mse:.6f} lat_acc={metrics.lateral_decision_accuracy:.4f} "
              f"long_acc={metrics.longitudinal_decision_accuracy:.4f}")
        if metrics.mse < best_mse:
            best_mse = metrics.mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def parse_args():
    p = argparse.ArgumentParser(description="Offline oracle-semantic upper-bound pilot.")
    p.add_argument("--data", default="data/easycarla_offline_dataset.hdf5")
    p.add_argument("--output-dir", default="outputs/chapter3_semantic/oracle_pilot")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--horizon-steps", type=int, default=20, help="Future window; 20 steps = 2 s at dt=0.1.")
    p.add_argument("--lateral-threshold", type=float, default=0.45)
    p.add_argument("--speed-delta-threshold", type=float, default=0.75)
    p.add_argument("--stop-speed", type=float, default=0.5)
    p.add_argument("--test-episode-ratio", type=float, default=0.2)
    p.add_argument("--max-train-samples", type=int, default=80000)
    p.add_argument("--max-test-samples", type=int, default=20000)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[Pilot] device={device} data={args.data}")
    train, test, counts = build_dataset(args)
    print(json.dumps(counts, ensure_ascii=False, indent=2))

    x_train, s_train, y_train = [torch.from_numpy(v).float() for v in train]
    x_test, s_test, y_test = [torch.from_numpy(v).float() for v in test]
    train_loader = DataLoader(TensorDataset(x_train, s_train, y_train), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(TensorDataset(x_test, s_test, y_test), batch_size=args.batch_size * 2,
                             shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    baseline, baseline_history = train_model(
        StateOnlyPolicy(x_train.shape[1]), train_loader, test_loader, device, args.epochs, args.lr, "state_only")
    semantic, semantic_history = train_model(
        SemanticConditionedPolicy(x_train.shape[1], s_train.shape[1]), train_loader, test_loader,
        device, args.epochs, args.lr, "oracle_semantic")

    baseline_metrics = evaluate(baseline, test_loader, device)
    semantic_metrics = evaluate(semantic, test_loader, device)
    shuffled_metrics = evaluate(semantic, test_loader, device, "shuffle", args.seed + 1)
    zero_metrics = evaluate(semantic, test_loader, device, "zero", args.seed + 1)
    improvement = {
        "mse_reduction_percent": 100.0 * (baseline_metrics.mse - semantic_metrics.mse) / baseline_metrics.mse,
        "mae_reduction_percent": 100.0 * (baseline_metrics.mae - semantic_metrics.mae) / baseline_metrics.mae,
        "lateral_accuracy_gain_pp": 100.0 * (semantic_metrics.lateral_decision_accuracy - baseline_metrics.lateral_decision_accuracy),
        "longitudinal_accuracy_gain_pp": 100.0 * (semantic_metrics.longitudinal_decision_accuracy - baseline_metrics.longitudinal_decision_accuracy),
        "shuffled_semantic_mse_change_percent_vs_oracle": 100.0 * (shuffled_metrics.mse - semantic_metrics.mse) / semantic_metrics.mse,
    }
    result: Dict[str, object] = {
        "experiment_type": "offline oracle-semantic behavioral-cloning proxy; not final online-RL evidence",
        "args": vars(args), "class_counts": counts,
        "baseline": asdict(baseline_metrics),
        "oracle_semantic": asdict(semantic_metrics),
        "shuffled_semantic": asdict(shuffled_metrics),
        "zero_semantic": asdict(zero_metrics),
        "improvement": improvement,
        "interpretation_rule": {
            "positive_signal": "oracle semantic lowers held-out action MSE and shuffled semantics degrade the semantic model",
            "negative_signal": "no gain, or shuffled/zero semantics do not hurt, suggesting the policy ignores semantics",
        },
    }
    (out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "training_history.json").write_text(json.dumps({
        "state_only": baseline_history, "oracle_semantic": semantic_history
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save(baseline.state_dict(), out / "state_only_policy.pt")
    torch.save(semantic.state_dict(), out / "oracle_semantic_policy.pt")

    print("\n=== Final held-out comparison ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[Saved] {out.resolve()}")


if __name__ == "__main__":
    main()
