# -*- coding: utf-8 -*-
"""
Contrastive Representation Learning Trainer for EasyCarla-RL.

Trains a StateEncoder on the existing offline dataset using temporal contrastive learning.
Positive samples are temporally adjacent states within the same episode.
Negative samples are states from other episodes or far-away in time.

Usage:
    python example/representation/train_representation.py --data data/easycarla_offline_dataset.hdf5

Outputs:
    - Encoder checkpoint: outputs/chapter1_offline/representation/encoder_{step}.pth
    - Priority scores:    outputs/chapter1_offline/representation/priority_scores.npz
    - Training log:      outputs/chapter1_offline/representation/training_log.txt
"""

import argparse
import os
import sys
import time
import warnings

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add project root to path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from representation.encoder import StateEncoder, ContrastiveLoss
from utils.action_space import normalize_action_numpy
from representation.contrastive_dataset import (
    HDF5Dataset,
    ContrastiveBatchConstructor,
    RandomBatchSampler,
)


# ----------------------------------------------------------------------
# Default paths
# ----------------------------------------------------------------------
DEFAULT_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "easycarla_offline_dataset.hdf5")
DEFAULT_OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "outputs", "chapter1_offline", "representation"
)
DEFAULT_DATA_PATH_MANUAL = os.path.join(PROJECT_ROOT, "data", "easycarla_collect_manual_autopilot.hdf5")


# ----------------------------------------------------------------------
# Training config
# ----------------------------------------------------------------------
class TrainConfig:
    # Data
    data_path: str = DEFAULT_DATA_PATH
    use_manual_data: bool = False  # whether to also use manual dataset
    manual_data_path: str = DEFAULT_DATA_PATH_MANUAL

    # Architecture
    state_dim: int = 307
    latent_dim: int = 64
    hidden_dim: int = 256

    # Contrastive learning
    temperature: float = 0.07
    neighbor_window: int = 5
    num_negatives: int = 255  # 0 = in-batch negatives only
    exclude_neighbors_from_neg: bool = True
    action_loss_weight: float = 1.0
    invariant_zero_indices = (0, 1, 2)  # global x/y/yaw are map-specific

    # Training
    batch_size: int = 512
    num_epochs: int = 50
    max_batches_per_epoch: int = 0  # 0 = use all batches in each epoch
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0

    # Logging
    log_every: int = 10  # steps
    save_every: int = 500  # steps
    eval_every: int = 500  # steps

    # Priority / novelty computation
    priority_knn_k: int = 10
    priority_reference_size: int = 8192
    priority_query_batch_size: int = 1024

    # Output
    output_dir: str = DEFAULT_OUTPUT_DIR
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------
# Dataset wrapper for DataLoader compatibility
# ----------------------------------------------------------------------
class IndexDataset(torch.utils.data.Dataset):
    """
    Simple dataset that returns indices. The actual state fetching is
    handled by ContrastiveBatchConstructor outside the DataLoader.
    """

    def __init__(self, size: int):
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> int:
        return idx


# ----------------------------------------------------------------------
# Dataset preprocessing
# ----------------------------------------------------------------------
def compute_state_statistics(hdf5_path: str, state_dim: int, chunk_size: int = 50000):
    """Compute stable per-feature mean/std without loading the full dataset."""
    total = 0
    sum_x = np.zeros(state_dim, dtype=np.float64)
    sum_x2 = np.zeros(state_dim, dtype=np.float64)
    with h5py.File(hdf5_path, "r") as hf:
        states = hf["observations"]
        for start in range(0, len(states), chunk_size):
            batch = states[start:start + chunk_size].astype(np.float64)
            total += len(batch)
            sum_x += batch.sum(axis=0)
            sum_x2 += np.square(batch).sum(axis=0)
    mean = sum_x / max(total, 1)
    variance = np.maximum(sum_x2 / max(total, 1) - np.square(mean), 1e-8)
    std = np.sqrt(variance)
    # Constant or near-constant features should not amplify numerical noise.
    std[std < 1e-3] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


# ----------------------------------------------------------------------
# Main training function
# ----------------------------------------------------------------------
def train_representation(config: TrainConfig):
    print("=" * 60)
    print("Contrastive Representation Learning")
    print("=" * 60)
    print(f"Device:          {config.device}")
    print(f"Data path:       {config.data_path}")
    print(f"State dim:       {config.state_dim}")
    print(f"Latent dim:      {config.latent_dim}")
    print(f"Batch size:      {config.batch_size}")
    print(f"Num epochs:      {config.num_epochs}")
    if config.max_batches_per_epoch > 0:
        print(f"Max batches/ep:  {config.max_batches_per_epoch}")
    else:
        print("Max batches/ep:  all")
    print(f"LR:              {config.learning_rate}")
    print(f"Temperature:     {config.temperature}")
    print(f"Neighbor window: {config.neighbor_window}")
    print(f"Num negatives:   {config.num_negatives}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Create output directory
    # ------------------------------------------------------------------
    os.makedirs(config.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Load datasets
    # ------------------------------------------------------------------
    print("\n[1] Loading dataset...")
    episode_ids = None
    if config.use_manual_data and os.path.exists(config.manual_data_path):
        if os.path.abspath(config.data_path) != os.path.abspath(config.manual_data_path):
            print(
                "  [WARN] --use_manual_data does not concatenate datasets. "
                "Ignoring manual episode_ids because they do not describe "
                "the selected --data file."
            )
        else:
            import h5py
            with h5py.File(config.manual_data_path, "r") as hf:
                if "episode_ids" in hf:
                    episode_ids = hf["episode_ids"][:]
                    print(f"  Loaded episode_ids: {len(episode_ids)} samples")
                else:
                    print("  Manual data has no episode_ids, using done flags")

    dataset = HDF5Dataset(
        hdf5_path=config.data_path,
        observations_key="observations",
        episode_ids=episode_ids,
    )
    print(f"  Dataset: {dataset.N} samples, state_dim={dataset.state_dim}")
    print(f"  Episodes: {len(dataset.episode_boundaries)}")
    if dataset.state_dim != config.state_dim:
        raise ValueError(
            f"Configured state_dim={config.state_dim} does not match the dataset "
            f"state_dim={dataset.state_dim}. Update the configuration before training."
        )
    if dataset.N == 0:
        raise ValueError("The offline dataset is empty.")

    # ------------------------------------------------------------------
    # Build batch constructor
    # ------------------------------------------------------------------
    print("\n[2] Building batch constructor...")
    batch_constructor = ContrastiveBatchConstructor(
        dataset=dataset,
        neighbor_window=config.neighbor_window,
        num_negatives=config.num_negatives,
        exclude_neighbors=config.exclude_neighbors_from_neg,
    )
    print(f"  Neighbor window: {config.neighbor_window}")
    print(f"  Num negatives: {config.num_negatives}")

    # Create DataLoader with custom sampler for large datasets
    index_dataset = IndexDataset(dataset.N)
    sampler = RandomBatchSampler(dataset.N, config.batch_size, drop_last=True)
    dataloader = DataLoader(
        index_dataset,
        batch_sampler=sampler,
        num_workers=0,  # HDF5 access is I/O-bound, use 0 workers for simplicity
        pin_memory=(config.device == "cuda"),
    )
    print(f"  Dataloader ready: {len(dataloader)} batches per epoch")
    if config.max_batches_per_epoch > 0:
        print(f"  Effective batches per epoch: {min(len(dataloader), config.max_batches_per_epoch)}")

    # ------------------------------------------------------------------
    # Build model and optimizer
    # ------------------------------------------------------------------
    print("\n[3] Building model...")
    encoder = StateEncoder(
        state_dim=config.state_dim,
        latent_dim=config.latent_dim,
        hidden_dim=config.hidden_dim,
    ).to(config.device)
    print("  Computing input normalization statistics...")
    state_mean, state_std = compute_state_statistics(config.data_path, config.state_dim)
    encoder.configure_preprocessing(
        state_mean,
        state_std,
        invariant_zero_indices=config.invariant_zero_indices,
    )
    print(f"  Map-invariant zeroed indices: {config.invariant_zero_indices}")

    criterion = ContrastiveLoss(temperature=config.temperature).to(config.device)
    action_head = nn.Sequential(
        nn.Linear(config.latent_dim, config.hidden_dim),
        nn.ReLU(),
        nn.Linear(config.hidden_dim, 3),
        nn.Tanh(),
    ).to(config.device)

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(action_head.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    total_params = sum(p.numel() for p in encoder.parameters())
    print(f"  Encoder parameters: {total_params:,}")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    print("\n[4] Starting training...")
    global_step = 0
    epoch_losses = []
    start_time = time.time()

    for epoch in range(config.num_epochs):
        encoder.train()
        action_head.train()
        epoch_loss = 0.0
        epoch_steps = 0
        max_batches = config.max_batches_per_epoch if config.max_batches_per_epoch > 0 else None

        for batch_idx, batch_indices in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            step_start = time.time()

            # batch_indices: (batch_size,) tensor of int indices
            anchor_indices = batch_indices.numpy()

            # Fetch triplet data from HDF5
            anchors_np, positives_np, negatives_np = batch_constructor.get_batch(anchor_indices)
            actions_np = dataset.get_field_batch("actions", anchor_indices).astype(np.float32)

            # Move to device
            anchors = torch.from_numpy(anchors_np).to(config.device)
            positives = torch.from_numpy(positives_np).to(config.device)
            negatives = (
                torch.from_numpy(negatives_np).to(config.device)
                if negatives_np is not None else None
            )
            # The auxiliary head is trained in the same symmetric action
            # space used by Diffusion-QL and CARLA inference.
            action_targets = torch.from_numpy(
                normalize_action_numpy(actions_np)
            ).to(config.device)

            # Forward pass — encode all three before loss
            z_anchor = encoder(anchors)
            z_positive = encoder(positives)

            # Encode negatives: (batch, num_neg, state_dim) -> (batch, num_neg, latent_dim)
            if negatives is not None:
                neg_flat = negatives.reshape(-1, negatives.shape[-1])
                z_neg = encoder(neg_flat).reshape(negatives.shape[0], negatives.shape[1], -1)
            else:
                z_neg = None

            # Temporal contrastive objective plus a task-aware behavior objective.
            contrastive_loss = criterion(z_anchor, z_positive, z_neg)
            predicted_actions = action_head(z_anchor)
            action_loss = torch.nn.functional.mse_loss(predicted_actions, action_targets)
            loss = contrastive_loss + config.action_loss_weight * action_loss

            # Backward
            optimizer.zero_grad()
            loss.backward()

            if config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), config.gradient_clip)

            optimizer.step()

            step_time = time.time() - step_start
            global_step += 1
            epoch_loss += loss.item()
            epoch_steps += 1

            # Logging
            if global_step == 1:
                elapsed = time.time() - start_time
                print(
                    f"  [Step {global_step}] loss={loss.item():.4f} | "
                    f"step_time={step_time:.2f}s | elapsed={elapsed:.1f}s"
                )
            elif global_step % config.log_every == 0:
                elapsed = time.time() - start_time
                avg_loss = epoch_loss / max(epoch_steps, 1)
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"  [Step {global_step}] loss={avg_loss:.4f} | "
                    f"lr={lr_now:.6f} | step_time={step_time:.2f}s | elapsed={elapsed:.1f}s"
                )

            # Checkpoint
            if global_step % config.save_every == 0:
                ckpt_path = os.path.join(config.output_dir, f"encoder_{global_step}.pth")
                current_avg_loss = epoch_loss / max(epoch_steps, 1)
                save_encoder(
                    encoder, action_head, ckpt_path, config, global_step, current_avg_loss
                )
                print(f"  [Checkpoint] saved to {ckpt_path}")

        # Epoch summary
        avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
        epoch_losses.append(avg_epoch_loss)
        print(
            f"\n[Epoch {epoch+1}/{config.num_epochs}] "
            f"avg_loss={avg_epoch_loss:.4f} | "
            f"total_steps={global_step}"
        )

    # ------------------------------------------------------------------
    # Save final model
    # ------------------------------------------------------------------
    final_ckpt = os.path.join(config.output_dir, "encoder_final.pth")
    save_encoder(encoder, action_head, final_ckpt, config, global_step, epoch_losses[-1])
    print(f"\n[Done] Final checkpoint: {final_ckpt}")

    # ------------------------------------------------------------------
    # Save loss curve
    # ------------------------------------------------------------------
    save_loss_curve(epoch_losses, config.output_dir)

    # ------------------------------------------------------------------
    # Compute and save priority scores
    # ------------------------------------------------------------------
    print("\n[5] Computing priority scores...")
    compute_and_save_priority_scores(
        encoder, action_head, dataset, config, global_step
    )

    # ------------------------------------------------------------------
    # Save training log
    # ------------------------------------------------------------------
    log_path = os.path.join(config.output_dir, "training_log.txt")
    with open(log_path, "w") as f:
        f.write(f"State dim: {config.state_dim}\n")
        f.write(f"Latent dim: {config.latent_dim}\n")
        f.write(f"Epochs: {config.num_epochs}\n")
        f.write(f"Batch size: {config.batch_size}\n")
        f.write(f"Learning rate: {config.learning_rate}\n")
        f.write(f"Temperature: {config.temperature}\n")
        f.write(f"Neighbor window: {config.neighbor_window}\n")
        f.write(f"Total steps: {global_step}\n")
        f.write(f"Priority scoring: latent kNN reference\n")
        f.write(f"Priority k: {config.priority_knn_k}\n")
        f.write(f"Priority reference size: {config.priority_reference_size}\n")
        f.write(f"Priority query batch size: {config.priority_query_batch_size}\n")
        f.write(f"Action normalization: carla_to_symmetric_v1\n")
        f.write(f"Device: {config.device}\n")
        f.write("\nLoss per epoch:\n")
        for i, loss_val in enumerate(epoch_losses):
            f.write(f"  Epoch {i+1}: {loss_val:.6f}\n")
    print(f"[Log] saved to {log_path}")


def save_encoder(encoder, action_head, path, config, step, loss):
    """Save encoder checkpoint with metadata."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "encoder_state_dict": encoder.state_dict(),
            "action_head_state_dict": action_head.state_dict(),
            "preprocessing": encoder.get_preprocessing_config(),
            "step": step,
            "loss": loss,
            "config": {
                "state_dim": config.state_dim,
                "latent_dim": config.latent_dim,
                "hidden_dim": config.hidden_dim,
                "action_normalization": "carla_to_symmetric_v1",
            },
        },
        path,
    )


def save_loss_curve(epoch_losses, output_dir):
    """Save a title-free vector loss curve without importing Matplotlib.

    Matplotlib is deliberately not used here.  On Windows/VSCode a mismatched
    GUI backend can raise ``0xc06d007e`` before a figure is created.  SVG is
    the authoritative thesis output; a PNG preview is rendered by a private
    headless Chrome profile when Chrome/Edge is available.
    """
    if not epoch_losses:
        return

    from experiments.publication_svg import Axes, PALETTE, circle, nice_ticks, polyline, save_svg
    from plot_scripts.plot_runtime import render_svg_to_png

    os.makedirs(output_dir, exist_ok=True)
    values = [float(v) for v in epoch_losses]
    xs = list(range(1, len(values) + 1))
    lo = min(0.0, min(values))
    hi = max(values)
    pad = max((hi - lo) * 0.08, 1e-6)
    hi += pad
    axes = Axes(145, 70, 865, 590, xs[0], xs[-1] if len(xs) > 1 else xs[0] + 1, lo, hi)
    body = axes.frame(
        [xs[0], xs[-1]] if len(xs) > 1 else xs,
        nice_ticks(lo, hi, 5),
        xlabel="Training epoch",
        ylabel="Contrastive loss",
    )
    points = [(axes.sx(x), axes.sy(y)) for x, y in zip(xs, values)]
    body.append(polyline(points, PALETTE["blue"], 3.0))
    body.extend(circle(x, y, 4.5, PALETTE["blue"]) for x, y in points)

    svg_path = os.path.join(output_dir, "loss_curve.svg")
    save_svg(svg_path, 1080, 820, body)
    render_svg_to_png(svg_path, os.path.join(output_dir, "loss_curve.png"), scale=2)
    print(f"[Plot] saved to {svg_path}")


def compute_and_save_priority_scores(
    encoder: nn.Module,
    action_head: nn.Module,
    dataset: HDF5Dataset,
    config: TrainConfig,
    step: int,
):
    """Compute latent-space kNN novelty for every transition.

    Exact all-pairs kNN is infeasible for the 1.1M-transition dataset.  We
    therefore use a deterministic, uniformly distributed reference subset and
    compute the exact k nearest reference embeddings for every query.  The
    resulting score is an approximate kNN local sparsity estimate and is fully
    aligned with the transition index in the saved file.
    """
    del action_head, step  # retained in the public signature for compatibility
    encoder.eval()
    n = dataset.N
    latent_dim = int(getattr(encoder, "latent_dim", config.latent_dim))
    batch_size = int(config.priority_query_batch_size)
    reference_size = min(int(config.priority_reference_size), n)
    k = max(1, int(config.priority_knn_k))
    if reference_size <= 1:
        raise ValueError("priority_reference_size must be at least 2")

    latent_path = os.path.join(config.output_dir, "_latent_embeddings.npy")
    print(
        f"  Extracting latent embeddings: N={n:,}, dim={latent_dim}, "
        f"reference={reference_size:,}, k={k}"
    )
    embeddings = np.lib.format.open_memmap(
        latent_path, mode="w+", dtype=np.float32, shape=(n, latent_dim)
    )
    try:
        with h5py.File(dataset.hdf5_path, "r") as hf, torch.no_grad():
            observations = hf["observations"]
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                state = torch.from_numpy(
                    observations[start:end].astype(np.float32)
                ).to(config.device)
                z = encoder(state)
                z = torch.nn.functional.normalize(z, dim=-1)
                embeddings[start:end] = z.cpu().numpy().astype(np.float32)
                if start == 0 or end == n or (start // batch_size) % 100 == 0:
                    print(f"  Embeddings: {end:,}/{n:,}")
        embeddings.flush()

        # Deterministic uniform reference points make scores reproducible and
        # avoid a random reference changing across separate method runs.
        reference_indices = np.linspace(
            0, n - 1, reference_size, dtype=np.int64
        )
        reference = np.asarray(embeddings[reference_indices], dtype=np.float32)
        reference_t = torch.from_numpy(reference).to(config.device)
        reference_t = torch.nn.functional.normalize(reference_t, dim=-1)
        reference_norm = reference_t

        ref_position = np.full(n, -1, dtype=np.int32)
        ref_position[reference_indices] = np.arange(reference_size, dtype=np.int32)
        novelty = np.empty(n, dtype=np.float32)
        k_eff = min(k, reference_size - 1)

        with torch.no_grad():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                query = torch.from_numpy(
                    np.asarray(embeddings[start:end], dtype=np.float32)
                ).to(config.device)
                query = torch.nn.functional.normalize(query, dim=-1)
                # For normalized vectors, squared Euclidean distance is
                # 2 - 2 * cosine similarity. Work with blocks to bound memory.
                d2 = 2.0 - 2.0 * (query @ reference_norm.T)
                local_ref_pos = ref_position[start:end]
                valid = local_ref_pos >= 0
                if np.any(valid):
                    rows = torch.from_numpy(np.flatnonzero(valid)).to(config.device)
                    cols = torch.from_numpy(local_ref_pos[valid].astype(np.int64)).to(config.device)
                    d2[rows, cols] = float("inf")
                nearest = torch.topk(
                    d2, k=k_eff, dim=1, largest=False, sorted=False
                ).values
                novelty[start:end] = torch.sqrt(nearest.clamp_min(0.0)).mean(dim=1).cpu().numpy()
                if start == 0 or end == n or (start // batch_size) % 100 == 0:
                    print(f"  kNN novelty: {end:,}/{n:,}")

        # Percentile ranks are robust to scale and give every transition a
        # strictly positive chance of being sampled.
        order = np.argsort(novelty, kind="mergesort")
        ranks = np.empty(n, dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, n, dtype=np.float32)
        scores = 0.05 + 0.95 * ranks

        output_path = os.path.join(config.output_dir, "priority_scores.npz")
        np.savez(
            output_path,
            scores=scores.astype(np.float32),
            raw_scores=novelty.astype(np.float32),
            indices=np.arange(n, dtype=np.int64),
            reference_indices=reference_indices,
            scoring_version=np.array(["latent_knn_reference_v1"]),
            knn_k=np.array([k], dtype=np.int32),
            reference_size=np.array([reference_size], dtype=np.int32),
        )
        print(
            f"  Priority scores saved: {output_path} | "
            f"range=[{scores.min():.4f}, {scores.max():.4f}]"
        )
    finally:
        del embeddings
        try:
            os.remove(latent_path)
        except OSError:
            pass


# ----------------------------------------------------------------------
# CLI entry point
# ----------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Train state representation encoder via contrastive learning."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=DEFAULT_DATA_PATH,
        help="Path to offline HDF5 dataset",
    )
    parser.add_argument(
        "--use_manual_data",
        action="store_true",
        help="Also load episode_ids from manual dataset for better neighbor construction",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save checkpoints and scores",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=512,
        help="Training batch size",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=50,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--max_batches_per_epoch",
        type=int,
        default=0,
        help="Maximum number of batches to run per epoch (0 = use all batches)",
    )
    parser.add_argument(
        "--latent_dim",
        type=int,
        default=64,
        help="Encoder embedding dimension",
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=256,
        help="Encoder hidden layer dimension",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.07,
        help="Contrastive loss temperature",
    )
    parser.add_argument(
        "--neighbor_window",
        type=int,
        default=5,
        help="Temporal neighbor window size",
    )
    parser.add_argument(
        "--num_negatives",
        type=int,
        default=255,
        help="Number of negative samples per anchor (0 = in-batch only)",
    )
    parser.add_argument(
        "--action_loss_weight",
        type=float,
        default=1.0,
        help="Weight of task-aware action prediction loss.",
    )
    parser.add_argument("--priority_knn_k", type=int, default=10)
    parser.add_argument("--priority_reference_size", type=int, default=8192)
    parser.add_argument("--priority_query_batch_size", type=int, default=1024)
    parser.add_argument(
        "--log_every",
        type=int,
        default=10,
        help="Print training log every N steps",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=500,
        help="Save checkpoint every N steps",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device (cuda/cpu)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    config = TrainConfig()
    config.data_path = args.data
    config.use_manual_data = args.use_manual_data
    config.output_dir = args.output_dir
    config.batch_size = args.batch_size
    config.num_epochs = args.num_epochs
    config.max_batches_per_epoch = args.max_batches_per_epoch
    config.latent_dim = args.latent_dim
    config.hidden_dim = args.hidden_dim
    config.learning_rate = args.lr
    config.temperature = args.temperature
    config.neighbor_window = args.neighbor_window
    config.num_negatives = args.num_negatives
    config.priority_knn_k = args.priority_knn_k
    config.priority_reference_size = args.priority_reference_size
    config.priority_query_batch_size = args.priority_query_batch_size
    config.device = args.device

    train_representation(config)