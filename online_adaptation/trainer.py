# -*- coding: utf-8 -*-
"""
Minimal offline-to-online finetuning entry for EasyCarla Diffusion QL.

This script keeps Chapter-1 online RL intentionally simple:
1. Load an offline-trained Diffusion QL checkpoint
2. Optionally load the finetuned RL encoder checkpoint
3. Interact with CARLA to collect online transitions
4. Mix offline + online replay
5. Continue finetuning the same Diffusion QL backbone

It also supports an active online mode that reuses the same backbone while
adding lightweight uncertainty heads, novelty-guided retention, and an
adaptive mixed replay schedule.
"""

import argparse
import copy
import json
import os
import random
import re
import sys
import time
from typing import Dict, Optional, Tuple

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PACKAGE_DIR)
EXAMPLE_DIR = os.path.join(PROJECT_ROOT, "example")
for path in [PROJECT_ROOT, EXAMPLE_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

import gym
import easycarla
import h5py
import numpy as np
import torch

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from agents.ql_diffusion import Diffusion_QL
from data_collection.collector_utils import flatten_obs_dict
from online_adaptation.active_selector import ActiveExperienceSelector
from online_adaptation.buffers import ArrayReplayBuffer, OnlineReplayBuffer, MultiSourceReplayBuffer
from online_adaptation.safety_gate import SafetyGate
from online_adaptation.scheduler import AdaptiveReplayScheduler
from online_adaptation.uncertainty_heads import UncertaintyHeadEnsemble
from representation.encoder import build_encoder_from_checkpoint

DEFAULT_CARLA_PARAMS = {
    'number_of_vehicles': 50,
    'number_of_walkers': 0,
    'dt': 0.1,
    'ego_vehicle_filter': 'vehicle.tesla.model3',
    'surrounding_vehicle_spawned_randomly': True,
    'port': 2000,
    'town': 'Town03',
    'use_current_world': True,
    'client_timeout': 30.0,
    'max_time_episode': 300,
    'max_waypoints': 12,
    'visualize_waypoints': False,
    'desired_speed': 8,
    'max_ego_spawn_times': 200,
    'view_mode': 'top',
    'traffic': 'off',
    'lidar_max_range': 50.0,
    'max_nearby_vehicles': 5,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal online finetuning entry for EasyCarla Diffusion QL.")
    parser.add_argument("--offline_data_path", type=str, default=os.path.join(PROJECT_ROOT, "data", "easycarla_offline_dataset.hdf5"))
    parser.add_argument("--ckpt_dir", type=str, default=os.path.join(EXAMPLE_DIR, "params_full"))
    parser.add_argument("--model_id", type=int, default=None, help="Checkpoint id to load. Defaults to the latest actor_*.pth.")
    parser.add_argument("--encoder_ckpt", type=str, default=None, help="Optional encoder checkpoint override.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--online_mode", type=str, default="baseline", choices=["baseline", "active"])
    parser.add_argument("--online_epochs", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default=os.path.join(PROJECT_ROOT, "outputs", "chapter2_online", "default"))
    parser.add_argument("--episodes_per_epoch", type=int, default=2)
    parser.add_argument("--max_steps_per_episode", type=int, default=200)
    parser.add_argument("--updates_per_epoch", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--offline_ratio", type=float, default=0.7)
    parser.add_argument("--actor_offline_ratio", type=float, default=0.70, help="Representative replay ratio used only for actor/BC updates in active mode.")
    parser.add_argument("--disable_actor_critic_decoupling", action="store_true", help="Ablation: train actor and critic from the same key-emphasized replay mixture.")
    parser.add_argument("--warmup_random_steps", type=int, default=0)
    parser.add_argument("--exploration_noise", type=float, default=0.05)
    parser.add_argument("--save_every", type=int, default=1)

    parser.add_argument("--finetune_encoder", action="store_true")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--encoder_lr", type=float, default=1e-4)
    parser.add_argument("--grad_norm", type=float, default=1.0)
    parser.add_argument("--encoder_grad_norm", type=float, default=1.0)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--active_eta", type=float, default=0.05, help="Conservative Q-guidance weight for active online actor updates.")
    parser.add_argument("--online_actor_lr", type=float, default=3e-5, help="Actor learning rate used for active online adaptation; keeps policy drift conservative.")
    parser.add_argument("--beta_schedule", type=str, default="vp", choices=["vp", "linear", "cosine"])
    parser.add_argument("--n_timesteps", type=int, default=5)

    parser.add_argument("--uncertainty_heads", type=int, default=4)
    parser.add_argument("--uncertainty_hidden_dim", type=int, default=128)
    parser.add_argument("--uncertainty_lr", type=float, default=1e-3)
    parser.add_argument("--uncertainty_bootstrap_prob", type=float, default=0.8)
    parser.add_argument("--uncertainty_updates_per_epoch", type=int, default=50)
    parser.add_argument("--uncertainty_warmup_updates", type=int, default=100)
    parser.add_argument("--uncertainty_batch_size", type=int, default=128)
    parser.add_argument("--active_candidates", type=int, default=8)
    parser.add_argument("--active_lambda_uncertainty", type=float, default=0.45)
    parser.add_argument("--active_lambda_novelty", type=float, default=0.30)
    parser.add_argument("--active_cost_weight", type=float, default=0.25)
    parser.add_argument("--retain_threshold", type=float, default=0.5)
    parser.add_argument("--regular_keep_probability", type=float, default=0.15)
    parser.add_argument("--action_risk_penalty", type=float, default=0.35)
    parser.add_argument("--safety_uncertainty_threshold", type=float, default=-1.0, help="<=0 uses the 95th percentile calibrated on offline replay.")
    parser.add_argument("--fallback_brake", type=float, default=0.35)
    parser.add_argument("--online_buffer_capacity", type=int, default=100000)
    parser.add_argument("--key_buffer_capacity", type=int, default=50000)
    parser.add_argument("--key_online_ratio", type=float, default=0.15)
    parser.add_argument("--active_action_selection", choices=["policy", "gated_policy", "gated_candidates"], default="policy", help="policy never changes collection actions; gated_policy enables threshold fallback; gated_candidates always reranks candidates.")
    parser.add_argument("--novelty_memory_size", type=int, default=5000)
    parser.add_argument("--reference_memory_size", type=int, default=2000)
    parser.add_argument("--active_seed_buffer", type=int, default=32)

    parser.add_argument("--mixed_schedule_start_offline_ratio", type=float, default=0.85)
    parser.add_argument("--mixed_schedule_end_offline_ratio", type=float, default=0.75)
    parser.add_argument("--mixed_schedule_warmup_epochs", type=int, default=2)
    parser.add_argument("--mixed_schedule_ramp_epochs", type=int, default=4)

    parser.add_argument("--port", type=int, default=DEFAULT_CARLA_PARAMS['port'])
    parser.add_argument("--town", type=str, default=DEFAULT_CARLA_PARAMS['town'])
    world_group = parser.add_mutually_exclusive_group()
    world_group.add_argument(
        "--use_current_world",
        dest="use_current_world",
        action="store_true",
        help="Use the map already loaded in CARLA.",
    )
    world_group.add_argument(
        "--reload_world",
        dest="use_current_world",
        action="store_false",
        help="Load --town even when another CARLA map is currently active.",
    )
    parser.set_defaults(use_current_world=DEFAULT_CARLA_PARAMS["use_current_world"])
    parser.add_argument("--client_timeout", type=float, default=DEFAULT_CARLA_PARAMS['client_timeout'])
    parser.add_argument("--number_of_vehicles", type=int, default=DEFAULT_CARLA_PARAMS['number_of_vehicles'])
    parser.add_argument("--number_of_walkers", type=int, default=DEFAULT_CARLA_PARAMS['number_of_walkers'])
    parser.add_argument("--dt", type=float, default=DEFAULT_CARLA_PARAMS['dt'])
    parser.add_argument("--max_time_episode", type=int, default=DEFAULT_CARLA_PARAMS['max_time_episode'])
    parser.add_argument("--max_waypoints", type=int, default=DEFAULT_CARLA_PARAMS['max_waypoints'])
    parser.add_argument("--visualize_waypoints", type=int, default=0)
    parser.add_argument("--desired_speed", type=float, default=DEFAULT_CARLA_PARAMS['desired_speed'])
    parser.add_argument("--max_ego_spawn_times", type=int, default=DEFAULT_CARLA_PARAMS['max_ego_spawn_times'])
    parser.add_argument("--view_mode", type=str, default=DEFAULT_CARLA_PARAMS['view_mode'], choices=["top", "follow"])
    parser.add_argument("--traffic", type=str, default=DEFAULT_CARLA_PARAMS['traffic'], choices=["on", "off"])
    parser.add_argument("--lidar_max_range", type=float, default=DEFAULT_CARLA_PARAMS['lidar_max_range'])
    parser.add_argument("--max_nearby_vehicles", type=int, default=DEFAULT_CARLA_PARAMS['max_nearby_vehicles'])
    return parser.parse_args()


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_model_id(ckpt_dir: str, model_id: Optional[int]) -> int:
    if model_id is not None:
        return model_id
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
    actor_ids = []
    pattern = re.compile(r"actor_(\d+)\.pth$")
    for name in os.listdir(ckpt_dir):
        match = pattern.match(name)
        if match:
            actor_ids.append(int(match.group(1)))
    if not actor_ids:
        raise FileNotFoundError(f"No actor_*.pth checkpoints found in: {ckpt_dir}")
    return max(actor_ids)


def resolve_encoder_ckpt(ckpt_dir: str, model_id: int, encoder_ckpt: Optional[str]) -> Optional[str]:
    if encoder_ckpt and os.path.exists(encoder_ckpt):
        return encoder_ckpt
    candidate = os.path.join(ckpt_dir, f"encoder_rl_{model_id}.pth")
    if os.path.exists(candidate):
        return candidate
    fallback = os.path.join(ckpt_dir, "encoder_rl.pth")
    if os.path.exists(fallback):
        return fallback
    return encoder_ckpt


def build_env_params(args: argparse.Namespace) -> Dict[str, object]:
    return {
        'number_of_vehicles': args.number_of_vehicles,
        'number_of_walkers': args.number_of_walkers,
        'dt': args.dt,
        'ego_vehicle_filter': DEFAULT_CARLA_PARAMS['ego_vehicle_filter'],
        'surrounding_vehicle_spawned_randomly': DEFAULT_CARLA_PARAMS['surrounding_vehicle_spawned_randomly'],
        'port': args.port,
        'town': args.town,
        'use_current_world': args.use_current_world,
        'client_timeout': args.client_timeout,
        'max_time_episode': args.max_time_episode,
        'max_waypoints': args.max_waypoints,
        'visualize_waypoints': bool(args.visualize_waypoints),
        'desired_speed': args.desired_speed,
        'max_ego_spawn_times': args.max_ego_spawn_times,
        'view_mode': args.view_mode,
        'traffic': args.traffic,
        'lidar_max_range': args.lidar_max_range,
        'max_nearby_vehicles': args.max_nearby_vehicles,
    }


def load_offline_dataset(data_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(data_path, "r") as f:
        obs = f["observations"][:]
        act = f["actions"][:]
        next_obs = f["next_observations"][:]
        rew = f["rewards"][:]
        done = f["done"][:]
    return obs, act, next_obs, rew, done


def load_encoder(encoder_ckpt: str, device: torch.device):
    ckpt = torch.load(encoder_ckpt, map_location=device)
    config = ckpt.get("config", {})
    feature_mode = config.get("feature_mode", "latent")
    encoder, config = build_encoder_from_checkpoint(
        ckpt, device=device, feature_mode=feature_mode
    )
    return encoder, config


def save_encoder_checkpoint(model: Diffusion_QL, save_dir: str, epoch: int, source_encoder_ckpt: Optional[str]) -> None:
    if model.encoder is None:
        return
    payload = {
        "encoder_state_dict": model.encoder.state_dict(),
        "config": model.encoder.get_config(),
        "preprocessing": model.encoder.get_preprocessing_config(),
        "source_encoder_ckpt": source_encoder_ckpt,
        "finetuned": True,
        "epoch": epoch,
        "ablation": "online_finetune",
    }
    torch.save(payload, os.path.join(save_dir, f"encoder_rl_{epoch}.pth"))
    torch.save(payload, os.path.join(save_dir, "encoder_rl.pth"))


def save_uncertainty_checkpoint(uncertainty_heads: Optional[UncertaintyHeadEnsemble], save_dir: str, epoch: int) -> None:
    if uncertainty_heads is None:
        return
    uncertainty_heads.save(os.path.join(save_dir, f"uncertainty_heads_{epoch}.pth"))
    uncertainty_heads.save(os.path.join(save_dir, "uncertainty_heads.pth"))


def save_online_history(save_dir: str, history: Dict[str, list]) -> None:
    payload = {key: np.asarray(values) for key, values in history.items()}
    np.savez(os.path.join(save_dir, "online_training_history.npz"), **payload)


def encode_with_module(encoder, obs_vec: np.ndarray, device: torch.device) -> np.ndarray:
    obs = np.asarray(obs_vec, dtype=np.float32)
    if encoder is None:
        return obs
    with torch.no_grad():
        tensor = torch.from_numpy(obs).float().unsqueeze(0).to(device)
        return encoder(tensor).squeeze(0).detach().cpu().numpy().astype(np.float32)


def model_encode_state(model: Diffusion_QL, obs_vec: np.ndarray) -> torch.Tensor:
    state = torch.from_numpy(np.asarray(obs_vec, dtype=np.float32)).float().unsqueeze(0).to(model.device)
    with torch.no_grad():
        return model._encode_state(state, detach=True)


def sample_policy_action(model: Diffusion_QL, obs_vec: np.ndarray, exploration_noise: float) -> np.ndarray:
    action = np.asarray(model.sample_action(obs_vec), dtype=np.float32)
    if exploration_noise > 0:
        action = action + np.random.normal(0.0, exploration_noise, size=action.shape).astype(np.float32)
    return np.clip(action, -1.0, 1.0).astype(np.float32)


def random_action() -> np.ndarray:
    throttle = np.random.uniform(0.0, 1.0)
    steer = np.random.uniform(-1.0, 1.0)
    brake = np.random.uniform(0.0, 1.0)
    return np.array([throttle, steer, brake], dtype=np.float32)


def build_reference_memory(
    reference_encoder,
    offline_buffer: ArrayReplayBuffer,
    device: torch.device,
    max_samples: int,
) -> np.ndarray:
    if len(offline_buffer) == 0 or max_samples <= 0:
        return np.zeros((0, offline_buffer.obs.shape[1] if len(offline_buffer) > 0 else 0), dtype=np.float32)

    sample_count = min(int(max_samples), len(offline_buffer))
    if sample_count == len(offline_buffer):
        indices = np.arange(len(offline_buffer))
    else:
        indices = np.random.choice(len(offline_buffer), size=sample_count, replace=False)

    embeddings = [encode_with_module(reference_encoder, offline_buffer.obs[idx], device) for idx in indices]
    return np.asarray(embeddings, dtype=np.float32)


def warmup_uncertainty_heads(
    model: Diffusion_QL,
    uncertainty_heads: Optional[UncertaintyHeadEnsemble],
    replay_buffer,
    updates: int,
    batch_size: int,
) -> list:
    if uncertainty_heads is None or updates <= 0:
        return []

    stats = []
    for _ in range(int(updates)):
        state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)
        with torch.no_grad():
            encoded_state = model._encode_state(state, detach=True)
            encoded_next_state = model._encode_state(next_state, detach=True)
            next_action = model.ema_model(encoded_next_state)
            target_q1, target_q2 = model.critic_target(encoded_next_state, next_action)
            target_q = reward + not_done * model.discount * torch.min(target_q1, target_q2)
        stats.append(uncertainty_heads.train_step(encoded_state, action, target_q.detach()))
    return stats


def select_active_action(
    model: Diffusion_QL,
    uncertainty_heads: UncertaintyHeadEnsemble,
    selector: ActiveExperienceSelector,
    safety_gate: SafetyGate,
    obs_vec: np.ndarray,
    candidate_count: int,
    exploration_noise: float,
    selection_mode: str = "policy",
) -> Tuple[np.ndarray, Dict[str, float]]:
    base_action = sample_policy_action(model, obs_vec, exploration_noise)
    candidate_actions = [base_action]
    if selection_mode == "gated_candidates":
        candidate_actions.extend(sample_policy_action(model, obs_vec, exploration_noise) for _ in range(max(0, candidate_count - 1)))
    action_tensor = torch.from_numpy(np.asarray(candidate_actions, dtype=np.float32)).float().to(model.device)
    state_tensor = model_encode_state(model, obs_vec).repeat(action_tensor.shape[0], 1)
    with torch.no_grad():
        scores = uncertainty_heads.score_actions(state_tensor, action_tensor)
        # Candidate quality comes from the offline-trained twin critic. The lightweight
        # ensemble is used only for epistemic uncertainty; its mean is not reliable
        # enough during early online adaptation to replace the pretrained critic.
        critic_q1, critic_q2 = model.critic(state_tensor, action_tensor)
        critic_q = torch.min(critic_q1, critic_q2).squeeze(-1)
        risk_scores = selector.score_actions(critic_q, scores["q_std"])
        # Preserve the pretrained actor in-distribution. Candidate reranking is
        # invoked only when the base action exceeds the calibrated uncertainty threshold.
        if selection_mode == "policy":
            action, best_idx, gated = base_action, 0, False
        elif selection_mode == "gated_policy" and float(scores["q_std"][0].item()) <= safety_gate.threshold:
            action, best_idx, gated = base_action, 0, False
        else:
            if selection_mode == "gated_policy" and len(candidate_actions) == 1:
                extra = [sample_policy_action(model, obs_vec, exploration_noise) for _ in range(max(1, candidate_count - 1))]
                candidate_actions.extend(extra)
                action_tensor = torch.from_numpy(np.asarray(candidate_actions, dtype=np.float32)).float().to(model.device)
                state_tensor = model_encode_state(model, obs_vec).repeat(action_tensor.shape[0], 1)
                scores = uncertainty_heads.score_actions(state_tensor, action_tensor)
                critic_q1, critic_q2 = model.critic(state_tensor, action_tensor)
                critic_q = torch.min(critic_q1, critic_q2).squeeze(-1)
                risk_scores = selector.score_actions(critic_q, scores["q_std"])
            action, best_idx, gated = safety_gate.choose(candidate_actions, risk_scores, scores["q_std"])
    return action, {
        "q_mean": float(critic_q[best_idx].item()),
        "uncertainty": float(scores["q_std"][best_idx].item()),
        "score": float(risk_scores[best_idx].item()),
        "safety_gated": float(gated),
    }


def train_uncertainty_heads(
    model: Diffusion_QL,
    uncertainty_heads: Optional[UncertaintyHeadEnsemble],
    replay_buffer,
    updates: int,
    batch_size: int,
) -> list:
    if uncertainty_heads is None or updates <= 0:
        return []

    stats = []
    for _ in range(int(updates)):
        state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)
        with torch.no_grad():
            encoded_state = model._encode_state(state, detach=True)
            encoded_next_state = model._encode_state(next_state, detach=True)
            next_action = model.ema_model(encoded_next_state)
            target_q1, target_q2 = model.critic_target(encoded_next_state, next_action)
            target_q = reward + not_done * model.discount * torch.min(target_q1, target_q2)
        stats.append(uncertainty_heads.train_step(encoded_state, action, target_q.detach()))
    return stats



def calibrate_uncertainty_threshold(model, uncertainty_heads, replay_buffer, batch_size=256, batches=16, quantile=0.95):
    values = []
    for _ in range(max(1, int(batches))):
        state, action, _, _, _ = replay_buffer.sample(batch_size)
        with torch.no_grad():
            encoded = model._encode_state(state, detach=True)
            q_std = uncertainty_heads.score_actions(encoded, action)["q_std"]
        values.append(q_std.detach().cpu().numpy())
    merged = np.concatenate(values) if values else np.asarray([float("inf")], dtype=np.float32)
    return float(np.quantile(merged, quantile))

def main() -> None:
    args = parse_args()
    set_random_seed(args.seed)

    ckpt_dir = os.path.abspath(args.ckpt_dir)
    model_id = resolve_model_id(ckpt_dir, args.model_id)
    env_params = build_env_params(args)
    device = torch.device(args.device)
    save_dir = os.path.abspath(args.output_dir)
    os.makedirs(save_dir, exist_ok=True)

    print("\n=== [Chapter-2 Offline-to-Online Adaptation] Starting ===")
    print(f"[0] seed={args.seed} | mode={args.online_mode}")
    print(f"[1] Loading offline dataset: {args.offline_data_path}")
    obs, act, next_obs, rew, done = load_offline_dataset(args.offline_data_path)
    offline_buffer = ArrayReplayBuffer(obs, act, next_obs, rew, done).to(device)
    regular_buffer = OnlineReplayBuffer(obs.shape[1], act.shape[1], args.online_buffer_capacity).to(device)
    key_buffer = OnlineReplayBuffer(obs.shape[1], act.shape[1], args.key_buffer_capacity).to(device)

    resolved_encoder_ckpt = resolve_encoder_ckpt(ckpt_dir, model_id, args.encoder_ckpt)
    encoder = None
    reference_encoder = None
    state_dim = obs.shape[1]
    if resolved_encoder_ckpt and os.path.exists(resolved_encoder_ckpt):
        encoder, _ = load_encoder(resolved_encoder_ckpt, device)
        state_dim = encoder.output_dim if hasattr(encoder, "output_dim") else encoder.latent_dim
        reference_encoder = copy.deepcopy(encoder).to(device)
        reference_encoder.eval()
        for param in reference_encoder.parameters():
            param.requires_grad = False
        if args.finetune_encoder:
            encoder.train()
        else:
            encoder.eval()
            for param in encoder.parameters():
                param.requires_grad = False
        print(f"[2] Encoder loaded: {resolved_encoder_ckpt}")
        print(f"    policy_state_dim={state_dim} | finetune={args.finetune_encoder}")
    else:
        print("[2] No encoder checkpoint found; using raw state.")

    model = Diffusion_QL(
        state_dim=state_dim, action_dim=act.shape[1], max_action=1.0, device=device,
        discount=args.discount, tau=args.tau, eta=args.eta,
        beta_schedule=args.beta_schedule, n_timesteps=args.n_timesteps,
        lr=args.lr, grad_norm=args.grad_norm, encoder=encoder,
        encoder_lr=args.encoder_lr, encoder_grad_norm=args.encoder_grad_norm,
        finetune_encoder=args.finetune_encoder,
    )
    model.load_model(ckpt_dir, id=model_id)
    if args.online_mode == "active":
        model.eta = float(args.active_eta)
        for group in model.actor_optimizer.param_groups:
            group["lr"] = float(args.online_actor_lr)
    print(f"[3] Loaded offline policy from {ckpt_dir} (id={model_id}) | online_eta={model.eta:.4f} actor_lr={args.online_actor_lr:.2e}")

    uncertainty_heads = None
    selector = None
    scheduler = None
    safety_gate = None
    if args.online_mode == "active":
        uncertainty_heads = UncertaintyHeadEnsemble(
            state_dim=state_dim, action_dim=act.shape[1], num_heads=args.uncertainty_heads,
            hidden_dim=args.uncertainty_hidden_dim, lr=args.uncertainty_lr,
            bootstrap_prob=args.uncertainty_bootstrap_prob, device=args.device,
        )
        selector = ActiveExperienceSelector(
            uncertainty_weight=args.active_lambda_uncertainty,
            novelty_weight=args.active_lambda_novelty,
            cost_weight=args.active_cost_weight,
            retain_threshold=args.retain_threshold,
            regular_keep_probability=args.regular_keep_probability,
            max_memory_size=args.novelty_memory_size,
            action_risk_penalty=args.action_risk_penalty,
        )
        scheduler = AdaptiveReplayScheduler(
            start_offline_ratio=args.mixed_schedule_start_offline_ratio,
            end_offline_ratio=args.mixed_schedule_end_offline_ratio,
            warmup_epochs=args.mixed_schedule_warmup_epochs,
            ramp_epochs=args.mixed_schedule_ramp_epochs,
        )
        reference_memory = build_reference_memory(reference_encoder, offline_buffer, device, args.reference_memory_size)
        if reference_memory.size > 0:
            selector.update_reference_memory(reference_memory)
        warmup_stats = warmup_uncertainty_heads(
            model, uncertainty_heads, offline_buffer,
            args.uncertainty_warmup_updates, args.uncertainty_batch_size,
        )
        threshold = args.safety_uncertainty_threshold
        if threshold <= 0.0:
            threshold = calibrate_uncertainty_threshold(
                model, uncertainty_heads, offline_buffer,
                batch_size=args.uncertainty_batch_size,
            )
        safety_gate = SafetyGate(threshold, args.fallback_brake)
        print(f"[4] Risk-calibrated active mode | reference={selector.summarize()['reference_memory']} | safety_qstd={threshold:.4f}")
        if warmup_stats:
            print(f"    uncertainty warmup loss={np.mean([x['loss'] for x in warmup_stats]):.4f}")
    else:
        print("[4] Baseline mode: fixed offline/online mixed replay.")

    run_config = vars(args).copy()
    run_config.update({"resolved_model_id": model_id, "resolved_encoder_ckpt": resolved_encoder_ckpt,
                       "method_version": "conservative_critic_decoupled_active_v5", "env_params": env_params})
    with open(os.path.join(save_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2, default=str)
    # Keep the existing evaluator compatible with adapted checkpoints.
    with open(os.path.join(save_dir, "ablation_config_online.txt"), "w", encoding="utf-8") as f:
        f.write(f"ablation={'full' if encoder is not None else 'baseline'}\n")
        f.write("method_type=dql\n")
        f.write(f"use_encoder={str(encoder is not None).lower()}\n")
        f.write(f"source_ckpt_dir={ckpt_dir}\n")
        f.write(f"source_model_id={model_id}\n")
        f.write(f"online_mode={args.online_mode}\n")
        f.write("method_version=conservative_critic_decoupled_active_v5\n")

    history_keys = [
        "epoch", "reward", "cost", "steps", "collected", "retained", "key_retained",
        "regular_retained", "retention_rate", "key_retention_rate", "offline_ratio",
        "collision_rate", "offroad_rate", "safety_gate_rate", "bc_loss", "ql_loss",
        "critic_loss", "uncertainty_loss", "uncertainty_q_mean", "uncertainty_q_std",
        "novelty", "selection_score",
    ]
    online_history = {key: [] for key in history_keys}
    previous_key_rate = 0.0
    previous_reward = None
    previous_cost = None

    env = gym.make('carla-v0', params=env_params)
    try:
        total_online_steps = 0
        print("\n=== ONLINE ADAPTATION START ===")
        print(f"  output={save_dir}")
        print(f"  epochs={args.online_epochs} | episodes/epoch={args.episodes_per_epoch} | updates/epoch={args.updates_per_epoch}")

        for epoch in range(1, args.online_epochs + 1):
            epoch_reward = epoch_cost = 0.0
            epoch_steps = epoch_collected = epoch_retained = 0
            epoch_key = epoch_regular = epoch_gated = 0
            epoch_uncertainty_sum = epoch_novelty_sum = epoch_score_sum = 0.0
            epoch_collision_count = epoch_offroad_count = 0
            t0 = time.time()

            if args.online_mode == "active":
                current_offline_ratio = scheduler.ratio_for_epoch(
                    epoch, retention_rate=previous_key_rate,
                    reward=previous_reward, cost=previous_cost,
                )
            else:
                current_offline_ratio = float(np.clip(args.offline_ratio, 0.0, 1.0))
            mixed_buffer = MultiSourceReplayBuffer(
                offline_buffer, regular_buffer, key_buffer,
                current_offline_ratio, args.key_online_ratio,
            )

            for episode in range(args.episodes_per_epoch):
                obs_dict = env.reset()
                done_flag = False
                step = 0
                while not done_flag:
                    obs_vec = flatten_obs_dict(obs_dict)
                    if total_online_steps < args.warmup_random_steps:
                        action = random_action()
                        action_mode, action_stats = "random", None
                    elif args.online_mode == "active":
                        action, action_stats = select_active_action(
                            model, uncertainty_heads, selector, safety_gate, obs_vec,
                            args.active_candidates, args.exploration_noise,
                            args.active_action_selection,
                        )
                        action_mode = "active"
                    else:
                        action = sample_policy_action(model, obs_vec, args.exploration_noise)
                        action_mode, action_stats = "policy", None

                    next_obs_dict, reward, cost, done_flag, info = env.step(action)
                    next_obs_vec = flatten_obs_dict(next_obs_dict)
                    collision = int(bool(info.get("is_collision", False)))
                    offroad = int(bool(info.get("is_off_road", False)))
                    epoch_collision_count += collision
                    epoch_offroad_count += offroad

                    uncertainty = float(action_stats["uncertainty"]) if action_stats else 0.0
                    novelty = 0.0
                    selection_score = 0.0
                    stored = False
                    if args.online_mode == "active":
                        embedding = encode_with_module(reference_encoder, obs_vec, device)
                        novelty = selector.novelty_score(embedding)
                        safety_cost = float(cost) + float(collision) + float(offroad)
                        decision = selector.retention_decision(uncertainty, novelty, safety_cost)
                        selection_score = decision["score"]
                        force_seed = len(key_buffer) < args.active_seed_buffer
                        # Preserve the representative online stream. Informative samples
                        # are additionally inserted into the key buffer instead of replacing
                        # ordinary data; this prevents distribution collapse and overfitting.
                        regular_buffer.append(obs_vec, action, next_obs_vec, reward, done_flag)
                        epoch_regular += 1
                        stored = True
                        if decision["is_key"] or force_seed:
                            key_buffer.append(obs_vec, action, next_obs_vec, reward, done_flag)
                            selector.update_online_memory(embedding)
                            epoch_key += 1
                        epoch_gated += int(bool(action_stats and action_stats.get("safety_gated", 0.0)))
                        epoch_uncertainty_sum += uncertainty
                        epoch_novelty_sum += novelty
                        epoch_score_sum += selection_score
                    else:
                        regular_buffer.append(obs_vec, action, next_obs_vec, reward, done_flag)
                        epoch_regular += 1
                        stored = True

                    epoch_retained += int(stored)
                    obs_dict = next_obs_dict
                    total_online_steps += 1
                    epoch_collected += 1
                    epoch_steps += 1
                    epoch_reward += float(reward)
                    epoch_cost += float(cost)
                    step += 1

                    if step % 50 == 0:
                        print(f"[Collect] epoch={epoch} ep={episode} step={step} mode={action_mode} reward={epoch_reward:.2f} regular={len(regular_buffer)} key={len(key_buffer)}")
                    if args.max_steps_per_episode > 0 and step >= args.max_steps_per_episode:
                        done_flag = True

            # Build again because online buffers have now received current-epoch data.
            mixed_buffer = MultiSourceReplayBuffer(
                offline_buffer, regular_buffer, key_buffer,
                current_offline_ratio, args.key_online_ratio,
            )
            uncertainty_metrics = train_uncertainty_heads(
                model, uncertainty_heads if args.online_mode == "active" else None,
                mixed_buffer, args.uncertainty_updates_per_epoch, args.uncertainty_batch_size,
            )
            if args.online_mode == "active":
                # Actor/BC normally sees the representative stream without key duplication,
                # while critic and uncertainty updates receive additional key emphasis.
                # The shared-buffer branch is retained only as a formal component ablation.
                if args.disable_actor_critic_decoupling:
                    actor_buffer = mixed_buffer
                else:
                    actor_buffer = MultiSourceReplayBuffer(
                        offline_buffer, regular_buffer, key_buffer,
                        args.actor_offline_ratio, key_online_ratio=0.0,
                    )
                metrics = model.train(
                    mixed_buffer, iterations=args.updates_per_epoch, batch_size=args.batch_size,
                    actor_replay_buffer=actor_buffer, critic_replay_buffer=mixed_buffer,
                )
            else:
                metrics = model.train(mixed_buffer, iterations=args.updates_per_epoch, batch_size=args.batch_size)
            mean_bc = float(np.mean(metrics["bc_loss"]))
            mean_ql = float(np.mean(metrics["ql_loss"]))
            mean_cr = float(np.mean(metrics["critic_loss"]))
            mean_unc_loss = float(np.mean([x["loss"] for x in uncertainty_metrics])) if uncertainty_metrics else 0.0
            mean_unc_q = float(np.mean([x["q_mean"] for x in uncertainty_metrics])) if uncertainty_metrics else 0.0
            mean_unc_std = float(np.mean([x["q_std"] for x in uncertainty_metrics])) if uncertainty_metrics else 0.0

            retention_rate = epoch_retained / max(1, epoch_collected)
            values = {
                "epoch": epoch, "reward": epoch_reward, "cost": epoch_cost, "steps": epoch_steps,
                "collected": epoch_collected, "retained": epoch_retained, "key_retained": epoch_key,
                "regular_retained": epoch_regular, "retention_rate": retention_rate,
                "key_retention_rate": epoch_key/max(1, epoch_collected), "offline_ratio": current_offline_ratio,
                "collision_rate": epoch_collision_count/max(1, epoch_collected),
                "offroad_rate": epoch_offroad_count/max(1, epoch_collected),
                "safety_gate_rate": epoch_gated/max(1, epoch_collected),
                "bc_loss": mean_bc, "ql_loss": mean_ql, "critic_loss": mean_cr,
                "uncertainty_loss": mean_unc_loss, "uncertainty_q_mean": mean_unc_q,
                "uncertainty_q_std": mean_unc_std,
                "novelty": epoch_novelty_sum/max(1, epoch_collected),
                "selection_score": epoch_score_sum/max(1, epoch_collected),
            }
            for key, value in values.items():
                online_history[key].append(value)

            should_save = epoch % args.save_every == 0 or epoch == args.online_epochs
            if should_save:
                model.save_model(save_dir, id=epoch)
                save_encoder_checkpoint(model, save_dir, epoch, resolved_encoder_ckpt)
                save_uncertainty_checkpoint(uncertainty_heads if args.online_mode == "active" else None, save_dir, epoch)
                save_online_history(save_dir, online_history)

            previous_reward, previous_cost, previous_key_rate = epoch_reward, epoch_cost, values["key_retention_rate"]
            elapsed = time.time()-t0
            print(f"[Epoch {epoch}] mode={args.online_mode} offline={current_offline_ratio:.2f} steps={epoch_steps} "
                  f"regular={epoch_regular} key={epoch_key} retain={retention_rate:.2f} "
                  f"gate={values['safety_gate_rate']:.3f} coll={values['collision_rate']:.3f} "
                  f"offroad={values['offroad_rate']:.3f} reward={epoch_reward:.2f} cost={epoch_cost:.2f} "
                  f"bc={mean_bc:.4f} ql={mean_ql:.4f} cr={mean_cr:.4f} time={elapsed:.1f}s")

        save_online_history(save_dir, online_history)
        print("\n=== ONLINE ADAPTATION COMPLETE ===")
        print(f"Saved checkpoints and history to: {save_dir}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

