"""Evaluate an external offline-RL checkpoint in the shared CARLA protocol."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = ROOT / "example"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))
import gym  # noqa: E402
import easycarla  # noqa: F401,E402

from experiments.chapter1_offline.expanded.train_external_offline import (  # noqa: E402
    DeterministicActor,
    GaussianActor,
    denormalize_action,
)


def obs_to_vector(obs: dict) -> np.ndarray:
    return np.concatenate([
        obs["ego_state"], obs["lane_info"], obs["lidar"],
        obs["nearby_vehicles"], obs["waypoints"],
    ]).astype(np.float32)


def build_env_params(args):
    return {
        "number_of_vehicles": args.number_of_vehicles,
        "number_of_walkers": 0,
        "dt": 0.1,
        "ego_vehicle_filter": "vehicle.tesla.model3",
        "surrounding_vehicle_spawned_randomly": True,
        "port": args.port,
        "town": args.town,
        "use_current_world": False,
        "client_timeout": 30.0,
        "max_time_episode": args.max_steps,
        "max_waypoints": 12,
        "visualize_waypoints": False,
        "desired_speed": 8,
        "max_ego_spawn_times": 200,
        "view_mode": "top",
        "traffic": "off",
        "lidar_max_range": 50.0,
        "max_nearby_vehicles": 5,
    }


def load_policy(checkpoint: Path, method: str, device: torch.device):
    payload = torch.load(checkpoint, map_location=device)
    if method in {"cql", "iql"}:
        actor = GaussianActor().to(device)
    else:
        actor = DeterministicActor().to(device)
    actor.load_state_dict(payload["actor"])
    actor.eval()
    state_mean = torch.as_tensor(payload["state_mean"], dtype=torch.float32, device=device)
    state_std = torch.as_tensor(payload["state_std"], dtype=torch.float32, device=device)
    return actor, state_mean, state_std, payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--method", choices=["td3bc", "cql", "iql", "rebrac"], required=True)
    p.add_argument("--num-episodes", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--number-of-vehicles", type=int, default=50, help="Total vehicles including ego; 50 means 49 background vehicles + 1 ego")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--town", default="Town03")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    actor, state_mean, state_std, payload = load_policy(Path(args.checkpoint), args.method, device)
    env = gym.make("carla-v0", params=build_env_params(args))
    rewards, costs, steps, collisions, offroads = [], [], [], [], []
    for episode in range(args.num_episodes):
        obs = env.reset()
        done = False
        total_reward = total_cost = 0.0
        n_steps = collision = offroad = 0
        while not done and n_steps < args.max_steps:
            raw = obs_to_vector(obs)
            s = (torch.from_numpy(raw).to(device).unsqueeze(0) - state_mean) / state_std
            with torch.no_grad():
                if args.method in {"cql", "iql"}:
                    action_t = actor.deterministic(s)
                else:
                    action_t = actor(s)
            action = denormalize_action(action_t.cpu().numpy())[0]
            obs, reward, cost, done, info = env.step(action)
            total_reward += float(reward)
            total_cost += float(cost)
            collision |= int(bool(info.get("is_collision", False)))
            offroad |= int(bool(info.get("is_off_road", False)))
            n_steps += 1
        rewards.append(total_reward); costs.append(total_cost); steps.append(n_steps)
        collisions.append(collision); offroads.append(offroad)
        print(f"[EPISODE] id={episode} reward={total_reward:.3f} cost={total_cost:.3f} steps={n_steps} collision={collision} offroad={offroad}", flush=True)
    # CARLA 0.9.x may crash in native cleanup when many traffic actors
    # are attached to an externally running world; let process teardown
    # reclaim them after metrics are persisted below.
    row = {
        "method": args.method, "checkpoint": str(Path(args.checkpoint).resolve()),
        "seed": args.seed, "number_of_vehicles": args.number_of_vehicles,
        "avg_reward": float(np.mean(rewards)), "avg_cost": float(np.mean(costs)),
        "avg_steps": float(np.mean(steps)), "collision_rate": float(np.mean(collisions)),
        "offroad_rate": float(np.mean(offroads)), "episodes": args.num_episodes,
        "max_steps": args.max_steps,
    }
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)
    print("=== ROLLOUT SUMMARY ===")
    for k in ("avg_reward", "avg_cost", "avg_steps", "collision_rate", "offroad_rate"):
        print(f"{k}={row[k]:.6f}")


if __name__ == "__main__":
    main()
