"""Audit traffic-related state occupancy in the fixed offline HDF5 dataset.

This script does not infer the original CARLA spawn count. It measures what the
stored 307-D observations actually contain, which is the relevant train-side
distribution for diagnosing train/evaluation mismatch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


# 307-D state layout used by EasyCarla-RL.
EGO = slice(0, 9)
LANE = slice(9, 11)
LIDAR = slice(11, 251)
NEARBY = slice(251, 271)  # 5 vehicles x [local_x, local_y, rel_yaw, speed]
WAYPOINTS = slice(271, 307)


def summarize_array(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/easycarla_offline_dataset.hdf5")
    parser.add_argument("--output", default="outputs/chapter1_offline/expanded/audit/traffic_distribution.json")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    args = parser.parse_args()

    total = 0
    nearby_nonzero = 0
    nearby_slots = 0
    front_valid = 0
    lidar_nonzero = 0
    nearby_speed_values: list[np.ndarray] = []
    front_distances: list[np.ndarray] = []

    with h5py.File(args.data, "r") as f:
        observations = f["observations"]
        if observations.shape[1] != 307:
            raise ValueError(f"Expected 307-D observations, got {observations.shape}")

        for start in range(0, observations.shape[0], args.chunk_size):
            batch = observations[start : start + args.chunk_size].astype(np.float32)
            total += len(batch)

            nearby = batch[:, NEARBY].reshape(-1, 5, 4)
            occupied = np.any(np.abs(nearby[:, :, :3]) > 1e-6, axis=2)
            nearby_nonzero += int(np.any(occupied, axis=1).sum())
            nearby_slots += int(occupied.sum())
            nearby_speed_values.append(nearby[:, :, 3][occupied])

            # ego_state[7] is front_vehicle_distance in the current environment.
            front = batch[:, 7]
            valid_front = np.isfinite(front) & (front > 1e-6)
            front_valid += int(valid_front.sum())
            front_distances.append(front[valid_front])

            lidar = batch[:, LIDAR]
            lidar_nonzero += int(np.any(np.abs(lidar) > 1e-6, axis=1).sum())

    speed_values = np.concatenate([x for x in nearby_speed_values if len(x)] or [np.empty(0)])
    front_values = np.concatenate([x for x in front_distances if len(x)] or [np.empty(0)])
    result = {
        "data": str(Path(args.data)),
        "transitions": total,
        "observation_dim": 307,
        "nearby_vehicle_nonzero_transition_ratio": nearby_nonzero / max(total, 1),
        "average_nonzero_nearby_vehicle_slots": nearby_slots / max(total, 1),
        "front_vehicle_distance_valid_ratio": front_valid / max(total, 1),
        "lidar_nonzero_transition_ratio": lidar_nonzero / max(total, 1),
        "nearby_speed_nonzero_values": summarize_array(speed_values) if len(speed_values) else {},
        "front_vehicle_distance_valid_values": summarize_array(front_values) if len(front_values) else {},
        "interpretation": "These statistics describe stored observation occupancy; they do not prove the original spawn count.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
