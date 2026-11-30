"""Select an online checkpoint without consulting held-out evaluation rollouts.

The rule uses only metrics collected during adaptation:
    score_t = reward_t - cost_weight * cost_t
and returns the epoch with the largest score.  Keeping this operation separate
from CARLA evaluation prevents selecting checkpoints on the test maps/results.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def select_checkpoint(run_dir: Path, cost_weight: float = 20.0) -> dict:
    history_path = run_dir / "online_training_history.npz"
    history = np.load(history_path)
    epoch = np.asarray(history["epoch"], dtype=int)
    reward = np.asarray(history["reward"], dtype=float)
    cost = np.asarray(history["cost"], dtype=float)
    score = reward - float(cost_weight) * cost
    index = int(np.argmax(score))
    selected = int(epoch[index])
    required = [run_dir / f"actor_{selected}.pth", run_dir / f"critic_{selected}.pth"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Selected checkpoint is incomplete: {missing}")
    return {
        "run_dir": str(run_dir.resolve()),
        "selected_epoch": selected,
        "reward": float(reward[index]),
        "cost": float(cost[index]),
        "selection_score": float(score[index]),
        "cost_weight": float(cost_weight),
        "rule": "argmax(reward - cost_weight * cost)",
        "history_path": str(history_path.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--cost_weight", type=float, default=20.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {}
    for path in args.run_dirs:
        key = f"{path.parent.name}_{path.name}"
        if key in result:
            raise ValueError(f"Duplicate run key: {key}")
        result[key] = select_checkpoint(path, args.cost_weight)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
