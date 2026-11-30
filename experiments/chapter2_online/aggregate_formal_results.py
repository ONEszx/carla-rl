"""Aggregate per-episode logs emitted by compare_methods_same_world.py."""
from __future__ import annotations
import argparse, csv, json, re
from pathlib import Path
import numpy as np

EPISODE = re.compile(
    r"^\[EPISODE\].*?reward=([-+0-9.eE]+) cost=([-+0-9.eE]+) "
    r"steps=([-+0-9.eE]+) collision_rate=([-+0-9.eE]+) "
    r"offroad_rate=([-+0-9.eE]+)", re.MULTILINE
)
METRICS = ("reward", "cost", "steps", "collision_rate", "offroad_rate")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--group", action="append", required=True,
                        help="group_name=method_prefix[,method_prefix...]")
    parser.add_argument("--output_prefix", type=Path, required=True)
    args = parser.parse_args()
    groups = {}
    for spec in args.group:
        name, prefixes = spec.split("=", 1)
        groups[name] = prefixes.split(",")
    rows = []
    for directory in args.input_dirs:
        for log in sorted(directory.glob("*.log")):
            for episode, values in enumerate(EPISODE.findall(log.read_text(encoding="utf-8"))):
                row = {"evaluation": directory.name, "method": log.stem, "episode": episode}
                row.update(dict(zip(METRICS, map(float, values))))
                rows.append(row)
    summary = {}
    for name, prefixes in groups.items():
        selected = [row for row in rows if row["method"] in prefixes]
        if not selected:
            raise RuntimeError(f"No rows found for group {name}: {prefixes}")
        item = {metric: float(np.mean([row[metric] for row in selected])) for metric in METRICS}
        item.update({
            "episodes": len(selected),
            "reward_std_episode": float(np.std([row["reward"] for row in selected], ddof=1)),
            "cost_std_episode": float(np.std([row["cost"] for row in selected], ddof=1)),
        })
        if len(prefixes) > 1:
            per_seed = []
            for method in prefixes:
                subset = [row for row in selected if row["method"] == method]
                per_seed.append({metric: float(np.mean([row[metric] for row in subset])) for metric in METRICS})
            item["per_training_seed"] = per_seed
            item["reward_std_train_seed"] = float(np.std([x["reward"] for x in per_seed], ddof=1))
            item["cost_std_train_seed"] = float(np.std([x["cost"] for x in per_seed], ddof=1))
        summary[name] = item
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    args.output_prefix.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with args.output_prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
