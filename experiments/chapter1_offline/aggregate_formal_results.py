"""Aggregate Chapter-1 CARLA evaluation summaries across evaluation seeds."""
from __future__ import annotations
import argparse, csv, json, statistics
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dirs", nargs="+", required=True, help="Directories containing summary.json")
    p.add_argument("--output_prefix", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    rows = []
    for directory in args.input_dirs:
        path = Path(directory) / "summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("methods", payload.get("results", []))
        for item in payload:
            rows.append({
                "evaluation_dir": str(Path(directory).resolve()),
                "method": item["method"],
                "reward": float(item.get("avg_reward", item.get("reward", 0.0))),
                "cost": float(item.get("avg_cost", item.get("cost", 0.0))),
                "steps": float(item.get("avg_steps", item.get("steps", 0.0))),
                "collision_rate": float(item.get("collision_rate", 0.0)),
                "offroad_rate": float(item.get("offroad_rate", 0.0)),
            })
    grouped = {}
    for method in sorted({r["method"] for r in rows}):
        selected = [r for r in rows if r["method"] == method]
        def mean(key): return statistics.fmean(r[key] for r in selected)
        grouped[method] = {
            "reward": mean("reward"), "cost": mean("cost"), "steps": mean("steps"),
            "collision_rate": mean("collision_rate"), "offroad_rate": mean("offroad_rate"),
            "evaluation_seeds": len(selected), "episodes": len(selected) * 3,
            "reward_std_evaluation_seed": statistics.stdev([r["reward"] for r in selected]) if len(selected) > 1 else 0.0,
            "cost_std_evaluation_seed": statistics.stdev([r["cost"] for r in selected]) if len(selected) > 1 else 0.0,
        }
    out = Path(args.output_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(grouped, indent=2), encoding="utf-8")
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(grouped, indent=2))

if __name__ == "__main__":
    main()
