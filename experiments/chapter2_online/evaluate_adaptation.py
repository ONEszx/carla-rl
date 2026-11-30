"""Evaluate an adapted checkpoint on source and target maps and save machine-readable summaries."""
from __future__ import annotations
import argparse, csv, json, os, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVALUATOR = ROOT / "example" / "run_dql_in_carla.py"
METRICS = ("avg_reward", "avg_cost", "avg_steps", "collision_rate", "offroad_rate")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--model_id", type=int, default=None)
    p.add_argument("--maps", nargs="+", default=["Town10HD_Opt", "Town03"])
    p.add_argument("--num_episodes", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--number_of_vehicles", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_dir", required=True)
    return p.parse_args()


def parse_summary(text):
    out = {}
    for key in METRICS:
        m = re.search(rf"^{key}=([-+0-9.eE]+)$", text, re.MULTILINE)
        if not m:
            raise RuntimeError(f"Missing {key} in evaluator output")
        out[key] = float(m.group(1))
    return out


def main():
    args = parse_args()
    output = Path(args.output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    rows = []
    for town in args.maps:
        cmd = [sys.executable, str(EVALUATOR), "--ckpt_dir", str(Path(args.ckpt_dir).resolve()),
               "--num_episodes", str(args.num_episodes), "--max_steps", str(args.max_steps),
               "--number_of_vehicles", str(args.number_of_vehicles), "--number_of_walkers", "0",
               "--device", args.device, "--port", str(args.port), "--seed", str(args.seed), "--town", town, "--reload_world"]
        if args.model_id is not None:
            cmd += ["--model_id", str(args.model_id)]
        print("[Evaluate]", " ".join(cmd), flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (output / f"{town}.log").write_text(proc.stdout, encoding="utf-8")
        print(proc.stdout)
        if proc.returncode != 0:
            raise RuntimeError(f"Evaluation failed on {town} with exit code {proc.returncode}")
        rows.append({"map": town, **parse_summary(proc.stdout)})
    (output / "evaluation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (output / "evaluation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["map", *METRICS]); writer.writeheader(); writer.writerows(rows)
    print(f"Saved evaluation to {output}")

if __name__ == "__main__":
    main()
