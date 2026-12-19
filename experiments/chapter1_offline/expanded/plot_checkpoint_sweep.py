"""Plot checkpoint-step evaluation curves without embedded chart titles.

This script intentionally avoids Matplotlib.  It writes publication SVG first
and creates a PNG preview through a private headless browser profile, which is
stable in the Windows/VSCode environment that may otherwise report 0xc06d007e.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.publication_svg import Axes, PALETTE, circle, legend, nice_ticks, polyline, save_svg, text
from plot_scripts.plot_runtime import render_svg_to_png

COLORS = [PALETTE["gray"], PALETTE["blue"], PALETTE["teal"], PALETTE["red"], PALETTE["gold"], PALETTE["purple"]]


def draw_curve(agg: pd.DataFrame, column: str, ylabel: str, out_stem: Path) -> None:
    groups = [(str(name), group.sort_values("checkpoint_step")) for name, group in agg.groupby("method")]
    groups = [(name, group) for name, group in groups if group[column].notna().any()]
    if not groups:
        return
    all_x = pd.to_numeric(agg["checkpoint_step"], errors="coerce").dropna().tolist()
    all_y = pd.to_numeric(agg[column], errors="coerce").dropna().tolist()
    if not all_x or not all_y:
        return
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    pad = max((ymax - ymin) * 0.10, 1e-6)
    ymin = min(0.0, ymin - pad) if column.endswith("rate") or column == "avg_cost" else ymin - pad
    ymax += pad
    axes = Axes(145, 100, 865, 545, xmin, xmax if xmax > xmin else xmin + 1, ymin, ymax)
    body = []
    if len(groups) > 1:
        body += legend([(name, COLORS[i % len(COLORS)]) for i, (name, _) in enumerate(groups)], 145, 52, 210)
    body += axes.frame(
        [xmin, xmax] if xmax > xmin else [xmin],
        nice_ticks(ymin, ymax, 5),
        xlabel="Training checkpoint",
        ylabel=ylabel,
    )
    for i, (name, group) in enumerate(groups):
        color = COLORS[i % len(COLORS)]
        xs = pd.to_numeric(group["checkpoint_step"], errors="coerce")
        ys = pd.to_numeric(group[column], errors="coerce")
        points = [(axes.sx(float(x)), axes.sy(float(y))) for x, y in zip(xs, ys) if pd.notna(x) and pd.notna(y)]
        if not points:
            continue
        body.append(polyline(points, color, 3.0))
        body.extend(circle(x, y, 4.5, color) for x, y in points)
    save_svg(out_stem.with_suffix(".svg"), 1080, 760, body)
    render_svg_to_png(out_stem.with_suffix(".svg"), out_stem.with_suffix(".png"), scale=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    agg = df.groupby(["method", "checkpoint_step"], as_index=False).agg(
        avg_reward=("avg_reward", "mean"),
        reward_std=("avg_reward", "std"),
        avg_cost=("avg_cost", "mean"),
        cost_std=("avg_cost", "std"),
        avg_steps=("avg_steps", "mean"),
        steps_std=("avg_steps", "std"),
        collision_rate=("collision_rate", "mean"),
        offroad_rate=("offroad_rate", "mean"),
    )
    agg.to_csv(out / "checkpoint_sweep_aggregated.csv", index=False, encoding="utf-8-sig")
    specs = [
        ("avg_reward", "Average reward", "reward_vs_checkpoint"),
        ("avg_cost", "Safety cost", "cost_vs_checkpoint"),
        ("avg_steps", "Average steps", "steps_vs_checkpoint"),
        ("collision_rate", "Collision rate", "collision_rate_vs_checkpoint"),
    ]
    for column, ylabel, stem in specs:
        draw_curve(agg, column, ylabel, out / stem)
    print(f"[saved] figures -> {out}")


if __name__ == "__main__":
    main()
