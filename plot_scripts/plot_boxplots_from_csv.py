# -*- coding: utf-8 -*-
"""Draw publication-style boxplots from Chapter-1 CARLA CSV files.

The renderer is dependency-light: Pandas loads the data and the project SVG
writer draws the figure.  Matplotlib is deliberately not imported because a
Windows backend/DLL mismatch can cause 0xc06d007e in VSCode.  Every plot is
saved as SVG and, when Chrome/Edge is available, a PNG preview is generated.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.publication_svg import Axes, PALETTE, circle, error_bar, line, nice_ticks, rect, save_svg, text
from plot_scripts.plot_runtime import render_svg_to_png

DEFAULT_METRICS = ["reward", "cost", "steps", "collision_rate", "offroad_rate", "avg_reward", "avg_cost", "avg_steps"]
METHOD_ORDER = ["baseline", "encoder_only", "full"]
METHOD_COLORS = ["#9ecae1", "#a1d99b", "#fdae6b", "#dadaeb", "#fcbba1"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw one title-free boxplot per metric from Chapter-1 CSV files.")
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--group_col", default="method")
    parser.add_argument("--metrics", nargs="+", default=None)
    parser.add_argument("--output_dir", default="outputs/chapter1_offline/plots")
    parser.add_argument("--prefix", default="boxplot")
    parser.add_argument("--title_prefix", default="", help="Kept for CLI compatibility; titles are intentionally disabled.")
    parser.add_argument("--language", choices=["en", "zh"], default="zh")
    parser.add_argument("--dpi", type=int, default=300, help="Kept for CLI compatibility; PNG is rendered at 2x SVG size.")
    parser.add_argument("--show_points", action="store_true")
    parser.add_argument("--no_grid", action="store_true")
    return parser.parse_args()


def load_csvs(paths: Iterable[str]) -> pd.DataFrame:
    frames = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")
        frame = pd.read_csv(path)
        frame["_source_file"] = path.stem
        frames.append(frame)
        print(f"[LOAD] {path} rows={len(frame)} columns={list(frame.columns)}")
    if not frames:
        raise ValueError("No CSV files were loaded.")
    return pd.concat(frames, ignore_index=True)


def choose_metrics(df: pd.DataFrame, requested: list[str] | None) -> list[str]:
    if requested:
        missing = [column for column in requested if column not in df.columns]
        if missing:
            raise ValueError(f"Requested metric columns are missing: {missing}")
        return requested
    metrics = [column for column in DEFAULT_METRICS if column in df.columns]
    if not metrics:
        metrics = [column for column in df.select_dtypes(include="number").columns if not column.startswith("_")]
    if not metrics:
        raise ValueError("No numeric metric columns were found.")
    return metrics


def ordered_groups(series: pd.Series) -> list[str]:
    values = [str(value) for value in series.dropna().unique()]
    return [value for value in METHOD_ORDER if value in values] + sorted(value for value in values if value not in METHOD_ORDER)


def labels_for(groups: list[str], language: str) -> list[str]:
    if language == "zh":
        labels = {"baseline": "基线", "encoder_only": "Encoder-only", "full": "完整方法"}
    else:
        labels = {"baseline": "Baseline", "encoder_only": "Encoder-only", "full": "Full"}
    return [labels.get(group, group) for group in groups]


def metric_label(metric: str, language: str) -> str:
    labels = {
        "zh": {"reward": "平均奖励", "avg_reward": "平均奖励", "cost": "安全代价", "avg_cost": "平均安全代价", "steps": "步数", "avg_steps": "平均步数", "collision_rate": "碰撞率", "offroad_rate": "越界率"},
        "en": {"reward": "Reward", "avg_reward": "Average reward", "cost": "Cost", "avg_cost": "Average cost", "steps": "Steps", "avg_steps": "Average steps", "collision_rate": "Collision rate", "offroad_rate": "Off-road rate"},
    }
    return labels[language].get(metric, metric)


def _stats(series: pd.Series) -> dict[str, float]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        raise ValueError("empty series")
    q1 = float(values.quantile(0.25))
    med = float(values.quantile(0.50))
    q3 = float(values.quantile(0.75))
    iqr = max(q3 - q1, 0.0)
    lower = float(values[values >= q1 - 1.5 * iqr].min())
    upper = float(values[values <= q3 + 1.5 * iqr].max())
    return {"q1": q1, "median": med, "q3": q3, "lower": lower, "upper": upper, "mean": float(values.mean()), "values": values.tolist()}


def draw_one_metric(df: pd.DataFrame, metric: str, groups: list[str], args: argparse.Namespace, output_dir: Path) -> None:
    stats = []
    valid_groups = []
    for group in groups:
        series = df.loc[df[args.group_col].astype(str) == group, metric]
        try:
            item = _stats(series)
        except ValueError:
            continue
        stats.append(item)
        valid_groups.append(group)
    if not stats:
        print(f"[SKIP] {metric}: no numeric values")
        return

    ymin = min(item["lower"] for item in stats)
    ymax = max(item["upper"] for item in stats)
    if ymin == ymax:
        pad = max(abs(ymin) * 0.1, 1.0)
    else:
        pad = (ymax - ymin) * 0.10
    ymin -= pad
    ymax += pad
    axes = Axes(145, 75, 865, 560, -0.5, len(stats) - 0.5, ymin, ymax)
    body = axes.frame(
        list(range(len(stats))),
        nice_ticks(ymin, ymax, 5),
        xlabel="方法" if args.language == "zh" else "Method",
        ylabel=metric_label(metric, args.language),
        xfmt=lambda value: labels_for(valid_groups, args.language)[int(round(value))],
    )
    if not args.no_grid:
        pass  # Axes.frame already provides the restrained horizontal grid.
    box_width = min(0.34, 0.62 / max(1, len(stats)))
    for index, item in enumerate(stats):
        x = axes.sx(index)
        q1 = axes.sy(item["q1"])
        med = axes.sy(item["median"])
        q3 = axes.sy(item["q3"])
        low = axes.sy(item["lower"])
        high = axes.sy(item["upper"])
        color = METHOD_COLORS[index % len(METHOD_COLORS)]
        body.append(line(x, low, x, high, PALETTE["muted"], 1.5))
        body.append(line(x - 18, low, x + 18, low, PALETTE["muted"], 1.5))
        body.append(line(x - 18, high, x + 18, high, PALETTE["muted"], 1.5))
        body.append(rect(x - box_width * axes.w / (axes.xmax - axes.xmin), q3, 2 * box_width * axes.w / (axes.xmax - axes.xmin), q1 - q3, color, PALETTE["ink"], 1.0, 0.88))
        body.append(line(x - box_width * axes.w / (axes.xmax - axes.xmin), med, x + box_width * axes.w / (axes.xmax - axes.xmin), med, PALETTE["ink"], 2.0))
        mean_y = axes.sy(item["mean"])
        body.append(circle(x, mean_y, 5, "white", PALETTE["ink"], 1.5))
        if args.show_points:
            values = item["values"]
            for j, value in enumerate(values):
                jitter = ((j % 7) - 3) * 5.0
                body.append(circle(x + jitter, axes.sy(value), 3, PALETTE["muted"], "none", 0.0))

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.prefix}_{metric}"
    svg = output_dir / f"{stem}.svg"
    save_svg(svg, 1080, 760, body)
    render_svg_to_png(svg, output_dir / f"{stem}.png", scale=2)
    print(f"[SAVE] {svg}")
    print(f"       groups={valid_groups}, counts={[len(item['values']) for item in stats]}")


def main() -> None:
    args = parse_args()
    df = load_csvs(args.input)
    if args.group_col not in df.columns:
        raise ValueError(f"Group column '{args.group_col}' is missing. Available columns: {list(df.columns)}")
    df[args.group_col] = df[args.group_col].astype(str)
    metrics = choose_metrics(df, args.metrics)
    groups = ordered_groups(df[args.group_col])
    print(f"[INFO] groups={groups}")
    print(f"[INFO] metrics={metrics}")
    for metric in metrics:
        draw_one_metric(df, metric, groups, args, Path(args.output_dir))


if __name__ == "__main__":
    main()
