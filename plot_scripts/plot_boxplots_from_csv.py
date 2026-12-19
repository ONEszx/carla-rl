# -*- coding: utf-8 -*-
"""Draw boxplots from Chapter-1 CARLA CSV result files.

Examples
--------
Single summary file (works, but each method has only one value):
    python plot_scripts/plot_boxplots_from_csv.py \
        --input outputs/chapter1_offline/formal/town03_seed123/summary.csv \
        --output_dir outputs/chapter1_offline/plots/town03_seed123

Episode-level or multi-seed CSV:
    python plot_scripts/plot_boxplots_from_csv.py \
        --input outputs/chapter1_offline/formal/town03_aggregate.csv \
        --group_col method \
        --metrics reward cost steps \
        --output_dir outputs/chapter1_offline/plots/town03

Multiple CSV files can be supplied. They are concatenated before plotting:
    python plot_scripts/plot_boxplots_from_csv.py \
        --input outputs/chapter1_offline/formal/town04_aggregate.csv \
                outputs/chapter1_offline/formal/town05_aggregate.csv \
        --group_col method --metrics reward cost \
        --output_dir outputs/chapter1_offline/plots/town04_town05
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_METRICS = [
    "reward",
    "cost",
    "steps",
    "collision_rate",
    "offroad_rate",
    "avg_reward",
    "avg_cost",
    "avg_steps",
]

METHOD_ORDER = ["baseline", "encoder_only", "full"]
METHOD_LABELS = {
    "baseline": "Baseline",
    "encoder_only": "Encoder-only",
    "full": "Full",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw one boxplot per metric from Chapter-1 CSV files."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more CSV files. Files are concatenated by rows.",
    )
    parser.add_argument(
        "--group_col",
        default="method",
        help="Column used as the boxplot group, default: method.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=None,
        help="Numeric columns to plot. If omitted, common metric columns are auto-detected.",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/chapter1_offline/plots",
        help="Directory for generated figures.",
    )
    parser.add_argument(
        "--prefix",
        default="boxplot",
        help="Filename prefix, default: boxplot.",
    )
    parser.add_argument(
        "--title_prefix",
        default="Chapter 1 CARLA",
        help="Prefix shown in figure titles.",
    )
    parser.add_argument(
        "--language",
        choices=["en", "zh"],
        default="zh",
        help="Figure language, default: zh.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG resolution, default: 300.",
    )
    parser.add_argument(
        "--show_points",
        action="store_true",
        help="Overlay individual observations on each boxplot.",
    )
    parser.add_argument(
        "--no_grid",
        action="store_true",
        help="Disable horizontal grid lines.",
    )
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
            raise ValueError(
                f"Requested metric columns are missing: {missing}. "
                f"Available columns: {list(df.columns)}"
            )
        return requested

    metrics = [column for column in DEFAULT_METRICS if column in df.columns]
    if not metrics:
        numeric = df.select_dtypes(include="number").columns.tolist()
        metrics = [column for column in numeric if not column.startswith("_")]
    if not metrics:
        raise ValueError("No numeric metric columns were found.")
    return metrics


def ordered_groups(series: pd.Series) -> list[str]:
    values = [str(value) for value in series.dropna().unique()]
    preferred = [value for value in METHOD_ORDER if value in values]
    remaining = sorted(value for value in values if value not in preferred)
    return preferred + remaining


def labels_for(groups: list[str], language: str) -> list[str]:
    if language == "zh":
        zh = {
            "baseline": "基线",
            "encoder_only": "Encoder-only",
            "full": "Full",
        }
        return [zh.get(group, group) for group in groups]
    return [METHOD_LABELS.get(group, group) for group in groups]


def metric_label(metric: str, language: str) -> str:
    if language == "zh":
        return {
            "reward": "平均奖励",
            "avg_reward": "平均奖励",
            "cost": "安全成本",
            "avg_cost": "平均安全成本",
            "steps": "步数",
            "avg_steps": "平均步数",
            "collision_rate": "碰撞率",
            "offroad_rate": "越界率",
        }.get(metric, metric)
    return {
        "reward": "Reward",
        "avg_reward": "Average reward",
        "cost": "Cost",
        "avg_cost": "Average cost",
        "steps": "Steps",
        "avg_steps": "Average steps",
        "collision_rate": "Collision rate",
        "offroad_rate": "Off-road rate",
    }.get(metric, metric)


def draw_one_metric(
    df: pd.DataFrame,
    metric: str,
    groups: list[str],
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    values = []
    valid_groups = []
    for group in groups:
        series = pd.to_numeric(
            df.loc[df[args.group_col].astype(str) == group, metric],
            errors="coerce",
        ).dropna()
        if len(series) == 0:
            continue
        values.append(series.to_numpy())
        valid_groups.append(group)

    if not values:
        print(f"[SKIP] {metric}: no numeric values")
        return

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    bp = ax.boxplot(
        values,
        patch_artist=True,
        labels=labels_for(valid_groups, args.language),
        showmeans=True,
        meanline=False,
        widths=0.55,
        medianprops={"color": "#111827", "linewidth": 2.0},
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#111827", "markersize": 5},
        whiskerprops={"color": "#4b5563"},
        capprops={"color": "#4b5563"},
        flierprops={"marker": "o", "markerfacecolor": "#6b7280", "markeredgecolor": "none", "alpha": 0.55, "markersize": 4},
    )

    colors = ["#9ecae1", "#a1d99b", "#fdae6b", "#dadaeb", "#fcbba1"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)

    if args.show_points:
        for index, array in enumerate(values, start=1):
            # Deterministic horizontal jitter, useful for small samples.
            if len(array) > 1:
                jitter = ((pd.Series(range(len(array))) % 7) - 3).to_numpy() * 0.018
            else:
                jitter = [0.0]
            ax.scatter(
                [index + value for value in jitter],
                array,
                s=20,
                color="#374151",
                alpha=0.65,
                zorder=3,
            )

    ax.set_xlabel("方法" if args.language == "zh" else "Method")
    ax.set_ylabel(metric_label(metric, args.language))
    ax.set_title(f"{args.title_prefix}：{metric_label(metric, args.language)}" if args.language == "zh" else f"{args.title_prefix}: {metric_label(metric, args.language)}")
    if not args.no_grid:
        ax.yaxis.grid(True, linestyle="--", alpha=0.28)
        ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.prefix}_{metric}"
    fig.savefig(output_dir / f"{stem}.png", dpi=args.dpi, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVE] {output_dir / (stem + '.png')}")
    print(f"       groups={valid_groups}, counts={[len(array) for array in values]}")


def main() -> None:
    args = parse_args()
    df = load_csvs(args.input)
    if args.group_col not in df.columns:
        raise ValueError(
            f"Group column '{args.group_col}' is missing. Available columns: {list(df.columns)}"
        )
    df[args.group_col] = df[args.group_col].astype(str)
    metrics = choose_metrics(df, args.metrics)
    groups = ordered_groups(df[args.group_col])

    print(f"[INFO] groups={groups}")
    print(f"[INFO] metrics={metrics}")
    for metric in metrics:
        draw_one_metric(df, metric, groups, args, Path(args.output_dir))

    counts = df.groupby(args.group_col).size().to_dict()
    small = {group: count for group, count in counts.items() if count < 2}
    if small:
        print(
            "[WARN] Some groups contain fewer than two observations: "
            f"{small}. The corresponding boxplots are degenerate; use episode-level "
            "or multi-seed rows for meaningful dispersion statistics."
        )


if __name__ == "__main__":
    main()
