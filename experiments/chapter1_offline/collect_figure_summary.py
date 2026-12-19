"""Collect Chapter-1 figure scripts, raw data, and generated figures.

The summary directory is intentionally self-contained enough to reproduce the
paper figures without mixing raw evaluation data with rendered images.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path


CODE_FILES = [
    Path("experiments/chapter1_offline/plot_formal_results.py"),
    Path("experiments/chapter1_offline/plot_training_dynamics.py"),
    Path("experiments/chapter1_offline/plot_advantage_summary.py"),
    Path("experiments/chapter1_offline/expanded/plot_checkpoint_sweep.py"),
    Path("plot_scripts/plot_boxplots_from_csv.py"),
    Path("plot_scripts/plot_runtime.py"),
    Path("experiments/publication_svg.py"),
]


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists() or not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/chapter1_offline/figure_summary")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    summary = (root / args.output_dir).resolve()
    code_dir = summary / "code"
    raw_dir = summary / "raw_data"
    figure_dir = summary / "figures"
    for directory in (code_dir, raw_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for relative in CODE_FILES:
        copy_file(root / relative, code_dir / relative.name)

    raw_roots = [
        root / "outputs/chapter1_offline/formal",
        root / "outputs/chapter1_offline/formal_training",
        root / "outputs/chapter1_offline/representation",
        root / "outputs/chapter1_offline/ablations",
    ]
    raw_extensions = {".csv", ".json", ".npz", ".txt", ".log"}
    copied_raw = []
    for raw_root in raw_roots:
        if not raw_root.exists():
            continue
        for src in raw_root.rglob("*"):
            if src.is_file() and src.suffix.lower() in raw_extensions and not any(token in str(src).lower() for token in ("town10", "town04", "town05")):
                relative = src.relative_to(root / "outputs/chapter1_offline")
                dst = raw_dir / relative
                copy_file(src, dst)
                copied_raw.append(str(relative).replace("\\", "/"))

    figure_roots = [
        root / "outputs/chapter1_offline/formal",
        root / "outputs/chapter1_offline/formal_training",
        root / "outputs/chapter1_offline/ablations",
    ]
    figure_extensions = {".svg", ".png", ".pdf"}
    copied_figures = []
    for figure_root in figure_roots:
        if not figure_root.exists():
            continue
        for src in figure_root.rglob("*"):
            if src.is_file() and src.suffix.lower() in figure_extensions and not any(token in str(src).lower() for token in ("town10", "town04", "town05", "source_domain", "other_domain")):
                relative = src.relative_to(root / "outputs/chapter1_offline")
                dst = figure_dir / relative
                copy_file(src, dst)
                copied_figures.append(str(relative).replace("\\", "/"))

    manifest = {
        "collected_at": datetime.now().isoformat(timespec="seconds"),
        "chapter": "chapter1_offline",
        "code_files": [str(path).replace("\\", "/") for path in CODE_FILES],
        "raw_files": sorted(set(copied_raw)),
        "figure_files": sorted(set(copied_figures)),
        "note": "SVG is the thesis master; PNG/PDF are previews or print exports.",
    }
    (summary / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (summary / "README.md").write_text(
        "# 第一章图表汇总\n\n"
        "- `code/`：本章绘图代码副本；\n"
        "- `raw_data/`：训练历史、评估 CSV/JSON/NPZ 和配置日志；\n"
        "- `figures/`：生成的 SVG/PNG/PDF；\n"
        "- `manifest.json`：本次收集的文件清单。\n\n"
        "第一章正式协议固定为 Town03、50 辆背景车辆；训练过程曲线每个 epoch 一个点，当前正式协议为 100 个 epoch，因此训练曲线为 100 个点。\n",
        encoding="utf-8",
    )
    print(summary)
    print(f"raw files: {len(set(copied_raw))}")
    print(f"figure files: {len(set(copied_figures))}")


if __name__ == "__main__":
    main()
