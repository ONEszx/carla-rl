"""Backend-independent plotting helpers for EasyCarla-RL.

The project is developed on Windows where importing Matplotlib may load a GUI
backend or a mismatched Qt/Tk DLL and fail with ``0xc06d007e``.  Formal figures
therefore use the dependency-free SVG toolkit in ``experiments.publication_svg``
and optionally rasterize SVG with headless Chrome.  No plotting script should
import ``matplotlib.pyplot`` at module import time.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def configure_headless_environment(project_root: str | Path | None = None) -> None:
    """Set non-GUI environment variables before any optional plotting import."""
    root = Path(project_root or Path(__file__).resolve().parents[1])
    mpl_dir = root / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("TK_SILENCE_DEPRECATION", "1")


def _svg_size(svg_path: Path) -> tuple[int, int]:
    text = svg_path.read_text(encoding="utf-8", errors="ignore")[:1200]
    match = re.search(r'<svg[^>]*width="([0-9.]+)"[^>]*height="([0-9.]+)"', text)
    if not match:
        return 1080, 820
    return max(1, round(float(match.group(1)))), max(1, round(float(match.group(2))))


def _chrome_path() -> str | None:
    candidates = [
        shutil.which("chrome"),
        shutil.which("chrome.exe"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(candidate)
    return None


def render_svg_to_png(svg_path: str | Path, png_path: str | Path, scale: int = 2) -> bool:
    """Rasterize an SVG with a private headless-browser profile.

    Returning ``False`` is intentional: SVG remains the authoritative vector
    output, so a missing browser never makes an experiment fail.
    """
    svg = Path(svg_path).resolve()
    png = Path(png_path).resolve()
    if not svg.exists():
        raise FileNotFoundError(svg)
    chrome = _chrome_path()
    if chrome is None:
        print(f"[Plot] SVG saved; PNG skipped (Chrome/Edge not found): {svg}")
        return False
    width, height = _svg_size(svg)
    png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="easycarla_chrome_") as profile:
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={profile}",
            f"--window-size={width * scale},{height * scale}",
            f"--screenshot={png}",
            svg.as_uri(),
        ]
        try:
            result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    timeout=90, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"[Plot] SVG saved; PNG conversion skipped: {exc}")
            return False
    if result.returncode != 0 or not png.exists() or png.stat().st_size == 0:
        print(f"[Plot] SVG saved; PNG conversion failed (returncode={result.returncode})")
        return False
    print(f"[Plot] saved {png}")
    return True


def save_svg_and_png(svg_path: str | Path, png_path: str | Path, *, scale: int = 2) -> None:
    """Convert an already-written SVG to PNG without importing Matplotlib."""
    render_svg_to_png(svg_path, png_path, scale=scale)
