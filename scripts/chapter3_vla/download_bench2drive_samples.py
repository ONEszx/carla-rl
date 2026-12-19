from __future__ import annotations

import os
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download

REPO_ID = "rethinklab/Bench2Drive"
FILES = [
    "Accident_Town03_Route101_Weather23.tar.gz",
    "BlockedIntersection_Town03_Route134_Weather3.tar.gz",
    "ConstructionObstacle_Town03_Route60_Weather8.tar.gz",
    "DynamicObjectCrossing_Town01_Route1_Weather1.tar.gz",
]

ROOT = Path(r"F:\Bench2Drive")
ARCHIVE_DIR = ROOT / "raw" / "sample_archives"
OUTPUT_DIR = ROOT / "processed" / "tri_view_sample"
KEEP_PARTS = {
    "anno",
    "rgb_front",
    "rgb_front_left",
    "rgb_front_right",
}


def should_keep(name: str) -> bool:
    parts = set(PurePosixPath(name.replace("\\", "/")).parts)
    return bool(parts & KEEP_PARTS)


def safe_target(base: Path, member_name: str) -> Path:
    target = (base / PurePosixPath(member_name)).resolve()
    base_resolved = base.resolve()
    if target != base_resolved and base_resolved not in target.parents:
        raise RuntimeError(f"Unsafe archive path: {member_name}")
    return target


def extract_selected(archive: Path, destination: Path) -> tuple[int, int]:
    files = 0
    total_bytes = 0
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf:
            if not member.isfile() or not should_keep(member.name):
                continue
            target = safe_target(destination, member.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tf.extractfile(member)
            if source is None:
                continue
            with source, target.open("wb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)
            files += 1
            total_bytes += member.size
    return files, total_bytes


def main() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Archive directory: {ARCHIVE_DIR}")
    print(f"Output directory:  {OUTPUT_DIR}")

    for filename in FILES:
        print(f"\nDownloading {filename} ...", flush=True)
        downloaded = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=filename,
                local_dir=ARCHIVE_DIR,
            )
        )
        scene_name = filename.removesuffix(".tar.gz")
        scene_output = OUTPUT_DIR / scene_name
        print(f"Extracting tri-view RGB and annotations to {scene_output} ...", flush=True)
        count, size = extract_selected(downloaded, scene_output)
        print(f"Extracted {count} files, {size / 1024**2:.1f} MiB", flush=True)

    print("\nDone.")


if __name__ == "__main__":
    main()
