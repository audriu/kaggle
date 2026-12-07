#!/usr/bin/env python3
"""Download Generalist Gaming Agent competition harness/sample games (and optional holdout packs) into ./data/.

Usage:
  python scripts/setup_data.py
  python scripts/setup_data.py --with-holdouts
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
COMPETITION = "generalist-gaming-agent"
HOLDOUT_DATASETS = [
    ("practice_pack", "teddybrown414/gga-practice-pack"),
    ("open_jam", "alexchilton/gga-open-jam-games-test-set"),
]


def kaggle_bin() -> str:
    venv_k = Path(sys.executable).parent / "kaggle"
    if venv_k.is_file():
        return str(venv_k)
    return "kaggle"


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def unzip_all(directory: Path, remove_zip: bool = True) -> None:
    for zpath in sorted(directory.glob("*.zip")):
        print(f"Extracting {zpath.name} -> {directory} ...", flush=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(directory)
        if remove_zip:
            zpath.unlink()


def download_competition(force: bool = False) -> None:
    comp_dir = DATA / "competition"
    comp_dir.mkdir(parents=True, exist_ok=True)
    if (comp_dir / "games.json").is_file() and (comp_dir / "gga" / "protocol.py").is_file() and not force:
        print(f"Competition data already present in {comp_dir}")
        return
    run([kaggle_bin(), "competitions", "download", "-c", COMPETITION, "-p", str(comp_dir)])
    unzip_all(comp_dir, remove_zip=True)
    assert (comp_dir / "games.json").is_file(), "Missing games.json after extraction"
    assert (comp_dir / "gga" / "protocol.py").is_file(), "Missing gga/protocol.py after extraction"
    print(f"Competition harness & sample games ready in {comp_dir}")


def download_holdouts(force: bool = False) -> None:
    for name, slug in HOLDOUT_DATASETS:
        out_dir = DATA / "holdouts" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        if any(out_dir.iterdir()) and not force:
            print(f"Holdout {name} already present in {out_dir}")
            continue
        run([kaggle_bin(), "datasets", "download", "-d", slug, "-p", str(out_dir), "--unzip"])
        print(f"Holdout {name} ({slug}) ready in {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--with-holdouts", action="store_true", help="also download community scorable holdout game packs")
    ap.add_argument("--holdouts-only", action="store_true", help="only download holdout game packs")
    ap.add_argument("--force", action="store_true", help="re-download even if files already exist")
    args = ap.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / ".gitkeep").touch()
    if not args.holdouts_only:
        download_competition(force=args.force)
    if args.with_holdouts or args.holdouts_only:
        download_holdouts(force=args.force)


if __name__ == "__main__":
    main()
