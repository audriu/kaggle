#!/usr/bin/env python3
"""Build, push, monitor, and submit GGA Kaggle kernels.

Usage:
  python scripts/submit.py --target submit --push
  python scripts/submit.py --target submit --submit -v 1 -m "v1 upgraded dual-system generalist"
  python scripts/submit.py --target bench --push
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPETITION = "generalist-gaming-agent"


def kaggle_bin() -> str:
    venv_k = Path(sys.executable).parent / "kaggle"
    return str(venv_k) if venv_k.is_file() else "kaggle"


def run(cmd: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, text=True, capture_output=capture)


def wait_for_kernel(slug: str, poll_s: int = 15, max_wait_s: int = 1800) -> str:
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        res = run([kaggle_bin(), "kernels", "status", slug], capture=True)
        out = (res.stdout + res.stderr).strip()
        print(f"[+{time.time() - t0:.0f}s] {out}", flush=True)
        low = out.lower()
        if "complete" in low:
            return "COMPLETE"
        if "error" in low or "cancel" in low:
            return "ERROR"
        time.sleep(poll_s)
    return "TIMEOUT"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", choices=("submit", "bench"), default="submit")
    ap.add_argument("--push", action="store_true", help="build & push kernel to Kaggle")
    ap.add_argument("--wait", action="store_true", help="poll until pushed kernel finishes")
    ap.add_argument("--submit", action="store_true", help="submit completed kernel version to competition")
    ap.add_argument("-v", "--version", type=int, default=None, help="kernel version number to submit")
    ap.add_argument("-m", "--message", default="GGA submission", help="submission message")
    args = ap.parse_args()

    kdir = ROOT / "kernels" / args.target
    if args.push:
        run([sys.executable, str(ROOT / "scripts" / "build_kernel.py"), "--target", args.target])
        run([kaggle_bin(), "kernels", "push", "-p", str(kdir)])

    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    slug = meta["id"]

    if args.wait:
        status = wait_for_kernel(slug)
        if status != "COMPLETE":
            sys.exit(f"Kernel {slug} ended with status {status}")

    if args.submit:
        if args.target != "submit":
            sys.exit("Only --target submit can be submitted to the competition.")
        if args.version is None:
            sys.exit("Specify -v/--version for --submit.")
        run([
            kaggle_bin(), "competitions", "submit",
            "-c", COMPETITION,
            "-k", slug,
            "-v", str(args.version),
            "-f", "submission.parquet",
            "-m", args.message,
        ])


if __name__ == "__main__":
    main()
