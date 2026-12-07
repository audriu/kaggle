# Generalist Gaming Agent — Local Agent Rules & Invariants

## Competition facts & scoring trap
- **32 games × 10 min** in real-time lockstep (20 fps, 200 ms decision grid; game never pauses while thinking).
- **Public LB (16 games) = 4 published sample games (25%) + 12 hidden games (75%).**
- **Private LB (16 games) = 16 completely unseen games (0 sample games).**
- `huikang/gga-scripted-solvers` (~1.0 on the 4 sample games) is kept in `kernels/submit/` for Public LB parity, **never** in CV (`kernels/bench/` always sets `USE_SAMPLE_SOLVERS=False`).
- Single LB runs have `±0.02–0.04` timing jitter; validate every hidden-game idea on scorable unseen holdouts (`teddybrown414/gga-practice-pack`, `alexchilton/gga-open-jam-games-test-set`) before spending a 6-hour LB slot.

## Environment & local testing invariants
- Local machine: 16 CPU cores, 30 GB RAM, **no local GPU**. All VLM inference runs on Kaggle `NvidiaRtxPro6000` (96 GB VRAM, Blackwell SM120, internet OFF).
- Local `playwright` **must be pinned to `playwright==1.60.0`** to match `data/competition/kit/browsers/chromium-1223`.
- Always set `GGA_HEADLESS=1` and `PLAYWRIGHT_BROWSERS_PATH=<comp>/kit/browsers` when running `gga.runner` or `gga.game.Game` locally (no `xvfb-run` installed).
- Before pushing any kernel, always run `python scripts/local_test.py --unit` and `python scripts/build_kernel.py --target ...` (AST-verified).

## Critical harness & Kaggle invariants
- `gga_practice.install(as_hidden=True, include_samples=False)` **must be called before any `import gga` or `import gga_agent`** (otherwise Python caches the read-only `/kaggle/input` `gga` module and raises `RuntimeError`).
- `Game` loop ends via `while not game.is_terminal():` (catch `EpisodeEnded`; use `game.tools()`, `game.best_value`, `game.get_score()`).
- In `kernels/submit/`: `FULL_COMMIT = False` keeps commit runs to ~25 s (writes placeholder `submission.parquet` via `GGAInferenceServer`); SGLang only launches during `KAGGLE_IS_COMPETITION_RERUN=1` (`SERVE_AT_S = 13*60`, hard limit 15 min, 90 s/step).
- `StartStepWrapper` must only send blind opening probes when `controls`/`description` has an explicit start trigger, a prior `worked` start input exists, or `coach_reads_menu()` is true — otherwise title-less games (`g2048`) get blocked for seconds on turn 1.
- Use RGB `96×54×3` thumbnails (`small_gray` in `perception.py`) — grayscale misses iso-luminant color changes.
- In `protocol_dsl.norm_key()`, resolve `KeyA..Z` / `Digit0..9` **before** `NAMED_LOWER` so keys match `gga.protocol.normalize_key()`.
- `sglang_launcher.find_python312()` supports both `.tar.gz` and `.tgz.bin` (`carsonrodrigues/py312-portable`) so Pennyroyal SGLang works on both Python 3.12 and 3.13 Kaggle images.

## Kaggle sources & kernels
- **Submission kernel:** `vienas/gga-submit` (`kernels/submit/`, currently v2 on Flash-Next W4A16 AutoRound + `albucino` MTP drafter + `dfranzen/pennyroyal-v253` + `ozertuu/gga-sglang-cache-builder` + `carsonrodrigues/py312-portable` + `huikang/gga-scripted-solvers`). `scripts/build_kernel.py --target submit --model qwen4` switches it cleanly to `Qwen4-35B-A3B-FP8`.
- **CV benchmark kernels:** `vienas/gga-bench` (Flash-Next) and `vienas/gga-bench-qwen4` (`huikang/qwen4-35b-a3b-fp8` + `huikang/sglang-qwen4-cu130` + `huikang/cuda-13-0-nvcc`) on `teddybrown414/gga-practice-pack` (6 genres × 2.5 min: `radius_raid`, `g2048`, `space_huggers`, `canvas_cruiser`, `elematter`, `klondike`).
- Log every LB submission and CV result in `notes/progress_log.md`.

## Current state & verified CV findings (2026-12-07)
- **Pending LB submission #1:** `ref 59508304` (`vienas/gga-submit` v2, Flash-Next, submitted 2026-12-07 20:11 UTC / 22:11 local; ~6 h eval). Check with `kaggle competitions submissions -c generalist-gaming-agent`.
- **Unseen-game CV #1 winner — `Qwen4-35B-A3B-FP8` (+85% over Flash-Next, won 5/6 genres):**
  - **Qwen4-35B-A3B-FP8:** Mean **`0.1293`** (`g2048=2736/0.342`, `elematter=6/0.300`, `canvas_cruiser=0.232/0.0465`, `space_huggers=121/0.042`, `klondike=2/0.0385`, `radius_raid=265/0.0066`), startup `279s`, median decode `217.9 tok/s` (peak `339`), `1%` KV usage at 41k ctx, `76.3%` prefix cache reuse, `0` errors.
  - **Qwen3.8-Flash-Next:** Mean **`0.0700`** (`g2048=976/0.122`, `elematter=4/0.200`, `canvas_cruiser=0.183/0.0366`, `space_huggers=117/0.034`, `klondike=1/0.0192`, `radius_raid=325/0.0081`), startup `370s`, median decode `157.0 tok/s`, `79.2%` prefix cache reuse, `0` errors.
- **Immediate next-session priority (v2):**
  1. Check LB score of `ref 59508304` and record it in `notes/progress_log.md`.
  2. Fix **Qwen4 coach truncation bug**: `24/53` (45%) Qwen4 coach calls hit `COACH_THINK=2000` (`finish_reason == 'length'`), doubling coach latency (`13.4s/call`) via fallback calls. Increase/control thinking budget + add concise-reasoning instruction in `SYSTEM_PLAN` (and add per-game coach/controller trace summary to `bench_results.json` to diagnose `radius_raid`, `canvas_cruiser`, `space_huggers`, `klondike`).
  3. Re-verify on `vienas/gga-bench-qwen4`, then build & submit **v2 (`--model qwen4`)** via `vienas/gga-submit`.
