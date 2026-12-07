# Generalist Gaming Agent — Research Plan

## 1. Ground Truth & Scoring Dynamics

- **32 games total**, 10 min each, unweighted mean normalized score in `[0, 1]` (`0` = idle floor, `1` = human/reference cap).
- **Public LB (16 games) = 4 published sample games (25%) + 12 hidden games (75%).**
- **Private LB (16 games) = 16 unseen games (100%).**
- Top LB as of 2026-12-07: `#1 Daniel Franzen 0.588`, `#2 Majkel 0.505`, `#3 Elias T.-H. Shieh 0.494`, `#4 Android 0.490`, `#5 Keith Tyser 0.477`. Top public notebooks report `0.36–0.429` **with scripted pixel solvers on the 4 sample games** (`~0.25` Public LB, `0.00` Private LB), meaning public generalist performance on hidden games is only `~0.15–0.23`, whereas `#1` is likely averaging `~0.45+` on hidden games.
- **Run-to-run variance:** Real-time timing jitter produces `±0.02–0.04` swings on identical code across Kaggle reruns. Single LB reads are noisy; local/Kaggle CV on scorable unseen games is mandatory for real hill-climbing.

## 2. Validation Strategy (Unseen-Game CV)

- Local CPU (`16 cores, 30 GB RAM, no GPU`):
  - Deterministic unit tests for DSL parser, `Compiler`, perception, `CtlTracker`, enhanced controller sandbox, loop/plateau detectors, and turn-mode gating.
  - Mock-VLM end-to-end tests against real Chromium + Playwright via `gga.runner` on the 4 competition practice games (`asteroid_capitalist`, `blarglike`, `cavebots`, `off_line`).
- Kaggle RTX Pro 6000 (`kernels/bench/`):
  - Scorable unseen browser-game holdout packs (`teddybrown414/gga-practice-pack` — 14 scorable games across Action, Card, Incremental, Puzzle, Strategy, etc.; `alexchilton/gga-open-jam-games-test-set`).
  - Paired runs (e.g., 3 min/game across 6–8 diverse unseen genres) with sample-game solvers **disabled** so we measure true hidden-game generalization in ~25–30 minutes instead of blind 6-hour LB loops.

## 3. Diagnosis of Current Public SOTA Flaws & Our Architecture Upgrades

Auditing the top public stack (`Qwen3.8-Flash-Next` W4A16 + MTP drafter via Pennyroyal SGLang + Fast Actor + Stateful 64k Thinking Coach + 5 Hz Python controllers) revealed seven structural bottlenecks:

1. **Artificial sleep padding & wasted latency:** `ACT_SECONDS=0.25` forces `time.sleep` after fast actor turns and `1.0s` sleeps during startup/unstick. Removing unnecessary sleep lets fast turns land on the very next 200 ms grid point.
2. **Blind 1-frame Actor:** Sending only `[now]` leaves the fast actor blind to velocity, motion direction, and whether its previous command worked. Adding a compact previous-frame thumbnail (`512px` max side) beside the current frame (validated `+0.027` LB in Lumine 2 / Alex Chilton) gives immediate motion & cause-effect grounding at negligible prefill cost.
3. **Broken `MODE: turns` for keyboard turn-based games:** Current public notebooks ban `turns` mode unless `ACT` contains a mouse click/drag (a band-aid for 2048). That lets the fast non-thinking actor spam inputs and ruin keyboard grid puzzles / roguelikes / Sokoban. Fix: gate `turns` mode by actual measured screen stillness (`turn_live < TURN_LIVE_EPS`) + explicit exclusion of high-throughput merge games (`2048`), allowing multi-step planned keyboard AND mouse moves from the Thinking Coach.
4. **Discarded Coach `ACT:` in live mode & stall/loop recovery:** In live mode, the coach's carefully reasoned `ACT:` line is thrown away. Adding a freshness & screen-similarity guard (execute coach's `ACT:` once when the screen still matches request time `< 12s`, MAD `< 0.012`, or when stalled/on menu/in loop) + multi-step screen-hash cycle detection (catching 2–4 state UI oscillations like menu ↔ map) recovers stuck games cleanly.
5. **Failure Reflection & Score-Plateau Pivot:** Persist structured `REFLECT:` failure notes after every death/reset/level-fail across the full 10-minute episode (even across conversation trims), and automatically detect **score plateaus** (coach-read `SCORE:` unchanged for `>= 45s`) to force tactical pivots or controller rewrites instead of repeating dead strategies.
6. **Enhanced 5 Hz Closed-Loop Controller Sandbox (`control(s)`):** The highest leverage for closing the gap toward `0.588`! Upgrade the Python controller API beyond basic RGB blobs:
   - Region-of-interest filtering: `s.find(rgb, tol=30, box=None)` and `s.moving(tol=30, box=None)` so HUD/borders never corrupt target detection.
   - Velocity & threat geometry: expose `blob.vx`, `blob.vy` directly, plus `s.threats(px, py, radius=140, horizon=0.6)` (moving non-static blobs approaching `(px, py)`).
   - Grid & HUD sampling: `s.grid(rows, cols, box=None)` (mean RGB of every cell on an `R×C` board for match-3/Tetris/2048/dungeons), `s.box_rgb(x0, y0, x1, y1)`, and `s.hsv_find(h_range, s_min, v_min, box=None)` (robust to shading/lighting).
   - Keep working controllers alive across minor flashes (`BIG_CHANGE` debounce / auto-resume after brief scene transitions) and allow controllers on clicker/rhythm/merge/tower-defense games where fast deterministic loops outperform VLM latency.
7. **Model & Serving Exploration (Phase 2 on GPU CV):**
   - **v1 Baseline (proven & fast):** `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround` + `albucino` MTP drafter + `ozertuu/gga-sglang-cache-builder` (~6.5 min cold start, rock-solid SGLang).
   - **v2 Model Benchmarks (CV head-to-head):**
     - `dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple` (124.8 GB vs 181.2 GB — faster cold start & lower memory pressure).
     - `huikang/qwen4-35b-a3b-fp8` (60.2 GB, Qwen4 generation, 3B active, zero CPU offload, huge KV cache, ~2x decode speed!) and `evilpsycho42/qwen4-35b-a3b-nvfp4` (46.9 GB, native Blackwell SM120 FP4).
     - Dual-model / specialized fast actor + deep coach (e.g., Qwen4-35B-A3B-NVFP4 + Qwen3.8-Flash-Next or higher-frequency controller synthesis + OCR HUD reader).

## 4. Iteration Roadmap

- **Milestone 1 (v1 — DONE, LB pending `ref 59508304`):** Modular `src/gga_agent/`, local unit + Chromium verification (`g2048` start-step fix), pushed & submitted `vienas/gga-submit` v2 (`Qwen3.8-Flash-Next` + all 6 architectural upgrades + sample-game router) as our live LB anchor.
- **Milestone 2 (CV Harness — DONE, decisive winner found):** Ran head-to-head unseen-game CV on Kaggle RTX Pro 6000 over `teddybrown414/gga-practice-pack` (6 genres × 2.5 min, `USE_SAMPLE_SOLVERS=False`). **`Qwen4-35B-A3B-FP8` (`0.1293`) beat `Qwen3.8-Flash-Next` (`0.0700`) by +85% (won 5/6 genres)** with 91 s faster startup and +39% faster decode (`217.9 tok/s`), despite `24/53` coach calls hitting `COACH_THINK=2000`.
- **Milestone 3 (v2 Qwen4 + Hidden-Game Push — NEXT):**
  1. Fix Qwen4's `24/53` coach length-truncation fallback (tune `COACH_THINK` / concise thinking budget + check SGLang Qwen4 thinking-budget support).
  2. Add rich per-game diagnostics (controller source, reject reasons, coach notes, actor latency) to `bench_results.json` to systematically diagnose & lift low-scoring genres (`radius_raid`, `space_huggers`, `canvas_cruiser`, `klondike`).
  3. Benchmark `Qwen4-35B-A3B-NVFP4` (`evilpsycho42/qwen4-35b-a3b-nvfp4`, 46.9 GB) vs `Qwen4-35B-A3B-FP8` (60.2 GB) and explore higher-frequency controller synthesis, `obs.frames` velocity/optical-flow cues, and multi-game curriculum evaluation on `alexchilton/gga-open-jam-games-test-set`.
  4. Submit verified **v2 (`Qwen4-35B-A3B-FP8`)** to Kaggle LB and compare against v1 (`ref 59508304`).
