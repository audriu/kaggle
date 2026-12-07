# Generalist Gaming Agent — Progress Log

## 2026-12-07

- **Competition audit:** Confirmed `user_has_entered: True`, 0 prior submissions/kernels. Inspected competition harness (`gga/protocol.py` API 1.3, `games.json`, `gga/scoring.py`, `kaggle_evaluation/gga_gateway.py`, `kaggle_evaluation/gga/gga_inference_server.py`) and top public kernels (`ozertuu`, `kindasomethin`, `huikang`, `alexchilton`, `areebbb`, `lightningv08`, `evgendvorkin`, `dennis6886`, `flexonafft`).
- **Leaderboard snapshot (2026-12-07):** #1 Daniel Franzen `0.588`, #2 Majkel `0.505`, #3 Elias T.-H. Shieh `0.494`, #4 Android `0.490`, #5 Keith Tyser `0.477`; top 20 starts at `0.424`; ~1,975 teams.
- **Local hardware:** 16 CPU cores, 30 GB RAM, 818 GB disk free, no local GPU. Local machine will run unit tests + Playwright/Chromium harness tests; GPU inference and unseen-game CV will run on Kaggle NVIDIA RTX Pro 6000 (96 GB VRAM).
- **Workspace scaffolded:** Created `competitions/generalist-gaming-agent/` with modular `src/gga_agent/`, `scripts/`, `kernels/{submit,bench}/`, and `notes/`.
- **Data & local verification:** Downloaded competition harness + 4 sample games (`data/competition/`, 354 MB) and community scorable holdout packs (`teddybrown414/gga-practice-pack`, 14 games across 12 genres; `alexchilton/gga-open-jam-games-test-set`, 54 js13k jam games). Pinned `playwright==1.60.0` to match `kit/browsers/chromium-1223`; verified headless Chromium WebGL runs at `1.001x` real-time speed locally.
- **Modular v1 agent built (`src/gga_agent/`):**
  - `protocol_dsl.py`: key normalization (`KeyW`/`Digit1` fixed to match `gga.protocol.normalize_key`), single-line DSL parser, `ToolTable`, and `Compiler` (fixes multi-op scroll dropping and Shift-typing uppercase).
  - `perception.py`: RGB `96x54x3` thumbnail diff (catches iso-luminant color changes that grayscale misses), auto-crop `CropTracker`, cached 0–999 magenta grid overlay, spatial `change_bbox_grid()`, `make_diff_image()`, and `ScreenCycleDetector` (2–4 state visual cycle detection).
  - `controller.py`: upgraded 5 Hz closed-loop Python controller sandbox with ROI `box=` filtering, `s.hsv_find()`, `s.bright()`/`s.dark()`, `s.grid(rows, cols, box)`, `s.box_rgb()`, attached `blob.vx`/`blob.vy`/`blob.speed`, approaching-projectile `s.threats()`, velocity-enriched `ctl_palette()`, and `ctl_trial()` dry-run validation.
  - `start_step.py`: brief-aware opening/menu navigation with instant restart memory (`worked`).
  - `backend.py` & `sglang_launcher.py`: stateful 64k prefix-cached `CoachConvo`, async `BackgroundCoach`, `SGLangBackend`, `MockBackend`, and offline Pennyroyal SGLang + SM120 cache launcher (with `.tgz.bin` support for `carsonrodrigues/py312-portable`).
  - `agent.py`: zero artificial sleep padding, 2-frame actor (`512px` prev + `1024px` now), keyboard+mouse `MODE: turns` gated by real stillness + anti-merge guard, guarded live-mode `coach-act` execution, persistent `REFLECT:` failure notes, score plateau detection (`>=45s`), and flash-resilient controller lifecycle.
- **Local tests:** All unit tests (`protocol_dsl`, `perception`, `controller_enhanced`, `agent_upgrades`) and live headless Chromium smoke test on `off_line` (`ok`, 39 steps, 0 refusals) PASSED.
- **Kaggle push & submission #1:**
  - `vienas/gga-submit` v1 completed on RTX Pro 6000 in 23 s (verified all 6 inputs, prebuilt SM120 cache, Python 3.12, `huikang/gga-scripted-solvers`, self-test, `RoutedAgent`, `submission.parquet`).
  - `vienas/gga-submit` v2 (with `start_step.py` title-less game fix verified on local `g2048`: `0 -> 32` raw in 7 s) completed cleanly and **submitted to competition (`ref 59508304`, `SubmissionStatus.PENDING`, ~6 h eval)**.
  - Pushed head-to-head unseen-game CV benchmarks (`teddybrown414/gga-practice-pack`, 6 genres × 2.5 min, `USE_SAMPLE_SOLVERS=False`): `vienas/gga-bench` (Flash-Next) and `vienas/gga-bench-qwen4` (`Qwen4-35B-A3B-FP8`).
- **Unseen-game CV #1 Results (6 genres × 2.5 min, pure generalist, no sample solvers):**
  - **Qwen3.8-Flash-Next (W4A16 + MTP, `vienas/gga-bench` v1):** startup `370s`, median decode `157.0 tok/s`, coach `58 calls / 7 fallbacks / 0 errors`, `79.2%` KV cache reuse.
    - `radius_raid=325 (0.0081)`, `g2048=976 (0.1220)`, `space_huggers=117 (0.0340)`, `canvas_cruiser=0.183 (0.0366)`, `elematter=4 (0.2000)`, `klondike=1 (0.0192)` → **MEAN = `0.0700`**.
  - **Qwen4-35B-A3B-FP8 (FP8 + MTP, `vienas/gga-bench-qwen4` v1):** startup `279s` (-91s), median decode `217.9 tok/s` (+39%), max `339 tok/s`, KV usage `1%` at 41k ctx, coach `53 calls / 24 fallbacks / 0 errors`, `76.3%` KV cache reuse.
    - `radius_raid=265 (0.0066)`, `g2048=2736 (0.3420)`, `space_huggers=121 (0.0420)`, `canvas_cruiser=0.232 (0.0465)`, `elematter=6 (0.3000)`, `klondike=2 (0.0385)` → **MEAN = `0.1293` (+85%, wins 5/6 genres!)**.
  - **Diagnostic finding:** Qwen4 triggered `24/53` (45%) coach length-truncation fallbacks (`COACH_THINK=2000` too tight for Qwen4's deeper reasoning -> avg `13.4s/call`). Tuning Qwen4's thinking budget + concise-thinking prompt should roughly halve coach latency and unlock even stronger scores.
