# Generalist Gaming Agent (GGA)

Workspace for [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent) (GARC / Kaggle / DeepMind; $50,000 prize pool; deadline **2027-03-01**).

## Task summary

- One offline `Agent` instance plays **32 real-time browser games** (10+ genres) sequentially for **10 minutes each** on an **NVIDIA RTX Pro 6000 (96 GB VRAM)** with internet disabled.
- **Public LB:** 16 games (includes the 4 published sample games + 12 hidden games).
- **Private LB:** 16 completely unseen games (none of the 4 sample games).
- **Real-time lockstep:** 20 fps, decision grid every 4 frames (200 ms). The game never pauses while the agent thinks.
- **Limits:** 9 h total notebook runtime (~6 h typical eval), 15 min max startup before Game 1, 90 s max per single `step()`, 5 submissions/day.

## Layout

```text
competitions/generalist-gaming-agent/
├── notes/
│   ├── research_plan.md   # architecture analysis, CV strategy, hypotheses
│   └── progress_log.md    # dated run log (local tests, GPU CV, Kaggle LB)
├── scripts/
│   ├── setup_data.py      # download competition harness + practice games (+ holdout packs)
│   ├── build_kernel.py    # assemble modular src/gga_agent/ into Kaggle submission & CV notebooks
│   ├── local_test.py      # unit tests + local Playwright/Chromium smoke runs via gga.runner
│   └── submit.py          # build, push, poll status, and submit to Kaggle
├── src/gga_agent/         # modular agent implementation
└── kernels/
    ├── submit/            # Kaggle RTX Pro 6000 submission notebook (vienas/gga-submit)
    └── bench/             # Kaggle RTX Pro 6000 unseen-game CV notebook (vienas/gga-bench)
```

## Setup & day-to-day

```bash
cd /home/a/Music/kaggle
source .venv/bin/activate
uv pip install -r competitions/generalist-gaming-agent/requirements.txt

cd competitions/generalist-gaming-agent
python scripts/setup_data.py --with-holdouts
python scripts/local_test.py --unit
python scripts/local_test.py --smoke --game off_line --seconds 15
python scripts/build_kernel.py --target submit
python scripts/submit.py --push -m "v1 baseline"
```
