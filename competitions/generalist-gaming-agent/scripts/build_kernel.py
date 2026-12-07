#!/usr/bin/env python3
"""Bundle modular src/gga_agent/ into self-contained Kaggle notebooks for submit & unseen-game CV.

Usage:
  python scripts/build_kernel.py --target submit
  python scripts/build_kernel.py --target bench
  python scripts/build_kernel.py --target all
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = ROOT / "src" / "gga_agent"
KERNELS = ROOT / "kernels"

DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"

PKG_MODULES = [
    "__init__.py",
    "protocol_dsl.py",
    "perception.py",
    "controller.py",
    "start_step.py",
    "backend.py",
    "agent.py",
    "sglang_launcher.py",
]


def _md_cell(text: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code_cell(code: str) -> dict[str, Any]:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)}


def _make_notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _bundle_pkg_cell() -> str:
    payload = {}
    for name in PKG_MODULES:
        raw = (SRC_PKG / name).read_bytes()
        payload[name] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    blob = json.dumps(payload, sort_keys=True)
    return f"""# Unpack modular gga_agent package into /kaggle/working/gga_agent/
import base64, json, sys, zlib
from pathlib import Path

_PKG_DIR = Path('/kaggle/working/gga_agent')
_PKG_DIR.mkdir(parents=True, exist_ok=True)
_PAYLOAD = json.loads({blob!r})
for _name, _b64 in _PAYLOAD.items():
    (_PKG_DIR / _name).write_bytes(zlib.decompress(base64.b64decode(_b64)))
if '/kaggle/working' not in sys.path:
    sys.path.insert(0, '/kaggle/working')
print('Unpacked gga_agent modules:', sorted(_PAYLOAD.keys()), flush=True)
"""


def _server_cell_qwen4() -> str:
    return """# 2. Launch Qwen4-35B-A3B-FP8 (35B MoE, 3B active, FP8 + MTP) via SGLang in background
import shlex, subprocess, threading, time
from pathlib import Path
from gga_agent.sglang_launcher import precache, prepare_qwen4, server_healthy
from gga_agent.backend import BackendManager, SGLangBackend

LOG = str(WORKING_DIR / 'serve.log')
FLASH_PROC = None
FLASH_ARGS = FLASH_ENV = None

SGLANG_BUNDLE_DIR = _find_dir('/kaggle/input/datasets/huikang/sglang-qwen4-cu130', '*sglang-qwen4*/**/MANIFEST.json')
CUDA_BUNDLE_DIR = _find_dir('/kaggle/input/datasets/huikang/cuda-13-0-nvcc', '*cuda-13-0*/**/cuda.tar.000')
QWEN4_MODEL_DIR = _find_dir('/kaggle/input/models/huikang/qwen4-35b-a3b-fp8/transformers/default/2', '*qwen4-35b*/**/model.safetensors.index.json')
print(f'qwen4_model={QWEN4_MODEL_DIR}\\nsglang_bundle={SGLANG_BUNDLE_DIR}\\ncuda_bundle={CUDA_BUNDLE_DIR}', flush=True)
if not (SGLANG_BUNDLE_DIR and CUDA_BUNDLE_DIR and QWEN4_MODEL_DIR):
    raise RuntimeError('Missing huikang/qwen4-35b-a3b-fp8, huikang/sglang-qwen4-cu130, or huikang/cuda-13-0-nvcc')


def launch_flash():
    global FLASH_PROC
    with open(LOG, 'ab', buffering=0) as logf:
        FLASH_PROC = subprocess.Popen(
            FLASH_ARGS, env=FLASH_ENV, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True
        )
    print(f'Qwen4 SGLang pid {FLASH_PROC.pid} -> {LOG} (at +{time.time() - NOTEBOOK_START_TIME:.0f}s)', flush=True)
    return FLASH_PROC


if not (RERUN or FULL_COMMIT):
    print('Fast commit run: skipping Qwen4 SGLang launch (runs automatically during competition rerun).', flush=True)
elif server_healthy(FLASH_URL):
    print('Qwen4 SGLang server already running; reusing it.', flush=True)
else:
    threading.Thread(target=precache, args=(str(QWEN4_MODEL_DIR),), kwargs={'threads': 8}, daemon=True).start()
    FLASH_ARGS, FLASH_ENV = prepare_qwen4(
        QWEN4_MODEL_DIR, SGLANG_BUNDLE_DIR, CUDA_BUNDLE_DIR,
        port=SERVED_MODEL_PORT, served_name=SERVED_MODEL_NAME,
    )
    print('\\n' + shlex.join(FLASH_ARGS) + '\\n', flush=True)
    launch_flash()

MANAGER = BackendManager(
    url=FLASH_URL,
    model=SERVED_MODEL_NAME,
    health_fn=lambda timeout=1.5: server_healthy(FLASH_URL, timeout=timeout),
    relaunch_fn=launch_flash if FLASH_ARGS is not None else None,
    get_proc_fn=lambda: FLASH_PROC,
    start_time=NOTEBOOK_START_TIME,
)
COACH_CLIENT = SGLangBackend(FLASH_URL, SERVED_MODEL_NAME)
"""


def _setup_cell(full_commit: bool, use_sample_solvers: bool, install_practice_pack: bool = False, model_kind: str = "flashnext") -> str:
    practice_snippet = """
import glob as _glob
_pack = _glob.glob('/kaggle/input/**/gga_practice/install.py', recursive=True)[0].rsplit('/gga_practice/', 1)[0]
sys.path.insert(0, _pack)
from gga_practice import install as _install_practice
harness = _install_practice(as_hidden=True, include_samples=False)
print('Installed gga_practice twin at:', harness, flush=True)
""" if install_practice_pack else ""
    return f"""# 1. Config, input discovery, and GGA Chromium/Playwright kit setup
import os, sys, time, random, subprocess, warnings
from pathlib import Path

NOTEBOOK_START_TIME = time.time()
os.environ.setdefault('PYTHONHASHSEED', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

RERUN = os.getenv('KAGGLE_IS_COMPETITION_RERUN', '').strip().lower() in {{'1', 'true'}}
FULL_COMMIT = {full_commit!r}
USE_SAMPLE_SOLVERS = {use_sample_solvers!r}
SERVE_AT_S = 13.0 * 60   # hard limit is 15 min
WORKING_DIR = Path('/kaggle/working')
WORKING_DIR.mkdir(parents=True, exist_ok=True)

ROOT = Path('/kaggle/input')


def _find_dir(preferred, *patterns):
    if preferred and Path(preferred).is_dir():
        return Path(preferred)
    for pat in patterns:
        hits = sorted({{p.parent for p in ROOT.rglob(pat)}})
        if hits:
            return hits[0]
    return None


MODEL_KIND = {model_kind!r}
WHEELHOUSE_DIR = _find_dir('/kaggle/input/datasets/dfranzen/pennyroyal-v253')
if WHEELHOUSE_DIR is None:
    WHEELHOUSE_DIR = next((p for p in sorted(ROOT.glob('**/*pennyroyal*')) if p.is_dir() and any(p.rglob('requirements.lock'))), None)
FLASH_MODEL_DIR = _find_dir(
    '/kaggle/input/models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1',
    '*flash-next-w4a16*/**/model.safetensors.index.json',
)
FLASH_DRAFT_DIR = _find_dir(
    '/kaggle/input/models/dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1',
    '*flash-next-drafter*/**/model.safetensors.index.json',
)
SERVED_MODEL_NAME = 'flashnext' if MODEL_KIND == 'flashnext' else 'qwen4'
SERVED_MODEL_PORT = 8001
FLASH_URL = f'http://127.0.0.1:{{SERVED_MODEL_PORT}}'

harness = next(ROOT.rglob('gga/protocol.py')).parents[1]
kit = next(ROOT.rglob('kit/wheels')).parent
prebuilt = next((p for p in ROOT.rglob('sgl-intel-prebuilt.tar*') if p.is_file()), None)
print(f'RERUN={{RERUN}} FULL_COMMIT={{FULL_COMMIT}} USE_SAMPLE_SOLVERS={{USE_SAMPLE_SOLVERS}} MODEL_KIND={{MODEL_KIND}}', flush=True)
if MODEL_KIND == 'flashnext':
    print(f'wheelhouse={{WHEELHOUSE_DIR}}\\nflash={{FLASH_MODEL_DIR}}\\ndraft={{FLASH_DRAFT_DIR}}\\nprebuilt={{prebuilt}}', flush=True)
    if not (WHEELHOUSE_DIR and FLASH_MODEL_DIR):
        raise RuntimeError('Missing dfranzen/pennyroyal-v253 or dfranzen/intel-qwen3.8-flash-next-w4a16-autoround')

chromium = subprocess.Popen(
    f'cp -r {{kit}}/browsers /tmp && chmod -R +x /tmp/browsers && dpkg -i {{kit}}/debs/*.deb > /dev/null 2>&1',
    shell=True,
)
subprocess.run(f'pip install -q --no-index --find-links {{kit}}/wheels playwright', shell=True, check=True)
subprocess.Popen(['Xvfb', ':99', '-screen', '0', '1920x1080x24'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
{practice_snippet}
sys.path.insert(0, str(harness))
os.environ.update(GGA_ROOT=str(harness), GGA_SEED='0', DISPLAY=':99', PLAYWRIGHT_BROWSERS_PATH='/tmp/browsers')

import numpy as np
random.seed(0)
np.random.seed(0)
warnings.filterwarnings('ignore')
print(f'common setup done at +{{time.time() - NOTEBOOK_START_TIME:.1f}}s', flush=True)
"""


def _server_cell() -> str:
    return """# 2. Launch Qwen3.8-Flash-Next (W4A16 AutoRound + MTP drafter) via Pennyroyal SGLang in background
import shlex, subprocess, threading, time
from pathlib import Path
from gga_agent.sglang_launcher import find_python312, precache, prepare_flashnext, server_healthy
from gga_agent.backend import BackendManager, SGLangBackend

LOG = str(WORKING_DIR / 'serve.log')
FLASH_PROC = None
FLASH_ARGS = FLASH_ENV = None

# Always verify Python 3.12 availability even in fast commit runs
print('Python 3.12 check:', find_python312(), flush=True)


def launch_flash():
    global FLASH_PROC
    with open(LOG, 'ab', buffering=0) as logf:
        FLASH_PROC = subprocess.Popen(
            FLASH_ARGS, env=FLASH_ENV, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True
        )
    print(f'SGLang pid {FLASH_PROC.pid} -> {LOG} (at +{time.time() - NOTEBOOK_START_TIME:.0f}s)', flush=True)
    return FLASH_PROC


if not (RERUN or FULL_COMMIT):
    print('Fast commit run: skipping SGLang launch (runs automatically during competition rerun).', flush=True)
elif server_healthy(FLASH_URL):
    print('SGLang server already running; reusing it.', flush=True)
else:
    precache(str(WHEELHOUSE_DIR), threads=8)
    FLASH_ARGS, FLASH_ENV = prepare_flashnext(
        FLASH_MODEL_DIR, FLASH_DRAFT_DIR, WHEELHOUSE_DIR,
        port=SERVED_MODEL_PORT, served_name=SERVED_MODEL_NAME,
    )
    threading.Thread(
        target=precache,
        args=(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or '')),
        kwargs={'threads': 8},
        daemon=True,
    ).start()
    print('\\n' + shlex.join(FLASH_ARGS) + '\\n', flush=True)
    launch_flash()

MANAGER = BackendManager(
    url=FLASH_URL,
    model=SERVED_MODEL_NAME,
    health_fn=lambda timeout=1.5: server_healthy(FLASH_URL, timeout=timeout),
    relaunch_fn=launch_flash if FLASH_ARGS is not None else None,
    get_proc_fn=lambda: FLASH_PROC,
    start_time=NOTEBOOK_START_TIME,
)
COACH_CLIENT = SGLangBackend(FLASH_URL, SERVED_MODEL_NAME)
"""


def _agent_and_router_cell() -> str:
    return """# 3. Assemble GeneralistAgent + StartStepWrapper + optional public sample-game solvers
import json, os, shutil, sys
from pathlib import Path
from gga_agent.agent import GeneralistAgent
from gga_agent.start_step import StartStepWrapper

class CoreGeneralistAgent(StartStepWrapper):
    def __init__(self):
        super().__init__(GeneralistAgent(MANAGER, coach_client=COACH_CLIENT, use_two_frame_actor=True))


Agent = CoreGeneralistAgent

if USE_SAMPLE_SOLVERS:
    SOLVERS_SRC = next(
        (p.parent for p in sorted(Path('/kaggle/input').rglob('MANIFEST.json'))
         if (p.parent / 'dispatch.py').is_file() and (p.parent / 'scripted_agent.py').is_file()),
        None,
    )
    if SOLVERS_SRC is not None:
        manifest = json.loads((SOLVERS_SRC / 'MANIFEST.json').read_text())
        os.makedirs('/kaggle/working/solvers', exist_ok=True)
        for name in manifest['files']:
            dst = '/kaggle/working/' + (name if name == 'scripted_agent.py' else 'solvers/' + name)
            shutil.copy(SOLVERS_SRC / name, dst)
        if '/kaggle/working' not in sys.path:
            sys.path.insert(0, '/kaggle/working')
        from solvers.dispatch import Agent as Dispatch

        class RoutedAgent(Dispatch):
            def __init__(self):
                super().__init__(fallback=CoreGeneralistAgent())

        Agent = RoutedAgent
        print(f'Sample-game router enabled from {SOLVERS_SRC} ({len(manifest["files"])} files)', flush=True)
    else:
        print('Warning: huikang/gga-scripted-solvers not found; using CoreGeneralistAgent for all games.', flush=True)
"""


def _selftest_cell() -> str:
    return """# 4. Fast in-notebook self-test (validates imports, DSL, enhanced controller sandbox, and Agent.step)
import io
from PIL import Image
from gga.protocol import Action, Observation, tools as harness_tools
from gga_agent.backend import MockBackend
from gga_agent.agent import GeneralistAgent
from gga_agent.controller import ctl_compile, ctl_source

_img = Image.new('RGB', (640, 400), (25, 30, 40))
_buf = io.BytesIO()
_img.save(_buf, format='JPEG')
_obs = Observation(
    image=_buf.getvalue(),
    elapsed_s=0.2,
    info={'description': 'Test game', 'controls': 'Arrows and mouse', 'width': 640, 'height': 400, 'remaining_s': 599.8},
    last_action={},
)
_tools = harness_tools(640, 400)
_mock_agent = GeneralistAgent(MockBackend())
_act = _mock_agent.step(_obs, _tools)
assert isinstance(_act, Action), f'Expected Action, got {_act!r}'
_src = ctl_source("```python\\ndef control(s):\\n    _ = s.grid(4, 4); _ = s.hsv_find(0, 30); return 'hold ArrowRight'\\n```")
_fn, _err = ctl_compile(_src)
assert _fn is not None and not _err, f'Controller compile failed: {_err}'
print('Self-test PASSED:', _act, flush=True)
"""


def _submit_cell() -> str:
    return """# 5. Serve via GGAInferenceServer
from pathlib import Path
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer

if chromium.wait():
    print('warning: Chromium setup exited non-zero', flush=True)
if RERUN or FULL_COMMIT:
    MANAGER.wait_until(SERVE_AT_S)
print(f'Serving at +{time.time() - NOTEBOOK_START_TIME:.0f}s, model={MANAGER.state}', flush=True)
Path('/kaggle/working/agent.py').write_text('from __main__ import Agent\\n')
GGAInferenceServer().run()
"""


def _bench_eval_cell() -> str:
    return """# 5. Unseen-game scorable CV benchmark via teddybrown414/gga-practice-pack
import json, statistics, time
from pathlib import Path

if chromium.wait():
    print('warning: Chromium setup exited non-zero', flush=True)
MANAGER.wait_until(SERVE_AT_S)
assert MANAGER.state == 'ready', f'Model server not ready: {MANAGER.state}'

from gga.game import Game
from gga.protocol import EpisodeEnded

BENCH_GAMES = ['radius_raid', 'g2048', 'space_huggers', 'canvas_cruiser', 'elematter', 'klondike']
MINUTES_PER_GAME = 2.5

agent = CoreGeneralistAgent()
results = []
for gid in BENCH_GAMES:
    t0 = time.time()
    print(f'\\n=== [{gid}] starting ({MINUTES_PER_GAME} min) ===', flush=True)
    game = Game(gid)
    steps = 0
    try:
        game.initialize({'minutes': MINUTES_PER_GAME})
        tlist = game.tools()
        while not game.is_terminal():
            obs = game.get_observation()
            if (obs.info or {}).get('remaining_s', 1.0) <= 0.0:
                break
            act = agent.step(obs, tlist)
            game.handle_tool(act.tool, act.params)
            steps += 1
    except EpisodeEnded:
        pass
    except Exception as e:
        print(f'[{gid}] exception: {e!r}', flush=True)
    finally:
        game.stop()
    raw = getattr(game, 'best_value', None)
    norm = game.get_score()
    wall = time.time() - t0
    ctl_ev = list(getattr(agent.inner, 'ctl_events', []))
    row = {'game': gid, 'raw': raw, 'norm': norm, 'steps': steps, 'wall_s': round(wall, 1), 'ctl_events': len(ctl_ev)}
    results.append(row)
    print(f'[{gid}] DONE raw={raw} norm={norm} steps={steps} wall={wall:.1f}s ctl_events={len(ctl_ev)}', flush=True)

mean_norm = statistics.fmean(float(r['norm'] or 0.0) for r in results)
print('\\n=== BENCH SUMMARY ===', flush=True)
for r in results:
    print(f"  {r['game']:18s} raw={str(r['raw']):>10s} norm={float(r['norm'] or 0.0):.4f} steps={r['steps']:4d} ctl={r['ctl_events']}", flush=True)
print(f'MEAN_NORM = {mean_norm:.4f}', flush=True)
Path('/kaggle/working/bench_results.json').write_text(json.dumps({'mean_norm': mean_norm, 'results': results}, indent=2))
"""


def _model_sources_for(model_kind: str) -> tuple[list[str], list[str], list[str]]:
    if model_kind == "qwen4":
        return (
            ["huikang/cuda-13-0-nvcc", "huikang/sglang-qwen4-cu130"],
            [],
            ["huikang/qwen4-35b-a3b-fp8/Transformers/default/2"],
        )
    return (
        ["dfranzen/pennyroyal-v253", "carsonrodrigues/py312-portable"],
        ["ozertuu/gga-sglang-cache-builder"],
        [
            "dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1",
            "dfranzen/albucino-qwen3-8-flash-next-drafter/Transformers/default/1",
        ],
    )


def build_submit(model_kind: str = "flashnext") -> Path:
    out_dir = KERNELS / "submit"
    out_dir.mkdir(parents=True, exist_ok=True)
    srv_cell = _server_cell_qwen4() if model_kind == "qwen4" else _server_cell()
    nb = _make_notebook([
        _md_cell(f"# GGA Submit ({model_kind}) — Dual-System Fast 2-Frame Actor + Stateful Thinking Coach + Enhanced 5 Hz Controllers"),
        _code_cell(_setup_cell(full_commit=False, use_sample_solvers=True, model_kind=model_kind)),
        _code_cell(_bundle_pkg_cell()),
        _code_cell(srv_cell),
        _code_cell(_agent_and_router_cell()),
        _code_cell(_selftest_cell()),
        _code_cell(_submit_cell()),
    ])
    nb_path = out_dir / "gga_submit.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1))
    ds, ks, ms = _model_sources_for(model_kind)
    meta = {
        "id": "vienas/gga-submit",
        "title": "GGA Submit",
        "code_file": "gga_submit.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": ds + ["huikang/gga-scripted-solvers"],
        "kernel_sources": ks,
        "competition_sources": ["generalist-gaming-agent"],
        "model_sources": ms,
        "docker_image": DOCKER_IMAGE,
        "machine_shape": "NvidiaRtxPro6000",
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built submit kernel ({model_kind}) -> {nb_path} ({nb_path.stat().st_size:,} bytes)")
    return nb_path


def build_bench(model_kind: str = "flashnext") -> Path:
    out_dir = KERNELS / ("bench_qwen4" if model_kind == "qwen4" else "bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    srv_cell = _server_cell_qwen4() if model_kind == "qwen4" else _server_cell()
    slug = "vienas/gga-bench-qwen4" if model_kind == "qwen4" else "vienas/gga-bench"
    title = "GGA Bench Qwen4" if model_kind == "qwen4" else "GGA Bench"
    nb = _make_notebook([
        _md_cell(f"# GGA Unseen-Game CV Benchmark ({model_kind}, teddybrown414/gga-practice-pack, pure generalist)"),
        _code_cell(_setup_cell(full_commit=True, use_sample_solvers=False, install_practice_pack=True, model_kind=model_kind)),
        _code_cell(_bundle_pkg_cell()),
        _code_cell(srv_cell),
        _code_cell(_agent_and_router_cell()),
        _code_cell(_selftest_cell()),
        _code_cell(_bench_eval_cell()),
    ])
    nb_path = out_dir / "gga_bench.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1))
    ds, ks, ms = _model_sources_for(model_kind)
    meta = {
        "id": slug,
        "title": title,
        "code_file": "gga_bench.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": ds + ["teddybrown414/gga-practice-pack"],
        "kernel_sources": ks,
        "competition_sources": ["generalist-gaming-agent"],
        "model_sources": ms,
        "docker_image": DOCKER_IMAGE,
        "machine_shape": "NvidiaRtxPro6000",
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built bench kernel ({model_kind}) -> {nb_path} ({nb_path.stat().st_size:,} bytes)")
    return nb_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", choices=("submit", "bench", "all"), default="all")
    ap.add_argument("--model", choices=("flashnext", "qwen4"), default="flashnext")
    args = ap.parse_args()
    if args.target in ("submit", "all"):
        build_submit(args.model)
    if args.target in ("bench", "all"):
        build_bench(args.model)


if __name__ == "__main__":
    main()
