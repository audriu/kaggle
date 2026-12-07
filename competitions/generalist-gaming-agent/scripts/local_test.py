#!/usr/bin/env python3
"""Local deterministic unit tests + live headless Chromium smoke tests for gga_agent.

Usage:
  python scripts/local_test.py --unit
  python scripts/local_test.py --smoke --game off_line --seconds 8
"""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
COMP_DATA = ROOT / "data" / "competition"
SRC = ROOT / "src"

sys.path.insert(0, str(COMP_DATA))
sys.path.insert(0, str(SRC))

from gga.protocol import Action, Observation, tools as harness_tools  # noqa: E402
from gga_agent.agent import GeneralistAgent  # noqa: E402
from gga_agent.backend import MockBackend  # noqa: E402
from gga_agent.controller import (  # noqa: E402
    Controller,
    CtlState,
    CtlTracker,
    ctl_compile,
    ctl_palette,
    ctl_source,
    ctl_trial,
    ctl_view,
)
from gga_agent.perception import (  # noqa: E402
    CropTracker,
    ScreenCycleDetector,
    change_bbox_grid,
    make_diff_image,
    screen_key,
    small_gray,
)
from gga_agent.protocol_dsl import Compiler, ToolTable, fmt_program, norm_key, parse_program  # noqa: E402
from gga_agent.start_step import StartStepWrapper, derive_start_candidates  # noqa: E402


def _make_jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_scene(w: int = 640, h: int = 400, bg=(20, 20, 30), rects=()) -> Image.Image:
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    for (x0, y0, x1, y1, col) in rects:
        d.rectangle([x0, y0, x1, y1], fill=col)
    return im


def test_protocol_dsl() -> None:
    assert norm_key("spacebar") == "Space"
    assert norm_key("up") == "ArrowUp"
    assert norm_key("KeyW") == "w"
    assert norm_key("A") == "a"

    ops = parse_program("hold d+Mouse 610 340 500; click 850 200; tap ArrowUp 3")
    assert len(ops) == 3
    assert ops[0]["op"] == "hold" and ops[0]["keys"] == ["d"] and ops[0]["buttons"] == ["left"]
    assert ops[1]["op"] == "click" and ops[1]["xy"] == (850, 200)
    assert ops[2]["op"] == "tap" and ops[2]["key"] == "ArrowUp" and ops[2]["n"] == 3
    assert "hold d+Mouse 610 340 500" in fmt_program(ops)

    # Single scroll should compile to native scroll action
    tt = ToolTable(harness_tools(1600, 1000))
    comp = Compiler(1600, 1000, tt, None)
    act_scroll = comp.compile(parse_program("scroll 500 500 300"), use_sequence=True)
    assert act_scroll.tool == "scroll" and (act_scroll.params.get("dy") == 300 or act_scroll.params.get("delta_y") == 300)

    # Multi-op with scroll should NOT drop other ops
    act_multi = comp.compile(parse_program("click 500 500; scroll 500 500 300"), use_sequence=True)
    assert act_multi.tool == "sequence" and len(act_multi.params["steps"]) >= 4

    # Uppercase typing holds Shift
    act_type = comp.compile(parse_program("type Ab"), use_sequence=True)
    assert act_type.tool == "sequence"
    assert any("Shift" in s["keys"] and "a" in s["keys"] for s in act_type.params["steps"])
    print("  [PASS] protocol_dsl")


def test_perception() -> None:
    # Letterboxed game inside dark border
    im1 = _make_scene(800, 600, bg=(10, 10, 10), rects=[(200, 100, 600, 500, (50, 120, 200))])
    ct = CropTracker()
    ct.update(im1, 800, 600)
    assert ct.box is not None and ct.box[0] > 100 and ct.box[2] < 700
    view = ct.view(im1)
    assert max(view.size) >= 448

    # Change bbox localization
    im2 = _make_scene(800, 600, bg=(10, 10, 10), rects=[(200, 100, 600, 500, (50, 120, 200)), (500, 350, 560, 420, (250, 40, 40))])
    bb = change_bbox_grid(small_gray(im1), small_gray(im2))
    assert bb is not None and bb[0] > 500 and bb[1] > 450

    diff = make_diff_image(im1, im2)
    assert diff is not None

    # Multi-state screen cycle detector (period 2)
    cyc = ScreenCycleDetector()
    for _ in range(2):
        cyc.push("aaa", "click 100 100")
        cyc.push("bbb", "click 200 200")
    assert cyc.cycle_period() == 2
    print("  [PASS] perception")


def test_controller_enhanced() -> None:
    # Build 4 frames where a red projectile moves right toward a white player at (700, 500)
    tracker = CtlTracker()
    samples = []
    for step, rx in enumerate((120, 180, 240, 300)):
        im = _make_scene(
            500, 500, bg=(15, 15, 25),
            rects=[
                (0, 0, 500, 35, (220, 30, 30)),       # red HUD bar at top (y < 70 on 0-999)
                (rx, 240, rx + 24, 264, (230, 35, 35)),  # moving red projectile heading right
                (340, 240, 364, 264, (240, 240, 240)),   # white player at ~700, 500
            ],
        )
        v = ctl_view(im)
        t = step * 0.2
        tracker.update(v, t, cmd=None, scene_change=False)
        samples.append((t, v))

    state = CtlState(samples[-1][1], samples[-2][1], {}, 0.6, 3, "", tracker=tracker)

    # 1. ROI box excludes top HUD bar
    all_red = state.find((230, 35, 35), tol=40)
    play_red = state.find((230, 35, 35), tol=40, box=(0, 100, 999, 999))
    assert len(all_red) >= 2 and len(play_red) == 1

    # 2. HSV find finds red in play area
    hsv_red = state.hsv_find(345, 15, s_min=100, v_min=100, box=(0, 100, 999, 999))
    assert len(hsv_red) == 1

    # 3. Velocity attached + threats() detects approaching projectile
    assert play_red[0].vx > 200.0
    threats = state.threats(700, 500, radius=300, horizon=0.8)
    assert len(threats) >= 1 and threats[0].vx > 200.0

    # 4. grid() and box_rgb() work cleanly
    grid = state.grid(4, 4)
    assert len(grid) == 4 and len(grid[0]) == 4
    hud_rgb = state.box_rgb(0, 0, 999, 50)
    assert hud_rgb[0] > 180 and hud_rgb[1] < 80

    # 5. Compile & dry-run a controller using the new API
    reply = """CODE:
```python
def control(s):
    p = s.nearest(s.find((240, 240, 240), box=(0, 100, 999, 999)), 500, 500)
    if not p:
        return 'wait 100'
    th = s.threats(p.x, p.y, radius=300, horizon=0.8)
    if th:
        ax, ay = s.lead(th[0], 0.2)
        return f'hold ArrowUp+Mouse {ax} {ay}'
    return 'hold ArrowRight'
```
"""
    src = ctl_source(reply.split("CODE:", 1)[1])
    fn, err = ctl_compile(src)
    assert fn is not None and not err, f"compile failed: {err}"
    terr = ctl_trial(fn, src, samples[-3:], tracker)
    assert not terr, f"trial failed: {terr}"
    ctl = Controller(fn, src, 0.6)
    cmd, fail = ctl.call(samples[-1][1], samples[-2][1], 0.6, tracker)
    assert not fail and cmd.startswith("hold ArrowUp+Mouse"), f"unexpected cmd: {cmd}, {fail}"
    pal = ctl_palette(samples[-1][1], samples[-2][1], tracker=tracker)
    assert "tracked velocities:" in pal
    print("  [PASS] controller_enhanced")


def test_agent_upgrades() -> None:
    tools = harness_tools(640, 400)
    im_a = _make_scene(640, 400, bg=(20, 20, 30), rects=[(100, 100, 160, 160, (250, 250, 250))])
    im_b = _make_scene(640, 400, bg=(20, 20, 30), rects=[(180, 100, 240, 160, (250, 250, 250))])

    # Test 1: Keyboard turn-based mode works (not restricted to mouse!) + REFLECT persistence + plateau
    turn_plan = (
        "SCREEN: turn-based dungeon floor 1\n"
        "SCORE: 15\n"
        "LEARNED: arrows step 1 tile\n"
        "REFLECT: bumped wall twice wasting battery -> check open floor first\n"
        "PLAN: step right toward flower\n"
        "MODE: turns\n"
        "ACT: tap ArrowRight 2\n"
        "CODE: none"
    )
    mock = MockBackend(act_reply="tap ArrowRight", plan_reply=turn_plan)
    agent = GeneralistAgent(mock, use_two_frame_actor=True)

    obs0 = Observation(
        image=_make_jpeg(im_a), elapsed_s=0.2,
        info={"description": "Turn-based dungeon", "controls": "Arrow keys to move", "width": 640, "height": 400, "remaining_s": 599.8},
        last_action={},
    )
    act0 = agent.step(obs0, tools)
    assert isinstance(act0, Action)
    # Wait for background mock coach thread to complete
    for _ in range(20):
        if agent.pending_plan is None or agent.pending_plan[0].done():
            break
        time.sleep(0.01)

    obs1 = Observation(
        image=_make_jpeg(im_a), elapsed_s=0.6,
        info={"description": "Turn-based dungeon", "controls": "Arrow keys to move", "width": 640, "height": 400, "remaining_s": 599.4},
        last_action={"tool": act0.tool, "ok": True},
    )
    act1 = agent.step(obs1, tools)
    assert agent.turn_hold is True, "Keyboard turns mode should activate for turn-based dungeon"
    assert agent.mode == "turn"
    assert len(agent.reflections) == 1 and "battery" in agent.reflections[0]
    assert agent.best_score_num == 15.0

    # Test 2: Guarded Coach ACT in live mode + 2-frame actor
    live_plan = (
        "SCREEN: upgrade menu\n"
        "SCORE: 100\n"
        "LEARNED: click button upgrades income\n"
        "REFLECT: none\n"
        "PLAN: click upgrade at 300 400\n"
        "MODE: live\n"
        "ACT: click 300 400\n"
        "CODE: none"
    )
    mock2 = MockBackend(act_reply="hold ArrowRight 300", plan_reply=live_plan)
    agent2 = GeneralistAgent(mock2, use_two_frame_actor=True)
    obs_l0 = Observation(
        image=_make_jpeg(im_a), elapsed_s=0.2,
        info={"description": "Action shooter", "controls": "WASD + mouse", "width": 640, "height": 400, "remaining_s": 599.8},
        last_action={},
    )
    agent2.step(obs_l0, tools)
    for _ in range(20):
        if agent2.pending_plan is None or agent2.pending_plan[0].done():
            break
        time.sleep(0.01)
    # Screen still matches request -> guarded coach-act should execute click 300 400!
    obs_l1 = Observation(
        image=_make_jpeg(im_a), elapsed_s=2.0,
        info={"description": "Action shooter", "controls": "WASD + mouse", "width": 640, "height": 400, "remaining_s": 598.0},
        last_action={"tool": "sequence", "ok": True},
    )
    act_l1 = agent2.step(obs_l1, tools)
    assert agent2.mode == "coach-act" and act_l1.tool == "click", f"expected coach-act click, got {agent2.mode} {act_l1}"

    # Next step with changed frame -> 2-frame actor runs
    obs_l2 = Observation(
        image=_make_jpeg(im_b), elapsed_s=2.5,
        info={"description": "Action shooter", "controls": "WASD + mouse", "width": 640, "height": 400, "remaining_s": 597.5},
        last_action={"tool": "click", "ok": True},
    )
    agent2.step(obs_l2, tools)
    assert mock2.act_calls >= 2

    # StartStepWrapper smoke
    assert "tap Space" in derive_start_candidates("Press Space to start")
    wrapper = StartStepWrapper(GeneralistAgent(MockBackend()))
    a_start = wrapper.step(obs_l0, tools)
    assert isinstance(a_start, Action)
    print("  [PASS] agent_upgrades")


def run_smoke(game: str, seconds: float) -> None:
    print(f"Running headless Chromium smoke test on {game} for {seconds}s ...", flush=True)
    with tempfile.NamedTemporaryFile("w", suffix="_mock_agent.py", delete=False) as tf:
        tf.write(
            f"import sys\n"
            f"sys.path.insert(0, {str(SRC)!r})\n"
            f"from gga_agent.agent import GeneralistAgent\n"
            f"from gga_agent.backend import MockBackend\n"
            f"from gga_agent.start_step import StartStepWrapper\n"
            f"class Agent(StartStepWrapper):\n"
            f"    def __init__(self):\n"
            f"        super().__init__(GeneralistAgent(MockBackend(act_reply='hold ArrowRight 300')))\n"
        )
        agent_file = Path(tf.name)
    out_dir = ROOT / "runs" / f"local_smoke_{game}"
    env = dict(os.environ, GGA_HEADLESS="1", PLAYWRIGHT_BROWSERS_PATH=str(COMP_DATA / "kit" / "browsers"))
    try:
        subprocess.run(
            [
                sys.executable, "-m", "gga.runner",
                "--game", game,
                "--agent", str(agent_file),
                "--minutes", str(round(seconds / 60.0, 4)),
                "--out", str(out_dir),
            ],
            cwd=str(COMP_DATA),
            env=env,
            check=True,
        )
        ep = (out_dir / game / "episode.json").read_text()
        print("Episode summary:", ep[:500])
    finally:
        agent_file.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unit", action="store_true", help="run deterministic unit tests")
    ap.add_argument("--smoke", action="store_true", help="run headless Chromium smoke test")
    ap.add_argument("--game", default="off_line", help="sample game id for --smoke")
    ap.add_argument("--seconds", type=float, default=8.0, help="duration for --smoke")
    args = ap.parse_args()
    if not args.unit and not args.smoke:
        args.unit = True
    if args.unit:
        print("Running gga_agent unit tests ...")
        test_protocol_dsl()
        test_perception()
        test_controller_enhanced()
        test_agent_upgrades()
        print("All unit tests PASSED.")
    if args.smoke:
        run_smoke(args.game, args.seconds)


if __name__ == "__main__":
    main()
