"""Generalist Gaming Agent: Dual-system Fast 2-Frame Actor + Stateful Thinking Coach + 5 Hz Controllers.

Key architectural upgrades over the baseline public stack:
  1. Zero artificial sleep padding (ACT_SECONDS = 0.0) to minimize grid-point latency.
  2. 2-Frame Actor input (512px previous frame + 1024px current frame) for immediate velocity & effect sight.
  3. Spatial change-region localization in the input/effect log (x0..x1, y0..y1 on 0-999 grid).
  4. Keyboard + Mouse MODE: turns gated by real stillness (exits automatically if game moves autonomously).
  5. Guarded Coach ACT execution in live mode (freshness + MAD match, or stall/menu/cycle escape).
  6. Persistent REFLECT failure memory (survives conversation trims, shared with both Coach and Actor).
  7. Score Plateau Detector (parses numeric SCORE trends; triggers tactical pivot after >=45s stall).
  8. Multi-state ScreenCycleDetector (catches 2-to-4-screen oscillating UI/movement loops).
  9. Upgraded 5 Hz Controller sandbox (ROI box=, HSV, grid(), blob.vx/vy, threats(), flash resilience).
"""
from __future__ import annotations

import io
import json
import re
import time
from collections import deque
from typing import Any

import numpy as np
from PIL import Image

from gga.protocol import Action

from .backend import COACH_STATS, CONVO_KEEP_PAIRS, CONVO_TRIM_AT, BackgroundCoach, CoachConvo
from .controller import (
    CTL_COACH_DOC,
    CTL_MAX_ERR,
    CTL_MAX_S,
    CTL_PLAN_EVERY_S,
    CTL_RESEND_S,
    CTL_STILL,
    Controller,
    CtlTracker,
    ctl_compile,
    ctl_palette,
    ctl_source,
    ctl_still,
    ctl_trial,
    ctl_view,
)
from .perception import (
    CropTracker,
    ScreenCycleDetector,
    change_bbox_grid,
    jpeg_of,
    make_diff_image,
    make_thumb,
    screen_key,
    small_gray,
)
from .protocol_dsl import COMMANDS_DOC, Compiler, ToolTable, as_dict, clamp, fmt_program, parse_program
from .start_step import coach_reads_menu

FROZEN_EPS = 0.004
BIG_CHANGE = 0.22
UNSTICK_AFTER = 6
COMMIT_MAX_S = 1.5
COACH_STALE_S = 75.0
COACH_ACT_MAX_AGE_S = 12.0
COACH_ACT_MAX_MAD = 0.010

TURN_SETTLE_S = 0.65
TURN_SETTLE_MAX_S = 2.5
TURN_QUIET_S = 2.5
TURN_LIVE_EPS = 0.008

JOURNAL_N = 8
JOURNAL_FIELD_MAX = 400
JOURNAL_MAX_CHARS = 4000
JOURNAL_NOTE_MAX = 450
REFLECT_MAX = 5
PLATEAU_S = 45.0

_MERGE_FAST_RE = re.compile(r"\b(2048|merge|sliding[- ]tile|tetris|clicker|idle|incremental)\b", re.I)
_SCORE_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")

UNSTICK = [
    "click 500 500", "tap Enter", "tap Space", "click 500 620", "click 500 760",
    "tap ArrowDown; tap Enter", "click 500 380", "hold ArrowRight 500; tap ArrowUp",
    "click 500 880", "click 320 500",
]

_TB_TIP = (
    "\nTURN-BASED / GRID GAMES: read the HUD first (battery, energy, moves, health, floor, score) "
    "and plan a clean route to the goal, exit, or pickup before moving. Never bump walls or repeat "
    "a no-op move. Prefer moves that reach new tiles, next floor, or increase score."
)

SYSTEM_ACT = f"""You are an expert video-game player controlling a real-time browser game from screenshots. The game keeps running while you think, so act decisively and keep inputs going. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDS_DOC}

How to play well:
- Follow the brief, controls, NOTES from your coach, and any REFLECT lessons from prior failures.
- When TWO screenshots are shown, the FIRST is your previous turn and the SECOND is NOW: compare them to judge velocity, aim, and whether your last input worked.
- If a title, menu, pause, level-complete or game-over screen appears, get straight back into play (click Play/Start/Retry/Continue/OK or press Enter/Space).
- Click precisely on the centre of visible buttons/targets using the faint magenta 0-999 grid (not part of the game).
- Never repeat inputs that produced no change or triggered a loop warning.{_TB_TIP}
Reply with ONE line of commands and nothing else."""

SYSTEM_PLAN = f"""You are an expert video-game player and coach for an unfamiliar real-time browser game. You receive recent screenshots (oldest first, NOW last, plus an optional CHANGES image), the game brief, your prior memory, and an input/effect log. Work out the rules, identify how to maximize score, and guide play. Doing nothing scores 0.

{COMMANDS_DOC}

Tactics by genre (score is the best value reached in 10 minutes; after game over restart immediately and beat it):
- Clicker / idle / incremental / tycoon: burst-click main resource (clicks), buy upgrades/producers/jobs as soon as affordable, explore all tabs/panels; never press reset/prestige/new game.
- Tower defence: place towers beside path bends/entry, upgrade strong towers, send next wave early when defences hold.
- Merge / slide puzzles (2048-like): play LIVE & fast with a corner strategy (alternate two directions, third when stuck, fourth only if forced); a 5 Hz controller cycling keys plays them fast.
- Platformer / runner: push toward goal (usually right/up), jump over gaps/hazards, collect pickups; consider a 5 Hz controller for obstacle timing.
- Shooter / arena / space / dodge: keep moving away from walls/corners, track threats, aim ahead of enemies, grab power-ups — write a 5 Hz controller using s.threats() and s.lead()!
- Racing / driving: hold accelerate and steer along road; in top-down racers Left/Right rotate the car heading.
- Puzzle / board / logic / turn-based dungeon: work out the exact rule, plan deliberate multi-step moves, never waste limited moves/battery bumping walls; restart unsolvable states.
- Card games (solitaire): move Aces/low cards to foundations, uncover face-down cards, build alternating colours, draw from stock when stuck.
- Sports / physics / golf: aim carefully and adjust angle/power based on the previous shot's outcome.
- Tutorials / modals: read on-screen text literally and perform the exact requested key/click.

MODE rules (who plays between your replies):
- live: game moves autonomously OR rapid continuous actions beat slow deliberation (shooters, action, racing, platformers, rhythm, clickers, tower defence waves, 2048/merge). Fast actor or 5 Hz controller plays continuously.
- turns: NOTHING changes until an input is made AND deliberate moves matter (puzzles, board/card games, turn-based dungeons/roguelikes, golf/aiming). Both mouse AND keyboard ACT lines are allowed in turns mode: ONLY your ACT executes once as written, then we wait for the board to settle and ask you again. Never pick turns for 2048/merge or live-moving games. When unsure, choose live.
{CTL_COACH_DOC}
This is one continuous conversation for the whole game: build on what you learned, correct wrong assumptions when screenshots contradict them, and whenever a death/game-over/reset occurs, write a concrete 1-line lesson in REFLECT.
{_TB_TIP}
Reply in exactly this format, one short line per field (CODE may span a ```python block):
SCREEN: what is on screen now
SCORE: current score/money/level/wave shown, or ?
LEARNED: rules & mechanics established so far and what your last inputs actually did
REFLECT: after any death/game-over/failed attempt/plateau, one cause + concrete change (else none)
PLAN: best concrete tactic for the next 30 seconds (exact targets, coordinates, keys, what to avoid)
MODE: live or turns
ACT: one line of commands to run now (used directly in turns mode, or guardedly when stalled/matching screen in live mode)
CODE: none, keep, or a ```python controller block"""


def _refusal(last: Any) -> str:
    if last is None:
        return ""
    d = last if isinstance(last, dict) else as_dict(last)
    if not d:
        s = str(last)
        return s[:160] if re.search(r"refus|invalid|error", s, re.I) else ""
    ok = d.get("ok", True)
    err = d.get("error") or d.get("reason") or ""
    if ok is False or err:
        return str(err or "refused")[:160]
    return ""


def _parse_numeric_score(text: str) -> float | None:
    if not text or text.strip() == "?":
        return None
    m = _SCORE_NUM_RE.search(text)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


class GeneralistAgent:
    """Core dual-system vision-language gaming agent."""

    def __init__(
        self,
        manager: Any,
        coach_client: Any | None = None,
        use_two_frame_actor: bool = True,
    ) -> None:
        self.manager = manager
        self.coach = BackgroundCoach(coach_client or manager)
        self.use_two_frame_actor = use_two_frame_actor
        self.last_elapsed = float("inf")
        self.desc: str | None = None
        self.game_epoch = 0
        self.table = ToolTable([])
        self._tools_id: int | None = None
        self._new_game()

    def T(self, key: str) -> Any:
        return self.manager.timing[key]

    def reset_game(self) -> None:
        self.last_elapsed = float("inf")
        self.desc = None
        self._new_game()

    def _new_game(self) -> None:
        self.game_epoch += 1
        print("coach stats so far:", COACH_STATS, flush=True)
        self.steps = 0
        self.notes = ""
        self.big_before: tuple[float, bytes, float] | None = None
        self.convo = CoachConvo()
        self.journal: list[tuple[float, dict[str, str]]] = []
        self.reflections: deque[str] = deque(maxlen=REFLECT_MAX)

        # Turn mode state
        self.turn_hold = False
        self.turn_ops: list[dict[str, Any]] | None = None
        self.turn_until: float | None = None
        self.turn_t = 0.0
        self.turn_live = 0.0
        self.turn_live_prev = 0.0
        self.turn_moves = 0
        self.turn_still = 0
        self.last_prog_s = 0.0

        # Background coach & guarded live ACT state
        self.plan_t: float | None = None
        self.plan_small: np.ndarray | None = None
        self.plan_box: tuple[int, int, int, int] | None = None
        self.pending_plan = None
        self.coach_reply_can_act = False
        self.pending_coach_act: tuple[list[dict[str, Any]], float, np.ndarray | None, tuple[int, int, int, int] | None] | None = None

        # Logs, frames, perception & stall/cycle detectors
        self.log: deque[dict[str, Any]] = deque(maxlen=10)
        self.frames: deque[tuple[float, bytes]] = deque(maxlen=48)
        self.prev_small: np.ndarray | None = None
        self.prev_actor_view: tuple[float, Image.Image, tuple[int, int, int, int] | None] | None = None
        self.frozen = 0
        self.scores: deque[tuple[float, str]] = deque(maxlen=8)
        self.best_score_num: float | None = None
        self.last_score_improve_t = 0.0
        self.plateau_warned_t = -1e9
        self.pointer: tuple[int, int] | None = None
        self.use_sequence = True
        self.seq_refusals = 0
        self.last_tool: str | None = None
        self.noop: dict[str, set[str]] = {}
        self.cycles = ScreenCycleDetector()
        self.unstick_i = 0
        self.last_action = "none"
        self.thought_s = 0.0
        self.mode = ""

        # Attribution & commit window
        self.run_entry: dict[str, Any] | None = None
        self.next_entry: dict[str, Any] | None = None
        self.commit_until = -1.0
        self.lat_est = 0.35
        self.win_active = 0.0

        # Crop & 5 Hz controller state
        self.crop = CropTracker()
        self.ctl: Controller | None = None
        self.ctl_cur: np.ndarray | None = None
        self.ctl_prev: np.ndarray | None = None
        self.ctl_note = ""
        self.ctl_events: list[str] = []
        self.ctl_track = CtlTracker()
        self.ctl_vnow: np.ndarray | None = None
        self.ctl_samples: deque[tuple[float, np.ndarray]] = deque(maxlen=3)

    def step(self, obs: Any, tools: list[Any]) -> Action:
        t0 = time.time()
        pad = float(self.T("ACT_SECONDS"))
        try:
            action, pad = self._step(obs, tools)
        except Exception as e:
            print("agent error:", repr(e)[:300], flush=True)
            action = Action("skip")
            pad = 0.0
        self.thought_s = time.time() - t0
        if pad > self.thought_s:
            time.sleep(pad - self.thought_s)
        return action

    def _step(self, obs: Any, tools: list[Any]) -> tuple[Action, float]:
        el = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
        info = getattr(obs, "info", None) or {}
        desc = str(info.get("description", ""))
        receipt = getattr(obs, "last_action", None) or {}
        restarted = any(d.get("code") in ("reload", "relaunch") for d in (receipt.get("dropped") or []))
        if restarted or el < self.last_elapsed - 0.5 or (self.desc is not None and desc != self.desc):
            self._new_game()
        self.desc = desc
        self.last_elapsed = el
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)

        frame = Image.open(io.BytesIO(obs.image)).convert("RGB")
        W = int(info.get("width") or frame.size[0])
        H = int(info.get("height") or frame.size[1])

        small = small_gray(frame)
        delta = 1.0 if self.prev_small is None else float(np.abs(small - self.prev_small).mean())
        bbox = change_bbox_grid(self.prev_small, small)
        motion = 0.0
        recent = list(getattr(obs, "frames", None) or [])
        if len(recent) >= 2:
            a, b = jpeg_of(recent[0]), jpeg_of(recent[-1])
            if a and b:
                motion = float(np.abs(small_gray(Image.open(io.BytesIO(b))) - small_gray(Image.open(io.BytesIO(a)))).mean())
        active = max(delta, motion) if self.prev_small is not None else 1.0

        # Properly attribute screen change to the program that was running during the just-ended interval
        if self.run_entry is not None and self.prev_small is not None:
            e = self.run_entry
            if e["change"] is None or delta > e["change"]:
                e["change"] = delta
                if bbox is not None:
                    e["bbox"] = bbox
            e["active"] = max(e["active"], active)
        ran = self.run_entry
        if self.next_entry is not None:
            self._finish(self.run_entry)
            self.run_entry, self.next_entry = self.next_entry, None
            self.lat_est = clamp(0.7 * self.lat_est + 0.3 * max(0.15, el - self.run_entry["t"]), 0.15, 1.5)
            self.commit_until = el + self.run_entry["commit"]

        self.win_active = max(self.win_active, active)
        self.turn_still = self.turn_still + 1 if active < FROZEN_EPS else 0
        self.prev_small = small
        skey = screen_key(small)

        refused = _refusal(receipt)
        if refused and self.last_tool == "sequence":
            self.seq_refusals += 1
            if self.seq_refusals >= 3:
                self.use_sequence = False
        elif self.last_tool == "sequence":
            self.seq_refusals = 0

        self.crop.update(frame, W, H)
        if delta > BIG_CHANGE:
            self.coach_reply_can_act = False
            if self.frames and self.steps > 2:
                self.big_before = (self.frames[-1][0], self.frames[-1][1], el)
        self.frames.append((el, obs.image))

        # Update 5 Hz object & velocity tracker
        try:
            held = ran["cmd"] if ran is not None and el - ran["t"] < 2.0 else None
            self.ctl_vnow = ctl_view(frame, self.crop.fbox)
            self.ctl_samples.append((el, self.ctl_vnow))
            self.ctl_track.update(self.ctl_vnow, el, held, scene_change=delta > BIG_CHANGE)
        except Exception as e:
            print("ctl tracker error:", repr(e)[:160], flush=True)
            self.ctl_vnow = None
        self.steps += 1

        if not self.manager.ready():
            self.mode = "no-model"
            ops = parse_program(UNSTICK[self.unstick_i % len(UNSTICK)])
            self.unstick_i += 1
            return self._send(ops, W, H, el, None), 0.2

        # Check background coach reply
        if self.pending_plan is not None:
            fut, fut_epoch, req_t, req_small, req_box = self.pending_plan
            if fut.done():
                try:
                    advice = fut.result()
                except Exception as e:
                    print("coach error:", repr(e)[:200], flush=True)
                    advice = ""
                self.pending_plan = None
                if fut_epoch == self.game_epoch and advice and el - req_t <= COACH_STALE_S:
                    self._read_advice(
                        advice, req_t, info,
                        allow_actions=self.coach_reply_can_act,
                        req_small=req_small, req_box=req_box,
                    )

        since = None if self.plan_t is None else el - self.plan_t
        plateau_now = self._is_plateau(el)
        cycle_k = self.cycles.cycle_period()
        ctl_on = self.ctl is not None and self.ctl.on

        need_plan = (
            since is None
            or since >= (CTL_PLAN_EVERY_S if ctl_on else float(self.T("PLAN_EVERY_S")))
            or (self.frozen >= 3 and since >= float(self.T("PLAN_MIN_GAP_S")))
            or (delta > BIG_CHANGE and since >= float(self.T("PLAN_MIN_GAP_S")))
            or ((self._looping() or cycle_k > 0) and since >= float(self.T("PLAN_MIN_GAP_S")))
            or (plateau_now and el - self.plateau_warned_t >= 30.0 and since >= float(self.T("PLAN_MIN_GAP_S")))
        )

        if self.turn_hold and not ctl_on:
            need_plan = (
                self.turn_ops is None
                and self.turn_until is not None
                and el >= self.turn_until
                and (self.turn_still >= 3 or el >= self.turn_until + TURN_SETTLE_MAX_S)
            )

        if need_plan and self.pending_plan is None and self.coach.available():
            self.coach_reply_can_act = True
            req_small = small.copy()
            req_box = self.crop.box
            self.plan_t = el
            self.plan_small = req_small
            self.plan_box = req_box
            if plateau_now:
                self.plateau_warned_t = el
            fut = self.coach.start(self._plan_request(info, el, refused, cycle_k, plateau_now))
            self.pending_plan = (fut, self.game_epoch, el, req_small, req_box)

        # 1. Active 5 Hz closed-loop controller
        if self.ctl is not None and self.ctl.on:
            res = self._ctl_step(frame, el, delta, refused, W, H, skey)
            if res is not None:
                return res

        # 2. Turns mode (both mouse & keyboard deliberate moves)
        if self.turn_hold and not (self.ctl is not None and self.ctl.on):
            if el - self.turn_t > COACH_STALE_S + 15.0:
                self.turn_hold, self.turn_ops = False, None
            elif self.turn_ops:
                ops, self.turn_ops = self.turn_ops, None
                self.mode = "turn"
                self.turn_moves += 1
                act = self._send(ops, W, H, el, skey)
                self.turn_until = el + self.lat_est + self.last_prog_s + TURN_SETTLE_S
                return act, 0.0
            else:
                if self.turn_until is not None and el >= self.turn_until + TURN_QUIET_S:
                    self.turn_live = max(self.turn_live, active)
                    # Auto-exit turns mode if the world clearly moves on its own!
                    if self.turn_live >= TURN_LIVE_EPS * 2.5 and self.pending_plan is None:
                        self.turn_hold = False
                if self.turn_hold:
                    self.mode = "turn-wait"
                    return Action("skip"), 0.0

        # 3. Let timed part of running program finish
        if (
            self.run_entry is not None
            and el + self.lat_est < self.commit_until - 0.05
            and delta <= BIG_CHANGE
            and not refused
        ):
            self.mode = "commit"
            return Action("skip"), 0.0

        self.frozen = self.frozen + 1 if self.win_active < FROZEN_EPS else 0
        self.win_active = 0.0

        # 4. Guarded Coach ACT execution in live mode (fresh/matching screen or stall/menu/cycle escape)
        if self.pending_coach_act is not None:
            c_ops, c_t, c_small, c_box = self.pending_coach_act
            self.pending_coach_act = None
            c_cmd = fmt_program(c_ops)
            age = el - c_t
            same_crop = c_box == self.crop.box
            mad = float(np.abs(small - c_small).mean()) if (c_small is not None and c_small.shape == small.shape) else 1.0
            stalled_or_menu = self.frozen >= 3 or cycle_k > 0 or self._looping() or coach_reads_menu(self.notes)
            not_known_noop = c_cmd not in self.noop.get(skey, ())
            if c_ops and 0.0 <= age <= COACH_ACT_MAX_AGE_S and same_crop and not_known_noop:
                if mad <= COACH_ACT_MAX_MAD or stalled_or_menu:
                    self.mode = "coach-act"
                    return self._send(c_ops, W, H, el, skey), 0.0

        # 5. Scripted unstick only on menus or deeply frozen screens
        if (
            self.frozen >= UNSTICK_AFTER
            and self.frozen % 2 == 0
            and (coach_reads_menu(self.notes) or (self.frozen >= 50 and self.frozen % 6 == 0))
        ):
            self.mode = "unstick"
            text = UNSTICK[self.unstick_i % len(UNSTICK)]
            self.unstick_i += 1
        else:
            # 6. Fast 2-Frame Actor
            self.mode = "act"
            cur_view = self.crop.view(frame)
            imgs = [cur_view]
            has_prev = False
            if (
                self.use_two_frame_actor
                and self.prev_actor_view is not None
                and self.prev_actor_view[2] == self.crop.box
                and 0.15 <= el - self.prev_actor_view[0] <= 8.0
            ):
                imgs = [make_thumb(self.prev_actor_view[1]), cur_view]
                has_prev = True
            self.prev_actor_view = (el, cur_view, self.crop.box)
            try:
                text = self.manager.generate(
                    SYSTEM_ACT, imgs,
                    self._act_prompt(info, el, refused, skey, has_prev, cycle_k),
                    "", int(self.T("ACT_MAX_TOKENS")), "line",
                )
            except Exception as e:
                print("actor error:", repr(e)[:160], flush=True)
                text = ""

        ops = parse_program(text)
        if self.mode == "act" and not ops and self.frozen < 3:
            good = self._last_good()
            if good:
                ops, self.mode = good, "repeat"
        return self._send(ops, W, H, el, skey), float(self.T("ACT_SECONDS"))

    def _send(self, ops: list[dict[str, Any]], W: int, H: int, el: float, skey: str | None) -> Action:
        comp = Compiler(W, H, self.table, self.pointer, self.crop.box)
        action = comp.compile(ops, self.use_sequence)
        self.last_prog_s = comp.committed_ms / 1000.0
        self.pointer = (comp.px, comp.py)
        self.last_tool = action.tool
        cmd = fmt_program(ops) or "skip"
        self.last_action = f"[{self.mode}] {cmd}"
        if skey and ops and self.mode in ("act", "coach-act", "turn"):
            self.cycles.push(skey, cmd)
        entry = {
            "t": el, "cmd": cmd, "change": None, "bbox": None, "active": 0.0,
            "key": skey if ops else None,
            "ops": ops if self.mode in ("act", "repeat", "coach-act") and ops else None,
            "commit": min(comp.committed_ms / 1000.0, COMMIT_MAX_S) if action.tool == "sequence" else 0.0,
        }
        self.log.append(entry)
        self.next_entry = entry
        return action

    def _finish(self, e: dict[str, Any] | None) -> None:
        if e is not None and e["key"] and e["change"] is not None and e["active"] < FROZEN_EPS:
            self.noop.setdefault(e["key"], set()).add(e["cmd"])

    def _last_good(self) -> list[dict[str, Any]] | None:
        for e in reversed(list(self.log)[-5:]):
            if e["ops"] and e["change"] is not None and e["active"] >= FROZEN_EPS:
                return e["ops"]
        return None

    def _looping(self) -> bool:
        if len(self.log) < 4:
            return False
        last = list(self.log)[-4:]
        same = len({e["cmd"] for e in last}) == 1
        changes = [e["change"] for e in last if e["change"] is not None]
        return same and bool(changes) and max(changes) < 0.02

    def _is_plateau(self, el: float) -> bool:
        if self.best_score_num is None or el < PLATEAU_S:
            return False
        return (el - self.last_score_improve_t) >= PLATEAU_S

    # -- prompts ---------------------------------------------------------------------------------------
    def _brief(self, info: dict[str, Any]) -> str:
        parts = []
        for key in ("title", "genre"):
            if info.get(key):
                parts.append(f"{key.capitalize()}: {info[key]}")
        parts.append(f"Brief: {info.get('description', '')}")
        parts.append(f"Controls: {info.get('controls', '')}")
        return "\n".join(parts)

    def _log_text(self, n: int) -> str:
        rows = []
        for e in list(self.log)[-n:]:
            if e["change"] is None:
                ch = "not seen yet"
            else:
                bb = e.get("bbox")
                loc = f" at x={bb[0]}..{bb[2]} y={bb[1]}..{bb[3]}" if bb else ""
                ch = f"{100 * e['change']:.1f}%{loc}"
            rows.append(f"  t={e['t']:.0f}s: {e['cmd'][:90]} -> screen change: {ch}")
        return "\n".join(rows) if rows else "  (none yet)"

    def _reflect_text(self) -> str:
        if not self.reflections:
            return ""
        return "LESSONS FROM PRIOR FAILURES (do not repeat these mistakes):\n" + "\n".join(
            f"  - {r}" for r in self.reflections
        )

    def _warnings(self, refused: str, skey: str, cycle_k: int = 0, plateau: bool = False) -> str:
        w = []
        if refused:
            w.append(f"The game refused your previous input: {refused}")
        if self.frozen >= 3:
            w.append(
                f"Screen unchanged for {self.frozen} replies: inputs are not working. "
                "Try clicking a visible button, Enter, Space, or different keys."
            )
        if self._looping():
            w.append("You repeated the same input 4 times with almost no effect. Change it.")
        if cycle_k > 0:
            w.append(
                f"VISUAL CYCLE DETECTED (period {cycle_k}): you are oscillating between the same screens. "
                "Break out with a completely different action/target!"
            )
        if plateau:
            w.append(
                f"SCORE PLATEAU: score has not improved above {self.best_score_num:g} for "
                f"{self.last_elapsed - self.last_score_improve_t:.0f} s. Diagnose why and change strategy or controller!"
            )
        dead = sorted(self.noop.get(skey, ()))[:5]
        if dead:
            w.append("On this screen these inputs did nothing: " + " | ".join(d[:60] for d in dead))
        return "\n".join(w)

    def _time(self, info: dict[str, Any], el: float) -> str:
        rem = info.get("remaining_s")
        return f"Game time: {el:.0f} s played" + (f", {float(rem):.0f} s left." if rem is not None else ".")

    def _act_prompt(self, info: dict[str, Any], el: float, refused: str, skey: str, has_prev: bool, cycle_k: int) -> str:
        text = [self._brief(info), self._time(info, el)]
        if self.notes:
            text.append("NOTES from your coach:\n" + self.notes)
        ref = self._reflect_text()
        if ref:
            text.append(ref)
        text.append("Recent inputs (oldest first):\n" + self._log_text(4))
        w = self._warnings(refused, skey, cycle_k=cycle_k)
        if w:
            text.append("WARNING: " + w)
        if has_prev:
            text.append("FIRST image = previous turn; SECOND image = NOW. Your commands:")
        else:
            text.append("The screenshot is NOW. Your commands:")
        return "\n".join(text)

    def _plan_request(self, info: dict[str, Any], el: float, refused: str, cycle_k: int, plateau: bool):
        imgs = self._plan_images(el)
        if self.convo.turns:
            imgs = imgs[-2:]
        text = ([] if self.convo.turns else [self._brief(info)]) + [self._time(info, el)]
        if not self.convo.turns:
            if self.journal:
                text.append(self._journal_text(el))
            elif self.notes:
                text.append("Your previous notes:\n" + self.notes)
        ref = self._reflect_text()
        if ref:
            text.append(ref)
        if self.scores:
            text.append("Score readings so far: " + ", ".join(f"{t:.0f}s: {s}" for t, s in self.scores))
        text.append("Recent inputs (oldest first):\n" + self._log_text(8))
        w = self._warnings(refused, screen_key(self.prev_small), cycle_k=cycle_k, plateau=plateau)
        if w:
            text.append("WARNING: " + w)
        if self.turn_hold:
            t = f"MODE turns: only your ACT lines play ({self.turn_moves} moves so far)."
            if self.turn_live_prev >= TURN_LIVE_EPS:
                t += (
                    f" Screen moved by itself (up to {100 * self.turn_live_prev:.1f}%/step) with no input: "
                    "if things move autonomously, switch to MODE: live."
                )
            text.append(t)
        text.append(self._ctl_brief(el))
        bb = self.big_before
        if bb is not None and (self.plan_t is None or bb[2] >= self.plan_t - 0.1):
            if all(abs(t - bb[0]) > 0.5 for t, _ in imgs):
                try:
                    imgs = [(bb[0], self.crop.view(Image.open(io.BytesIO(bb[1])).convert("RGB")))] + imgs
                    text.append(
                        f"Large scene transition at t={bb[2]:.0f}s (game over, new level, or menu?). "
                        f"The FIRST image is just before it (t={bb[0]:.0f}s): inspect what ended the run "
                        "and record a concrete lesson in REFLECT."
                    )
                except Exception as e:
                    print("death frame error:", repr(e)[:120], flush=True)
            self.big_before = None
        ages = ", ".join(f"{el - t:.0f} s ago" for t, _ in imgs[:-1])
        diff = make_diff_image(imgs[-2][1], imgs[-1][1]) if len(imgs) >= 2 else None
        if diff is not None:
            text.append(
                f"Screenshots: {ages + ', ' if ages else ''}and NOW, then a CHANGES image (changed pixels in colour, unchanged dark grey)."
            )
            imgs = imgs + [(el, diff)]
        else:
            text.append(
                f"Screenshots: {ages + ', ' if ages else ''}and NOW (last)."
                + (" Nothing changed between the last two." if len(imgs) >= 2 else "")
            )
        self._convo_trim(info, el)
        return (SYSTEM_PLAN, [im for _, im in imgs], "\n".join(text), "SCREEN:", int(self.T("PLAN_MAX_TOKENS")), "plan", self.convo)

    def _turn_advice(self, fields: dict[str, str], info: dict[str, Any]) -> None:
        mode = re.sub(r"[^a-z]", " ", fields.get("MODE", "").lower()).split()
        ops = parse_program("ACT: " + fields["ACT"]) if fields.get("ACT") else []
        busy = self.ctl is not None and self.ctl.on
        self.turn_live_prev, self.turn_live = self.turn_live, 0.0
        brief_text = f"{info.get('title', '')} {info.get('description', '')} {self.notes}"
        is_fast_merge = bool(_MERGE_FAST_RE.search(brief_text))
        is_moving_live = self.turn_live_prev >= TURN_LIVE_EPS * 1.5
        if mode and mode[0].startswith("turn") and ops and not busy and not is_fast_merge and not is_moving_live:
            self.turn_hold, self.turn_ops, self.turn_until = True, ops, None
            self.turn_t = self.last_elapsed
        else:
            self.turn_hold, self.turn_ops, self.turn_until = False, None, None

    def _convo_trim(self, info: dict[str, Any], el: float) -> None:
        c = self.convo
        if c.tokens < CONVO_TRIM_AT or len(c.messages) < 2 * (CONVO_KEEP_PAIRS + 1):
            return
        kept = [json.loads(json.dumps(m)) for m in c.messages[-2 * CONVO_KEEP_PAIRS :]]
        for m in kept[:-2]:
            if m["role"] == "user" and isinstance(m["content"], list):
                m["content"] = [p for p in m["content"] if p.get("type") == "text"]
        ref = self._reflect_text()
        head = (
            self._brief(info) + "\n" + self._journal_text(el)
            + ("\n" + ref if ref else "")
            + "\n(Earlier turns trimmed for context; your memory and reflections above carry forward.)\n\n"
        )
        first = kept[0]
        if isinstance(first["content"], list):
            for p in first["content"]:
                if p.get("type") == "text":
                    p["text"] = head + p["text"]
                    break
        else:
            first["content"] = head + str(first["content"])
        c.messages, c.tokens = kept, 0
        c.trims += 1
        COACH_STATS["trims"] += 1

    def _journal_text(self, el: float) -> str:
        rows = []
        for t, f in self.journal:
            parts = [f"{k}: {f[k]}" for k in ("SCREEN", "SCORE", "LEARNED", "REFLECT", "PLAN", "MODE", "ACT") if f.get(k)]
            rows.append(f"[{max(0.0, el - t):.0f} s ago] " + " | ".join(parts))
        while len(rows) > 1 and sum(len(r) + 1 for r in rows) > JOURNAL_MAX_CHARS:
            rows.pop(0)
        return "Your prior replies in this game (oldest first):\n" + "\n".join(rows)

    def _read_advice(
        self,
        out: str,
        req_t: float,
        info: dict[str, Any],
        *,
        allow_actions: bool = True,
        req_small: np.ndarray | None = None,
        req_box: tuple[int, int, int, int] | None = None,
    ) -> None:
        fields: dict[str, str] = {}
        for line in out.splitlines():
            m = re.match(r"\s*\**(SCREEN|SCORE|LEARNED|REFLECT|PLAN|MODE|ACT)\**\s*:\s*(.*)", line, re.I)
            if m:
                fields[m.group(1).upper()] = m.group(2).strip()
        notes = [f"{k}: {fields[k][:JOURNAL_NOTE_MAX]}" for k in ("SCREEN", "LEARNED", "PLAN") if fields.get(k)]
        kept = {
            k: fields[k][:JOURNAL_FIELD_MAX]
            for k in ("SCREEN", "SCORE", "LEARNED", "REFLECT", "PLAN", "MODE", "ACT")
            if fields.get(k)
        }
        if kept:
            self.journal.append((req_t, kept))
            del self.journal[:-JOURNAL_N]
        if notes:
            self.notes = "\n".join(notes)

        refl = fields.get("REFLECT", "").strip()
        if refl and refl.lower() not in ("none", "n/a", "-", "no", "none yet", "nothing"):
            cleaned = refl[:220]
            if cleaned not in self.reflections:
                self.reflections.append(cleaned)

        if allow_actions:
            self._ctl_advice(out)
            self._turn_advice(fields, info)
            if not self.turn_hold and not (self.ctl is not None and self.ctl.on) and fields.get("ACT"):
                ops = parse_program("ACT: " + fields["ACT"])
                if ops:
                    self.pending_coach_act = (ops, req_t, req_small, req_box)

        sc = fields.get("SCORE", "").strip()
        if sc and sc != "?":
            self.scores.append((req_t, sc[:28]))
            val = _parse_numeric_score(sc)
            if val is not None:
                if self.best_score_num is None or val > self.best_score_num:
                    self.best_score_num = val
                    self.last_score_improve_t = self.last_elapsed

    # -- 5 Hz controller lifecycle ---------------------------------------------------------------------
    def _ctl_step(self, frame: Image.Image, el: float, delta: float, refused: str, W: int, H: int, skey: str):
        c = self.ctl
        assert c is not None
        if delta > BIG_CHANGE:
            c.big_streak += 1
        else:
            c.big_streak = 0
        why = (
            "scene change" if (c.big_streak >= 2 or (delta > BIG_CHANGE * 1.6)) else
            ("input refused: " + refused[:60]) if refused else
            "not renewed by coach" if el - c.renewed > CTL_MAX_S else ""
        )
        if not why:
            self.ctl_prev, self.ctl_cur = self.ctl_cur, (self.ctl_vnow if self.ctl_vnow is not None else ctl_view(frame, self.crop.fbox))
            c.still = c.still + 1 if ctl_still(self.ctl_cur, self.ctl_prev) else 0
            self.frozen, self.win_active = c.still, 0.0
            if c.still >= CTL_STILL:
                why = "frozen screen"
        if not why:
            text, fail = c.call(self.ctl_cur, self.ctl_prev, el, self.ctl_track)
            self.mode = "ctl"
            if fail:
                if c.errors < CTL_MAX_ERR:
                    self.last_action = "[ctl] error: " + fail[:100]
                    return Action("skip"), 0.0
                why = "error: " + fail
            elif text.upper().startswith("DONE"):
                why = "returned DONE"
            elif not text and el - max(c.t0, c.last_t) > 5.0:
                why = "no command for 5s"
            elif (
                not text
                or (
                    text == c.last
                    and el - c.last_t < CTL_RESEND_S
                    and text.lower().startswith(("hold ", "keys ", "move "))
                    and len(parse_program(text)) == 1
                    and not parse_program(text)[0].get("ms")
                )
            ):
                self.last_action = "[ctl] (keep) " + c.last
                return Action("skip"), 0.0
            else:
                ops = parse_program(text)
                if ops:
                    if text == c.last and self.run_entry and el + 0.20 < self.commit_until - 0.05:
                        self.last_action = "[ctl] (commit) " + c.last
                        return Action("skip"), 0.0
                    c.last, c.last_t = text, el
                    return self._send(ops, W, H, el, skey), 0.0
                c.errors += 1
                c.err = "unreadable command " + repr(text[:60])
                if c.errors < CTL_MAX_ERR:
                    self.last_action = "[ctl] " + c.err
                    return Action("skip"), 0.0
                why = "error: " + c.err
        self._ctl_stop(why, el, drop=why.startswith("error"))
        return None

    def _ctl_stop(self, why: str, el: float, drop: bool = False) -> None:
        c = self.ctl
        if c is None:
            return
        if c.on:
            self.ctl_events.append(f"stop {el:.1f}s after {c.n} calls: {why}")
        c.on, c.stopped, c.stop_t, c.big_streak = False, why, el, 0
        self.ctl_cur = self.ctl_prev = None
        if drop:
            self.ctl_note = f"your last controller was dropped: {why}"
            self.ctl = None

    def _ctl_advice(self, out: str) -> None:
        m = re.search(r"(?im)^[ \t*#]*CODE[ \t*]*:", out)
        if not m:
            return
        rest = out[m.end():]
        head = rest.strip().lower()
        el = self.last_elapsed
        if "def control" not in rest:
            if head.startswith("keep") and self.ctl is not None:
                if not self.ctl.on:
                    self.ctl_events.append(f"resume {el:.1f}s")
                    self.ctl.still = 0
                self.ctl.on, self.ctl.renewed, self.ctl.errors, self.ctl.big_streak = True, el, 0, 0
            elif head.startswith(("none", "no", "stop", "n/a", "-")) and self.ctl is not None:
                self._ctl_stop("coach said none", el)
                self.ctl = None
            return
        code = ctl_source(rest)
        fn, err = ctl_compile(code)
        if fn is not None and (self.ctl is None or self.ctl.src != code):
            t_err = ctl_trial(fn, code, list(self.ctl_samples), self.ctl_track)
            if t_err:
                fn, err = None, t_err
        if fn is None:
            self.ctl_note = f"your last controller was rejected: {err}"
            self.ctl_events.append(f"reject {el:.1f}s: {err}\n{code[:1500]}")
            return
        if self.ctl is not None and self.ctl.src == code:
            if not self.ctl.on:
                self.ctl_events.append(f"resume {el:.1f}s (same code)")
                self.ctl.still = 0
            self.ctl.on, self.ctl.renewed, self.ctl.errors, self.ctl.big_streak = True, el, 0, 0
            return
        self.ctl = Controller(fn, code, el)
        self.ctl_note = ""
        self.ctl_cur = self.ctl_prev = None
        self.ctl_events.append(f"start {el:.1f}s:\n{code}")

    def _ctl_brief(self, el: float) -> str:
        parts = []
        try:
            tr = self.ctl_track
            if tr.view is not None:
                cur, prev = tr.view, tr.prev
            else:
                tr = None
                fr = list(self.frames)
                cur = ctl_view(Image.open(io.BytesIO(fr[-1][1])).convert("RGB"), self.crop.fbox)
                prev = ctl_view(Image.open(io.BytesIO(fr[-2][1])).convert("RGB"), self.crop.fbox) if len(fr) >= 2 else None
            parts.append(
                "COLOURS now (approx rgb, area share, largest blobs as x,y wxh on 0-999 grid; static = unchanged 5s):\n"
                + ctl_palette(cur, prev, tracker=tr)
            )
        except Exception as e:
            print("ctl palette error:", repr(e)[:160], flush=True)
        if self.ctl is not None:
            parts.append("CONTROLLER: " + self.ctl.status(el) + "\n" + self.ctl.src)
        else:
            parts.append("CONTROLLER: none" + (f" ({self.ctl_note})" if self.ctl_note else ""))
        return "\n".join(parts)

    def _plan_images(self, el: float) -> list[tuple[float, Image.Image]]:
        frames = list(self.frames)
        now = frames[-1]
        chosen = []
        for age in (8.0, 3.0):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != c[0] for c in chosen):
                chosen.append(older[-1])
        return [(t, self.crop.view(Image.open(io.BytesIO(j)).convert("RGB"))) for t, j in chosen + [now]]
