"""Lightweight brief-aware opening/menu navigation wrapper.

Captures the game's opening screen layout and cycles brief-derived start actions (explicit keys
mentioned in controls, then Space/Enter/center/lower-center button clicks). Once an input leaves
the opening screen, that winning input is remembered so any return to the title screen after
game-over restarts in a single step with zero VLM latency.
"""
from __future__ import annotations

import io
import re
import time
from typing import Any

import numpy as np
from PIL import Image

from gga.protocol import Action

from .protocol_dsl import Compiler, ToolTable, parse_program

OPENING_WINDOW_S = 2.0
PROBE_OPEN_S = 6.0
START_EVERY = 2
START_PATIENCE_S = 4.5
MENU_MATCH = 0.65

_EXPLICIT_START_RE = re.compile(
    r"\b(click\s+(play|start|begin)|press\s+(space|enter|any\s+key|a\s+key)\s+to\s+(start|begin|play)|"
    r"to\s+start|to\s+begin|start\s+button|play\s+button)\b",
    re.I,
)

MENU_SCREEN_RE = re.compile(
    r"title|main menu|start menu|pause menu|game menu|menu screen|on the menu|"
    r"start screen|splash|press (any key|a key|space|enter|start)|"
    r"click (to |on )?(start|play|begin|continue)|tap to (start|play)|"
    r"play button|start button|game ?over|you (died|lose|lost)|try again|retry|"
    r"continue\?|paused|level (complete|cleared|select)|stage clear|victory|"
    r"you win|dialog|pop-?up|modal|enter (your )?name|loading",
    re.I,
)


def coach_reads_menu(notes: str) -> bool:
    screen = next((l for l in (notes or "").splitlines() if l.upper().startswith("SCREEN")), "")
    return bool(MENU_SCREEN_RE.search(screen))


def _ink_signature(img_bytes: bytes) -> tuple[np.ndarray, float]:
    """Coarse 32x18 quantized foreground layout mask (pixels differing from median border)."""
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((32, 18), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.int16)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    ink = np.abs(arr - bg).max(axis=2) > 28
    return ink, float(ink.mean())


def _ink_match(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(1, int(a.sum()))
    return float((a & b).sum()) / denom


def derive_start_candidates(controls: str, description: str = "") -> list[str]:
    """Order deterministic opening actions from the game's controls & description text."""
    text = f"{description} {controls}".lower()
    cands: list[str] = []

    def add(cmd: str) -> None:
        if cmd not in cands:
            cands.append(cmd)

    wants_click = any(w in text for w in ("click play", "click start", "click to", "click on", "left-click", "mouse"))
    wants_space = "space" in text
    wants_enter = "enter" in text or "return" in text
    wants_any = "any key" in text

    if wants_click and not (wants_space or wants_any):
        add("click 500 500")
        add("click 500 600")
        add("click 500 720")
        add("click 500 420")
    if wants_space or wants_any:
        add("tap Space")
    if wants_enter or wants_any:
        add("tap Enter")
    if not wants_click:
        add("click 500 500")
        add("click 500 600")
        add("click 500 720")
    for cmd in ("tap Space", "tap Enter", "click 500 500", "click 500 560", "click 500 660", "click 500 780", "click 500 400"):
        add(cmd)
    return cands


class StartStepWrapper:
    """Wraps a general Agent with fast opening-screen / title-screen exit & instant restart memory."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.last_elapsed = float("inf")
        self.steps = 0
        self.last_action = "none"
        self.thought_s = 0.0
        self._table = ToolTable([])
        self._tools_id: int | None = None
        self._reset(None)

    def _reset(self, info: dict[str, Any] | None) -> None:
        self.steps = 0
        self.opening_ink: np.ndarray | None = None
        self.on_menu = False
        self.menu_since = 0.0
        self.start_idx = 0
        self.worked: str | None = None
        self.last_cand: str | None = None
        ctrl = (info or {}).get("controls", "")
        desc = (info or {}).get("description", "")
        self.has_explicit_start = bool(_EXPLICIT_START_RE.search(f"{desc} {ctrl}"))
        self.candidates = derive_start_candidates(ctrl, desc)
        if hasattr(self.inner, "reset_game"):
            self.inner.reset_game()

    def reset_game(self) -> None:
        self.last_elapsed = float("inf")
        self._reset(None)

    def step(self, obs: Any, tools: list[Any]) -> Action:
        t0 = time.time()
        la = getattr(obs, "last_action", None) or {}
        restarted = any(d.get("code") in ("reload", "relaunch") for d in (la.get("dropped") or []))
        el = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
        if restarted or el < self.last_elapsed - 0.5 or (el == self.last_elapsed and not la and self.steps > 0):
            self._reset(getattr(obs, "info", None) or {})
        self.last_elapsed = el
        self.steps += 1
        if id(tools) != self._tools_id:
            self._table, self._tools_id = ToolTable(tools), id(tools)

        ink, density = _ink_signature(obs.image)
        if self.opening_ink is None and el <= OPENING_WINDOW_S and density >= 0.02:
            self.opening_ink = ink

        matched_opening = self.opening_ink is not None and _ink_match(self.opening_ink, ink) >= MENU_MATCH
        if matched_opening and not self.on_menu:
            self.menu_since = el
            self.start_idx = 0
        if self.on_menu and not matched_opening and self.last_cand is not None:
            self.worked = self.last_cand
        self.on_menu = matched_opening

        ctl = getattr(self.inner, "ctl", None)
        ctl_active = ctl is not None and ctl.on
        turn_active = bool(getattr(self.inner, "turn_hold", False))
        inner_notes = getattr(self.inner, "notes", "")

        should_probe = (
            (self.worked is not None)
            or coach_reads_menu(inner_notes)
            or (self.has_explicit_start and el <= PROBE_OPEN_S)
        )

        if (
            self.on_menu
            and not ctl_active
            and not turn_active
            and should_probe
        ):
            waited = el - self.menu_since
            cadence = START_EVERY if waited < START_PATIENCE_S else 5
            if self.steps % cadence == 0:
                ordered = ([self.worked] if self.worked else []) + [c for c in self.candidates if c != self.worked]
                cmd = ordered[self.start_idx % len(ordered)]
                self.start_idx += 1
                self.last_cand = cmd
                info = getattr(obs, "info", None) or {}
                W = int(info.get("width") or 1600)
                H = int(info.get("height") or 1000)
                ops = parse_program(cmd)
                comp = Compiler(W, H, self._table, None, None)
                act = comp.compile(ops, use_sequence=True)
                self.last_action = f"[start] {cmd}"
                self.thought_s = time.time() - t0
                return act
            if waited < START_PATIENCE_S:
                self.last_action = "[start] wait"
                self.thought_s = time.time() - t0
                return Action("skip")

        action = self.inner.step(obs, tools)
        self.last_action = getattr(self.inner, "last_action", "none")
        self.thought_s = time.time() - t0
        return action
