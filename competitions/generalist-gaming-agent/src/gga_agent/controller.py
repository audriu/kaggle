"""Upgraded 5 Hz closed-loop Python controller sandbox, object/velocity tracker, and perception API.

Backward-compatible with the standard AutoPILOT controller API (s.find, s.moving, s.me, s.nearest,
s.dist, s.lead, s.pixel, s.mem, s.t, s.n, s.last, s.shift) while adding high-leverage primitives:
  - box=(x0, y0, x1, y1) ROI filtering on s.find / s.moving / s.hsv_find / s.bright / s.dark
  - blob.vx, blob.vy, blob.speed velocity attributes (0-999 grid units/s)
  - s.threats(x, y=None, radius=220, horizon=0.6) -> approaching moving blobs sorted by time-to-impact
  - s.hsv_find(h_lo, h_hi, s_min=60, v_min=60, min_n=1, box=None) -> lighting-robust hue finder
  - s.grid(rows, cols, box=None) -> rows x cols mean RGB cell matrix (for 2048/match-3/Tetris/dungeons)
  - s.box_rgb(x0, y0, x1, y1) -> mean (r, g, b) of any region (for HUD bars / indicators)
  - s.bright(thresh=200, ...) / s.dark(thresh=50, ...) -> luminance blobs
"""
from __future__ import annotations

import ast
import builtins
import collections
import math
import random
import re
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

from .protocol_dsl import clamp, parse_program

CTL_SIDE = 256
CTL_CELL = 4
CTL_TOL = 30
CTL_MAX_S = 90.0
CTL_MAX_ERR = 3
CTL_SLOW_S = 0.12
CTL_MAX_LINES = 25000
CTL_RESEND_S = 1.0
CTL_SRC_MAX = 3800
CTL_STILL = 10
CTL_STILL_PX = 4
CTL_TRACE = 50
CTL_STATIC_S = 5.0
CTL_TRACK_R = 120
CTL_ME_N = 10
CTL_ME_EV = 3
CTL_ME_R = 0.75
CTL_SHIFT_MIN = 0.12
CTL_PLAN_EVERY_S = 7.0

_SAFE_BUILTINS = {
    k: getattr(builtins, k)
    for k in (
        "abs", "min", "max", "len", "range", "sorted", "enumerate", "zip",
        "int", "float", "round", "sum", "any", "all", "list", "dict", "tuple",
        "set", "bool", "str", "isinstance", "reversed", "map", "filter", "divmod",
        "pow", "hasattr", "callable", "next", "iter", "ord", "chr", "repr",
        "format", "frozenset", "slice", "hex", "bin",
        "Exception", "ValueError", "IndexError", "KeyError", "ZeroDivisionError", "TypeError",
    )
}
_SAFE_BUILTINS["print"] = lambda *a, **k: None
_BAD_NAMES = {
    "eval", "exec", "compile", "open", "input", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "help",
    "memoryview", "type", "object", "super", "dir",
}
_BAD_NODES = (
    ast.Import, ast.ImportFrom, ast.While, ast.AsyncFunctionDef, ast.Await,
    ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
    ast.With, ast.AsyncWith, ast.AsyncFor,
)
_MATH_NAMES = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
_IMPORT_OK = re.compile(r"^\s*(import\s+(math|random)(\s+as\s+\w+)?|from\s+(math|random)\s+import\s+[\w\s,*]+)\s*$")
_FIELD = re.compile(r"^\s*\**\s*(SCREEN|SCORE|LEARNED|REFLECT|PLAN|MODE|ACT|CODE)\s*\**\s*:", re.I)
_CTL_FILE = "<controller>"

CTL_COACH_DOC = """
Fast real-time, reflex, dodging, aiming, steering, rhythm, clicker, or fast-merge games: write CODE: a Python controller `def control(s):` that runs every 0.2 s directly from pixels (far faster than VLM replies). Return one command line (0-999 grid), '' to keep current input, or 'DONE' to hand back. Always return the full desired state (e.g. `hold d+Mouse 610 340`).
Controller API (`s`):
  s.me() -> player Blob once correlated with movement keys (check COLOURS), else None (find by colour)
  s.find((r,g,b), tol=30, min_n=1, box=None) -> Blobs largest first; optional box=(x0,y0,x1,y1) ignores HUD/borders
  s.hsv_find(h_lo, h_hi, s_min=60, v_min=60, min_n=1, box=None) -> hue-range Blobs (h in 0..360; robust to shading)
  s.bright(thresh=200, min_n=1, box=None) / s.dark(thresh=50, min_n=1, box=None) -> bright/dark Blobs
  s.moving(tol=30, min_n=1, box=None) -> Blobs that changed since last frame
  s.threats(x, y=None, radius=220, horizon=0.6) -> approaching non-static Blobs sorted by time-to-impact
  s.nearest(blobs, x, y=None) -> closest Blob or None;  s.dist(a, b) -> distance
  s.lead(blob, seconds=0.2) -> predicted (x, y) ahead of moving Blob
  s.grid(rows, cols, box=None) -> rows x cols list of (r,g,b) mean cell colours (fast board reader)
  s.box_rgb(x0, y0, x1, y1) -> mean (r,g,b) in box;  s.pixel(x, y) -> (r,g,b) at point
  s.mem -> persistent dict;  s.t -> seconds running;  s.n -> call index;  s.last -> previous command;  s.shift -> camera (dx, dy)
  Blob fields: x, y (centre), w, h, n, x0, y0, x1, y1, r, g, b, rgb, static (unchanged 5s), vx, vy, speed (grid units/s)
Rules: Skip static blobs for enemies/projectiles. Use box=(...) to exclude HUD bars. No imports, no while loops, no comments; keep concise (<3500 chars).
Example (shooter with threat dodging & lead aiming):
```python
def control(s):
    p = s.me() or s.nearest(s.find((240, 240, 240), box=(0, 80, 999, 999)), 500, 500)
    foes = [f for f in s.find((200, 40, 40), tol=50, box=(0, 80, 999, 999)) if not f.static]
    if not p:
        return 'hold Mouse 500 500'
    th = s.threats(p.x, p.y, radius=220, horizon=0.6)
    move = ''
    if th:
        t0 = th[0]
        dx, dy = p.x - t0.x, p.y - t0.y
        move = ('d' if dx >= 0 else 'a') + '+' + ('s' if dy >= 0 else 'w')
    if foes:
        f = s.nearest(foes, p.x, p.y)
        ax, ay = s.lead(f, 0.25)
        return f'hold {move}+Mouse {ax} {ay}' if move else f'hold Mouse {ax} {ay}'
    return f'hold {move}' if move else ''
```
CODE: keep keeps/resumes the running controller; CODE: none stops it. Use CODE: none on menus or deep one-move puzzles.
"""


class Blob:
    """Connected patch of pixels on the 0-999 grid, with mean RGB, static flag, and tracked velocity."""

    __slots__ = ("x", "y", "w", "h", "n", "x0", "y0", "x1", "y1", "r", "g", "b", "static", "vx", "vy")

    def __init__(
        self,
        x: int, y: int, w: int, h: int, n: int,
        x0: int, y0: int, x1: int, y1: int,
        r: int = 0, g: int = 0, b: int = 0,
        static: bool = False, vx: float = 0.0, vy: float = 0.0,
    ) -> None:
        self.x, self.y, self.w, self.h, self.n = x, y, w, h, n
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.r, self.g, self.b = r, g, b
        self.static = static
        self.vx, self.vy = float(vx), float(vy)

    @property
    def rgb(self) -> tuple[int, int, int]:
        return (self.r, self.g, self.b)

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def __repr__(self) -> str:
        vel = f" v=({int(round(self.vx))},{int(round(self.vy))})" if self.speed >= 15.0 else ""
        return f"({self.x},{self.y} {self.w}x{self.h}{' static' if self.static else ''}{vel})"

    def __getitem__(self, k: Any) -> Any:
        if isinstance(k, str):
            if k not in Blob.__slots__ and k not in ("rgb", "speed"):
                raise KeyError(k)
            return getattr(self, k)
        return (self.x, self.y, self.w, self.h)[k]

    def __iter__(self):
        return iter((self.x, self.y))


def make_point(x: float, y: float, w: float = 1, h: float = 1) -> Blob:
    ix, iy = int(round(float(x))), int(round(float(y)))
    iw, ih = max(1, int(round(float(w)))), max(1, int(round(float(h))))
    return Blob(ix, iy, iw, ih, 1, ix, iy, ix + iw - 1, iy + ih - 1)


def ctl_view(frame: Image.Image, fbox: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Keep the most background-distinct RGB pixel per kxk block (<= CTL_SIDE long side)."""
    im = frame.crop(fbox) if fbox else frame
    pixels = np.asarray(im.convert("RGB"))
    h, w, _ = pixels.shape
    k = max(1, min(h, w, -(-max(w, h) // CTL_SIDE)))
    if k == 1:
        return pixels.astype(np.int16)
    H2, W2 = (h // k) * k, (w // k) * k
    pixels = pixels[:H2, :W2]
    sample = pixels[:: 2 * k, :: 2 * k].reshape(-1, 3).astype(np.int16)
    q = sample >> 4
    code = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    vals, counts = np.unique(code, return_counts=True)
    bg = sample[code == vals[counts.argmax()]].mean(0).astype(np.int16)
    distance = np.empty((H2, W2), dtype=np.int16)
    scratch = np.empty_like(distance)
    np.subtract(pixels[..., 0], bg[0], dtype=np.int16, out=distance)
    np.abs(distance, out=distance)
    for channel in (1, 2):
        np.subtract(pixels[..., channel], bg[channel], dtype=np.int16, out=scratch)
        np.abs(scratch, out=scratch)
        np.maximum(distance, scratch, out=distance)
    blocks = distance.reshape(H2 // k, k, W2 // k, k).transpose(0, 2, 1, 3).reshape(H2 // k, W2 // k, k * k)
    by, bx = np.divmod(blocks.argmax(-1), k)
    yy = np.arange(H2 // k)[:, None] * k + by
    xx = np.arange(W2 // k)[None, :] * k + bx
    return pixels[yy, xx].astype(np.int16)


def _apply_box_mask(mask: np.ndarray, box: tuple[float, float, float, float] | None) -> np.ndarray:
    if box is None:
        return mask
    h, w = mask.shape
    x0, y0, x1, y1 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    ix0 = int(clamp(math.floor(x0 * w / 1000.0), 0, w))
    iy0 = int(clamp(math.floor(y0 * h / 1000.0), 0, h))
    ix1 = int(clamp(math.ceil((x1 + 1.0) * w / 1000.0), 0, w))
    iy1 = int(clamp(math.ceil((y1 + 1.0) * h / 1000.0), 0, h))
    out = np.zeros_like(mask, dtype=bool)
    if ix1 > ix0 and iy1 > iy0:
        out[iy0:iy1, ix0:ix1] = mask[iy0:iy1, ix0:ix1]
    return out


def ctl_blobs(
    mask: np.ndarray,
    limit: int = 40,
    min_n: int = 1,
    img: np.ndarray | None = None,
    static: np.ndarray | None = None,
) -> list[Blob]:
    h, w = mask.shape
    C = CTL_CELL
    H2, W2 = -(-h // C) * C, -(-w // C) * C
    m = np.zeros((H2, W2), bool)
    m[:h, :w] = mask
    cm = m.reshape(H2 // C, C, W2 // C, C).any(axis=(1, 3))
    ys, xs = np.nonzero(cm)
    if len(ys) == 0:
        return []
    on = set(zip(ys.tolist(), xs.tolist()))
    lab = np.zeros(cm.shape, np.int32)
    n = 0
    for cell in list(on):
        if cell not in on:
            continue
        n += 1
        on.discard(cell)
        stack = [cell]
        while stack:
            cy, cx = stack.pop()
            lab[cy, cx] = n
            for nb in (
                (cy - 1, cx - 1), (cy - 1, cx), (cy - 1, cx + 1),
                (cy, cx - 1), (cy, cx + 1),
                (cy + 1, cx - 1), (cy + 1, cx), (cy + 1, cx + 1),
            ):
                if nb in on:
                    on.discard(nb)
                    stack.append(nb)
    plab = np.repeat(np.repeat(lab, C, 0), C, 1)[:h, :w]
    plab = np.where(mask, plab, 0).ravel()
    cnt = np.bincount(plab, minlength=n + 1)
    order = [int(i) for i in np.argsort(-cnt[1:], kind="stable") + 1 if cnt[i] >= min_n][:limit]
    if not order:
        return []
    X = np.tile(np.arange(w), h)
    Y = np.repeat(np.arange(h), w)
    sx = np.bincount(plab, weights=X, minlength=n + 1)
    sy = np.bincount(plab, weights=Y, minlength=n + 1)
    sel = plab > 0
    lb, xb, yb = plab[sel], X[sel], Y[sel]
    x0 = np.full(n + 1, w)
    y0 = np.full(n + 1, h)
    x1 = np.zeros(n + 1, int)
    y1 = np.zeros(n + 1, int)
    np.minimum.at(x0, lb, xb)
    np.minimum.at(y0, lb, yb)
    np.maximum.at(x1, lb, xb)
    np.maximum.at(y1, lb, yb)
    if img is not None and img.shape[:2] == (h, w):
        px = img.reshape(-1, 3)[sel]
        col = [np.bincount(lb, weights=px[:, j], minlength=n + 1) for j in range(3)]
    else:
        col = None
    stc = (
        np.bincount(lb, weights=static.ravel()[sel].astype(np.float64), minlength=n + 1)
        if static is not None and static.shape == (h, w)
        else None
    )
    gx, gy = 1000.0 / w, 1000.0 / h
    out: list[Blob] = []
    for i in order:
        c = int(cnt[i])
        rgb = (int(col[0][i] / c), int(col[1][i] / c), int(col[2][i] / c)) if col is not None else (0, 0, 0)
        out.append(
            Blob(
                int((sx[i] / c + 0.5) * gx),
                int((sy[i] / c + 0.5) * gy),
                max(1, int((x1[i] - x0[i] + 1) * gx)),
                max(1, int((y1[i] - y0[i] + 1) * gy)),
                c,
                int(x0[i] * gx),
                int(y0[i] * gy),
                int((x1[i] + 1) * gx) - 1,
                int((y1[i] + 1) * gy) - 1,
                *rgb,
                static=bool(stc is not None and stc[i] >= 0.9 * c),
            )
        )
    return out


def ctl_still(cur: np.ndarray | None, prev: np.ndarray | None) -> bool:
    if cur is None or prev is None or cur.shape != prev.shape:
        return False
    return int((np.abs(cur - prev).max(-1) > CTL_TOL).sum()) < CTL_STILL_PX


def ctl_motion_mask(current: np.ndarray, previous: np.ndarray, tolerance: int) -> np.ndarray:
    moving = np.abs(current[..., 0] - previous[..., 0]) > tolerance
    for band in (1, 2):
        moving |= np.abs(current[..., band] - previous[..., band]) > tolerance
    return moving


def _rgb_to_hsv_arrays(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB (0..255 int16) -> (H in 0..360, S in 0..255, V in 0..255)."""
    rgb = img.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    diff = mx - mn
    h = np.zeros_like(mx)
    nz = diff > 1e-6
    rm = nz & (mx == r)
    gm = nz & (mx == g) & (~rm)
    bm = nz & (~rm) & (~gm)
    h[rm] = (60.0 * ((g[rm] - b[rm]) / diff[rm])) % 360.0
    h[gm] = 60.0 * ((b[gm] - r[gm]) / diff[gm]) + 120.0
    h[bm] = 60.0 * ((r[bm] - g[bm]) / diff[bm]) + 240.0
    s = np.where(mx > 1e-6, (diff / np.maximum(mx, 1e-6)) * 255.0, 0.0)
    v = mx * 255.0
    return h, s, v


_DIRS = {
    "a": (-1, 0), "arrowleft": (-1, 0), "left": (-1, 0),
    "d": (1, 0), "arrowright": (1, 0), "right": (1, 0),
    "w": (0, -1), "arrowup": (0, -1), "up": (0, -1),
    "s": (0, 1), "arrowdown": (0, 1), "down": (0, 1),
}


def ctl_keys_dir(cmd: str | None) -> tuple[float, float] | None:
    if not cmd:
        return None
    dirs = {_DIRS[t] for t in re.split(r"[\s;+,]+", str(cmd).lower()) if t in _DIRS}
    ux, uy = sum(d[0] for d in dirs), sum(d[1] for d in dirs)
    if ux == 0 and uy == 0:
        return None
    m = math.hypot(ux, uy)
    return (ux / m, uy / m)


def _near_rgb(a: tuple[int, int, int], b: tuple[int, int, int], tol: int = 48) -> bool:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) <= tol


def _gray(v: np.ndarray) -> np.ndarray:
    return v[..., 0] * 0.299 + v[..., 1] * 0.587 + v[..., 2] * 0.114


_WIN: dict[tuple[int, int], np.ndarray] = {}


def ctl_scene_shift(prev: np.ndarray | None, cur: np.ndarray | None, static: np.ndarray | None = None):
    if prev is None or cur is None or prev.shape != cur.shape:
        return 0, 0, 0.0
    h, w = cur.shape[:2]
    area = h * w
    live = np.ones((h, w), bool) if static is None or static.shape != (h, w) else ~static
    c0 = int(((np.abs(cur - prev).max(-1) > CTL_TOL) & live).sum())
    if c0 < max(20, 0.03 * area):
        return 0, 0, 1.0
    big = 0.0 if c0 >= 0.25 * area else 1.0
    a, b = _gray(prev).astype(np.float32), _gray(cur).astype(np.float32)
    if not live.all():
        a[~live] = a[live].mean()
        b[~live] = b[live].mean()
    win = _WIN.get((h, w))
    if win is None:
        win = _WIN[(h, w)] = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    F = np.fft.rfft2((a - a.mean()) * win)
    G = np.fft.rfft2((b - b.mean()) * win)
    R = G * np.conj(F)
    R /= np.abs(R) + 1e-9
    r = np.fft.irfft2(R, s=(h, w))
    r[0, 0] = -1.0
    best = None
    for i in np.argpartition(r.ravel(), -5)[-5:]:
        dy, dx = divmod(int(i), w)
        dy = dy - h if dy > h // 2 else dy
        dx = dx - w if dx > w // 2 else dx
        if abs(dx) >= w // 3 or abs(dy) >= h // 3:
            continue
        ys, xs = slice(max(0, dy), h + min(0, dy)), slice(max(0, dx), w + min(0, dx))
        ys0, xs0 = slice(max(0, -dy), h + min(0, -dy)), slice(max(0, -dx), w + min(0, -dx))
        c, m = cur[ys, xs], live[ys, xs]
        cg = int(((np.abs(c - prev[ys0, xs0]).max(-1) > CTL_TOL) & m).sum())
        cz = int(((np.abs(c - prev[ys, xs]).max(-1) > CTL_TOL) & m).sum())
        if cg <= 0.5 * cz and cz - cg >= 0.03 * area and (best is None or cz - cg > best[0]):
            best = (cz - cg, dx, dy, 1.0 - cg / max(1, cz))
    if best is None:
        return 0, 0, big
    return best[1], best[2], best[3]


def _key_events(h) -> int:
    return sum(1 for p, q in zip(h, list(h)[1:]) if (p[0], p[1]) != (q[0], q[1]))


def _responses(h) -> int:
    hl = list(h)
    n = 0
    for i in range(1, len(hl)):
        ux, uy = hl[i][0], hl[i][1]
        if (ux, uy) == (hl[i - 1][0], hl[i - 1][1]) or (ux, uy) == (0.0, 0.0):
            continue
        if any(
            hl[j][2] * ux + hl[j][3] * uy >= max(3.0, abs(hl[j][2] * uy - hl[j][3] * ux))
            for j in (i, i + 1)
            if j < len(hl) and (hl[j][0], hl[j][1]) == (ux, uy)
        ):
            n += 1
    return n


def _sprite(b: Blob) -> bool:
    return max(b.w, b.h) <= 3.5 * min(b.w, b.h) and max(b.w, b.h) <= 180


def _worldly(h) -> bool:
    mov = [s for s in h if abs(s[2]) + abs(s[3]) >= 3]
    shr = sum(1 for s in mov if len(s) > 6 and s[6])
    return shr >= 3 and shr >= 0.4 * len(mov)


def update_motion(track: dict[str, Any], blob: Blob, t: float, ambiguous: bool) -> None:
    dt = t - track["seen"]
    last = track.pop("sample_velocity", None)
    track.pop("velocity", None)
    if ambiguous or dt < 0.04 or dt > 0.85:
        return
    v = ((blob.x - track["x"]) / dt, (blob.y - track["y"]) / dt)
    track["sample_velocity"] = v
    if last and math.dist(v, last) <= max(28.0, 0.60 * math.hypot(*v)):
        vel = tuple((2.0 * x + y) / 3.0 for x, y in zip(v, last))
        track["velocity"] = vel
        blob.vx, blob.vy = vel[0], vel[1]
    elif math.hypot(*v) >= 20.0:
        blob.vx, blob.vy = v[0], v[1]


class CtlTracker:
    """Tracks foreground objects, velocities, static HUD mask, camera scrolling, and player identity."""

    def __init__(self) -> None:
        self.prior: tuple[tuple[int, int, int], int] | None = None
        self.reset()

    def reset(self) -> None:
        self.view: np.ndarray | None = None
        self.prev: np.ndarray | None = None
        self.changed_t: np.ndarray | None = None
        self.tracks: list[dict[str, Any]] = []
        self.t = 0.0
        self.moves = 0
        self.u_prev = (0.0, 0.0)
        self.shift = (0.0, 0.0, 0.0)
        self.ghist: collections.deque = collections.deque(maxlen=40)
        self.follow = False
        self.follow_known = False
        self.me_ref: dict[str, Any] | None = None
        self._me: tuple[float | None, dict[str, Any] | None] = (None, None)

    def static_mask(self) -> np.ndarray | None:
        if self.changed_t is None:
            return None
        return (self.t - self.changed_t) >= CTL_STATIC_S

    def update(self, view: np.ndarray | None, t: float, cmd: str | None = None, scene_change: bool = False) -> None:
        if view is None:
            return
        if self.view is not None and view.shape != self.view.shape:
            self.reset()
        static = self.static_mask()
        self.prev, self.view, self.t = self.view, view, float(t)
        if self.changed_t is None:
            self.changed_t = np.full(view.shape[:2], self.t, np.float32)
        elif self.prev is not None:
            self.changed_t[np.abs(view - self.prev).max(-1) > CTL_TOL] = self.t
        if scene_change:
            self.tracks = []
            self.ghist.clear()
            self.follow = self.follow_known = False
        u = ctl_keys_dir(cmd) or (0.0, 0.0)
        self.moves += int(u != (0.0, 0.0))
        h, w = view.shape[:2]
        if self.prev is not None and not scene_change:
            dx, dy, pk = ctl_scene_shift(self.prev, view, static)
            self.shift = (dx * 1000.0 / w, dy * 1000.0 / h, pk)
        else:
            self.shift = (0.0, 0.0, 0.0)
        gx, gy, pk = self.shift
        if pk >= CTL_SHIFT_MIN:
            self.ghist.append((u[0], u[1], -gx, -gy, self.u_prev[0], self.u_prev[1]))
            if len(self.ghist) >= 10 and _key_events(self.ghist) >= CTL_ME_EV:
                r, gain = self._fit(self.ghist)
                self.follow = (r >= 0.6 and gain >= 2.0) or (self.follow and r >= 0.35)
                self.follow_known = True
        self._match(self._objects(view), u)
        self.u_prev = u

    def _objects(self, view: np.ndarray) -> list[Blob]:
        h, w, _ = view.shape
        q = (view >> 5).astype(np.int32)
        code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
        counts = np.bincount(code.ravel(), minlength=512)
        total = float(h * w)
        order = np.argsort(-counts, kind="stable")
        out: list[Blob] = []
        static = self.static_mask()
        for c in order[:24]:
            nc = counts[c]
            if nc < 3:
                break
            if nc > 0.2 * total:
                continue
            out.extend(
                b for b in ctl_blobs(code == c, limit=12, min_n=2, img=view, static=static)
                if b.n <= 0.04 * total and b.w <= 300 and b.h <= 300
            )
            if len(out) >= 80:
                break
        return out

    def _match(self, objs: list[Blob], u: tuple[float, float]) -> None:
        t = self.t
        cand: dict[int, list[tuple[float, int]]] = {}
        gx, gy, pk = self.shift
        known_shift = pk >= CTL_SHIFT_MIN
        for i, tr in enumerate(self.tracks):
            for j, b in enumerate(objs):
                r = b.n / max(1, tr["n"])
                if 0.5 <= r <= 2.0 and _near_rgb(b.rgb, tr["rgb"]):
                    d = math.hypot(b.x - tr["x"], b.y - tr["y"])
                    if known_shift:
                        d = min(d, math.hypot(b.x - tr["x"] - gx, b.y - tr["y"] - gy))
                    if d <= CTL_TRACK_R:
                        cand.setdefault(i, []).append((d, j))
        pairs = []
        for i, lst in cand.items():
            lst.sort()
            pairs.extend((d, i, j) for d, j in lst)
        pairs.sort()
        ti, oj = set(), set()
        matched = []
        for d, i, j in pairs:
            if i in ti or j in oj:
                continue
            ti.add(i)
            oj.add(j)
            lst = cand[i]
            amb = len(lst) > 1 and lst[1][0] < max(1.5 * lst[0][0], lst[0][0] + 15)
            matched.append((self.tracks[i], objs[j], amb))
        mv = [(b.x, b.y, b.x - tr["x"], b.y - tr["y"], max(b.w, b.h)) for tr, b, _ in matched if not b.static]
        mv_arr = np.array(mv, np.float32).reshape(-1, 5)
        for tr, b, amb in matched:
            if not amb and known_shift:
                dx, dy = b.x - tr["x"], b.y - tr["y"]
                rx, ry = dx - gx, dy - gy
                shared = False
                m = math.hypot(dx, dy)
                if m >= 4 and len(mv_arr) > 2:
                    far = np.hypot(mv_arr[:, 0] - b.x, mv_arr[:, 1] - b.y) > np.maximum(
                        120.0, 0.75 * (mv_arr[:, 4] + max(b.w, b.h))
                    )
                    same = np.hypot(mv_arr[:, 2] - dx, mv_arr[:, 3] - dy) <= max(5.0, 0.25 * m)
                    shared = int((far & same).sum()) >= 2
                tr["hist"].append((u[0], u[1], rx, ry, self.u_prev[0], self.u_prev[1], shared))
                if u != (0.0, 0.0) and rx * u[0] + ry * u[1] >= 3:
                    tr["mt"] = t
            update_motion(tr, b, t, amb)
            tr.update(x=b.x, y=b.y, n=b.n, rgb=b.rgb, blob=b, seen=t)
        pr = self.prior
        for j, b in enumerate(objs):
            if j in oj:
                continue
            known = pr is not None and _near_rgb(b.rgb, pr[0]) and 0.5 <= b.n / max(1, pr[1]) <= 2.0
            self.tracks.append({
                "x": b.x, "y": b.y, "n": b.n, "rgb": b.rgb, "blob": b, "seen": t,
                "known": known, "hist": collections.deque(maxlen=24), "mt": -1e9,
            })
        self.tracks = [tr for tr in self.tracks if t - tr["seen"] <= 1.0][-150:]

    def attach_velocities(self, blobs: list[Blob]) -> list[Blob]:
        """Attach tracked (vx, vy) to matching blobs returned by queries."""
        active = [tr for tr in self.tracks if tr["seen"] == self.t and tr.get("velocity")]
        if not active or not blobs:
            return blobs
        for b in blobs:
            best = None
            best_d = 22.0
            for tr in active:
                if _near_rgb(tr["rgb"], b.rgb, tol=56):
                    d = abs(tr["x"] - b.x) + abs(tr["y"] - b.y)
                    if d < best_d:
                        best_d = d
                        best = tr
            if best is not None:
                b.vx, b.vy = best["velocity"]
        return blobs

    @staticmethod
    def _fit(h) -> tuple[float, float]:
        n = len(h)
        best = (0.0, 0.0)
        for k in (0, 4):
            mux = sum(s[k] for s in h) / n
            muy = sum(s[k + 1] for s in h) / n
            mdx = sum(s[2] for s in h) / n
            mdy = sum(s[3] for s in h) / n
            cov = vu = vd = 0.0
            for s in h:
                ax, ay, bx, by = s[k] - mux, s[k + 1] - muy, s[2] - mdx, s[3] - mdy
                cov += ax * bx + ay * by
                vu += ax * ax + ay * ay
                vd += bx * bx + by * by
            if vu < 0.5 or vd < 1e-6:
                continue
            r = cov / math.sqrt(vu * vd)
            if r > best[0]:
                best = (r, cov / vu)
        return best

    def me_track(self) -> dict[str, Any] | None:
        if self._me[0] == self.t:
            return self._me[1]
        best = None
        scrolls = sum(1 for g in self.ghist if g[2] or g[3])
        if not self.follow and (self.follow_known or scrolls < 2):
            cands = []
            for tr in self.tracks:
                h, kn, b = tr["hist"], tr["known"], tr["blob"]
                tr["r"] = 0.0
                if (
                    tr["seen"] != self.t or b.static
                    or len(h) < (4 if kn else CTL_ME_N)
                    or _key_events(h) < (1 if kn else CTL_ME_EV)
                    or _responses(h) < (1 if kn else 2)
                    or not _sprite(b) or _worldly(h)
                ):
                    continue
                r, gain = self._fit(h)
                tr["r"] = r
                if r >= (CTL_ME_R - 0.1 if kn else CTL_ME_R) and gain >= 2.0:
                    cands.append(tr)
            if cands:
                best = max(cands, key=lambda tr: tr["r"])
                near = [tr for tr in cands if math.hypot(tr["x"] - best["x"], tr["y"] - best["y"]) < 60]
                best = max(near, key=lambda tr: tr["n"])
                self.prior = (best["rgb"], best["n"])
            else:
                last = self.me_ref
                if (
                    last is not None and self.t - last["seen"] <= 0.6 and not last["blob"].static
                    and _sprite(last["blob"]) and not _worldly(last["hist"])
                    and any(tr is last for tr in self.tracks)
                ):
                    h = last["hist"]
                    if _key_events(h) < CTL_ME_EV or self._fit(h)[0] >= 0.3:
                        best = last
        self.me_ref = best
        self._me = (self.t, best)
        return best

    def me(self) -> Blob | None:
        tr = self.me_track()
        return tr["blob"] if tr is not None else None

    def moving_tracks(self, limit: int = 8) -> list[Blob]:
        out = []
        for tr in self.tracks:
            if tr["seen"] == self.t and tr.get("velocity") and not tr["blob"].static:
                b = tr["blob"]
                b.vx, b.vy = tr["velocity"]
                if b.speed >= 20.0:
                    out.append(b)
        out.sort(key=lambda b: -b.speed)
        return out[:limit]

    def describe(self) -> str:
        tr = self.me_track()
        if tr is not None:
            b = tr["blob"]
            return (
                f"  player (correlated with movement keys over {len(tr['hist'])} obs): {b!r} "
                f"rgb({b.r},{b.g},{b.b}) = s.me()"
            )
        if self.moves < 8:
            return "  player: not identified yet (s.me() is None until movement keys move it)"
        if self.follow:
            return (
                "  player: camera scrolls with movement keys (player stays near screen centre; "
                "s.me() is None, steer by the scene)"
            )
        return "  player: no object followed movement keys (s.me() is None; find by colour)"


def ctl_palette(cur: np.ndarray, prev: np.ndarray | None = None, k: int = 9, tracker: CtlTracker | None = None) -> str:
    h, w, _ = cur.shape
    static = tracker.static_mask() if tracker is not None else None
    q = (cur >> 5).astype(np.int32)
    code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
    counts = np.bincount(code.ravel(), minlength=512)
    total = float(h * w)
    lines, shown, bg = [], 0, None
    for c in np.argsort(-counts, kind="stable"):
        nc = counts[c]
        if nc < max(4, total * 0.0002) or shown >= k:
            break
        mask = code == c
        r, g, b = (int(v) for v in cur[mask].mean(0))
        share = nc / total
        if not lines and share >= 0.25:
            lines.append(f"  background ({r},{g},{b}) {share:.0%}")
            bg = (r, g, b)
            continue
        if bg is not None and max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) < CTL_TOL:
            continue
        bl = ctl_blobs(mask, limit=999, min_n=2, static=static)
        if not bl:
            continue
        shown += 1
        more = f" (+{len(bl) - 6} more)" if len(bl) > 6 else ""
        lines.append(f"  ({r},{g},{b}) {100 * share:.1f}%: " + " ".join(map(repr, bl[:6])) + more)
    if prev is not None and prev.shape == cur.shape:
        mv = ctl_blobs(np.abs(cur - prev).max(-1) > CTL_TOL, limit=6, min_n=2)
        if tracker is not None:
            tracker.attach_velocities(mv)
        lines.append("  moving now: " + (" ".join(map(repr, mv)) if mv else "nothing"))
    if tracker is not None:
        vt = tracker.moving_tracks(limit=5)
        if vt:
            lines.append("  tracked velocities: " + " ".join(f"{b!r} rgb{b.rgb}" for b in vt))
        lines.append(tracker.describe())
    return "\n".join(lines)


class CtlState:
    """State object `s` passed to `control(s)` every 0.2 s."""

    def __init__(
        self,
        cur: np.ndarray,
        prev: np.ndarray | None,
        mem: dict[str, Any],
        t: float,
        n: int,
        last: str,
        tracker: CtlTracker | None = None,
    ) -> None:
        self._cur, self._prev = cur, prev
        self._cache: dict[Any, Any] = {}
        self._hsv: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.mem, self.t, self.n, self.last = mem, t, n, last
        self.W = self.H = 1000
        self.seen: dict[Any, list[Blob]] = {}
        self._tracker = tracker if tracker is not None and tracker.view is cur else None
        self._static = self._tracker.static_mask() if self._tracker is not None else None
        sh = self._tracker.shift if self._tracker is not None else (0.0, 0.0, 0.0)
        self.shift = (int(round(sh[0])), int(round(sh[1]))) if sh[2] >= CTL_SHIFT_MIN else (0, 0)

    def _finish_blobs(self, blobs: list[Blob]) -> list[Blob]:
        if self._tracker is not None:
            self._tracker.attach_velocities(blobs)
        return blobs

    def find(
        self,
        rgb: tuple[int, int, int],
        tol: int = CTL_TOL,
        min_n: int = 1,
        box: tuple[float, float, float, float] | None = None,
    ) -> list[Blob]:
        bkey = tuple(int(v) for v in box) if box is not None else None
        key = ("f", tuple(int(v) for v in list(rgb)[:3]), int(tol), int(min_n), bkey)
        if key not in self._cache:
            d = np.abs(self._cur - np.array(key[1], dtype=np.int16)).max(-1)
            mask = _apply_box_mask(d <= tol, box)
            self._cache[key] = self._finish_blobs(ctl_blobs(mask, min_n=min_n, img=self._cur, static=self._static))
        if len(self.seen) < 12:
            self.seen[("find", key[1], key[2])] = self._cache[key]
        return list(self._cache[key])

    def hsv_find(
        self,
        h_lo: float,
        h_hi: float,
        s_min: float = 60,
        v_min: float = 60,
        min_n: int = 1,
        box: tuple[float, float, float, float] | None = None,
    ) -> list[Blob]:
        bkey = tuple(int(v) for v in box) if box is not None else None
        key = ("hsv", int(h_lo), int(h_hi), int(s_min), int(v_min), int(min_n), bkey)
        if key not in self._cache:
            if self._hsv is None:
                self._hsv = _rgb_to_hsv_arrays(self._cur)
            h, s, v = self._hsv
            hl, hh = float(h_lo) % 360.0, float(h_hi) % 360.0
            hmask = (h >= hl) & (h <= hh) if hl <= hh else ((h >= hl) | (h <= hh))
            mask = _apply_box_mask(hmask & (s >= s_min) & (v >= v_min), box)
            self._cache[key] = self._finish_blobs(ctl_blobs(mask, min_n=min_n, img=self._cur, static=self._static))
        if len(self.seen) < 12:
            self.seen[("hsv", key[1], key[2])] = self._cache[key]
        return list(self._cache[key])

    def bright(
        self,
        thresh: int = 200,
        min_n: int = 1,
        box: tuple[float, float, float, float] | None = None,
    ) -> list[Blob]:
        bkey = tuple(int(v) for v in box) if box is not None else None
        key = ("bright", int(thresh), int(min_n), bkey)
        if key not in self._cache:
            mask = _apply_box_mask(_gray(self._cur) >= thresh, box)
            self._cache[key] = self._finish_blobs(ctl_blobs(mask, min_n=min_n, img=self._cur, static=self._static))
        return list(self._cache[key])

    def dark(
        self,
        thresh: int = 50,
        min_n: int = 1,
        box: tuple[float, float, float, float] | None = None,
    ) -> list[Blob]:
        bkey = tuple(int(v) for v in box) if box is not None else None
        key = ("dark", int(thresh), int(min_n), bkey)
        if key not in self._cache:
            mask = _apply_box_mask(_gray(self._cur) <= thresh, box)
            self._cache[key] = self._finish_blobs(ctl_blobs(mask, min_n=min_n, img=self._cur, static=self._static))
        return list(self._cache[key])

    def moving(
        self,
        tol: int = CTL_TOL,
        min_n: int = 1,
        box: tuple[float, float, float, float] | None = None,
    ) -> list[Blob]:
        bkey = tuple(int(v) for v in box) if box is not None else None
        key = ("m", int(tol), int(min_n), bkey)
        if key not in self._cache:
            if self._prev is None or self._prev.shape != self._cur.shape:
                self._cache[key] = []
            else:
                mask = _apply_box_mask(ctl_motion_mask(self._cur, self._prev, tol), box)
                self._cache[key] = self._finish_blobs(ctl_blobs(mask, min_n=min_n, img=self._cur, static=self._static))
        if len(self.seen) < 12:
            self.seen[("moving", key[1])] = self._cache[key]
        return list(self._cache[key])

    def me(self) -> Blob | None:
        if "me" not in self._cache:
            self._cache["me"] = self._tracker.me() if self._tracker is not None else None
        if len(self.seen) < 12:
            b = self._cache["me"]
            self.seen[("me",)] = [b] if b is not None else []
        return self._cache["me"]

    @staticmethod
    def _xy(a: Any) -> tuple[float, float]:
        return (float(a.x), float(a.y)) if isinstance(a, Blob) else (float(a[0]), float(a[1]))

    def dist(self, a: Any, b: Any) -> float:
        (ax, ay), (bx, by) = self._xy(a), self._xy(b)
        return math.hypot(ax - bx, ay - by)

    def nearest(self, blobs: list[Blob] | None, x: Any, y: float | None = None) -> Blob | None:
        p = self._xy(x) if y is None else (float(x), float(y))
        bs = [b for b in (blobs or []) if isinstance(b, Blob)]
        return min(bs, key=lambda b: (b.x - p[0]) ** 2 + (b.y - p[1]) ** 2) if bs else None

    def lead(self, blob: Any, seconds: float = 0.2) -> tuple[int, int]:
        point = self._xy(blob)
        if not isinstance(blob, Blob):
            return (int(round(point[0])), int(round(point[1])))
        vx, vy = blob.vx, blob.vy
        if vx == 0.0 and vy == 0.0 and self._tracker is not None:
            matches = [
                tr for tr in self._tracker.tracks
                if tr["seen"] == self._tracker.t and _near_rgb(tr["rgb"], blob.rgb)
                and abs(tr["x"] - blob.x) + abs(tr["y"] - blob.y) <= 14
            ]
            if len(matches) == 1 and matches[0].get("velocity"):
                vx, vy = matches[0]["velocity"]
        if vx == 0.0 and vy == 0.0:
            return (int(round(point[0])), int(round(point[1])))
        dt = min(0.55, max(0.0, float(seconds)))
        return (
            int(clamp(round(point[0] + clamp(dt * vx, -140.0, 140.0)), 0, 999)),
            int(clamp(round(point[1] + clamp(dt * vy, -140.0, 140.0)), 0, 999)),
        )

    def threats(
        self,
        x: Any,
        y: float | None = None,
        radius: float = 220.0,
        horizon: float = 0.6,
    ) -> list[Blob]:
        """Return non-static tracked blobs approaching (x, y) within `horizon` s and `radius`, sorted by urgency."""
        px, py = self._xy(x) if y is None else (float(x), float(y))
        if self._tracker is None:
            return []
        scored: list[tuple[float, Blob]] = []
        for tr in self._tracker.tracks:
            if tr["seen"] != self._tracker.t:
                continue
            b: Blob = tr["blob"]
            if b.static:
                continue
            vel = tr.get("velocity") or tr.get("sample_velocity")
            if not vel:
                continue
            vx, vy = float(vel[0]), float(vel[1])
            rx, ry = px - b.x, py - b.y
            d0 = math.hypot(rx, ry)
            if d0 < 12.0 or d0 > radius * 1.8:
                continue
            v2 = vx * vx + vy * vy
            if v2 < 100.0:
                continue
            t_closest = (rx * vx + ry * vy) / v2
            if t_closest < 0.0 or t_closest > horizon:
                continue
            miss = math.hypot(rx - vx * t_closest, ry - vy * t_closest)
            if miss <= max(35.0, 0.7 * max(b.w, b.h) + 25.0) or d0 <= radius * 0.45:
                b.vx, b.vy = vx, vy
                scored.append((t_closest, b))
        scored.sort(key=lambda item: item[0])
        return [b for _, b in scored]

    def pixel(self, x: float, y: float) -> tuple[int, int, int]:
        h, w, _ = self._cur.shape
        px = int(min(w - 1, max(0, x * w / 1000.0)))
        py = int(min(h - 1, max(0, y * h / 1000.0)))
        return tuple(int(v) for v in self._cur[py, px])  # type: ignore[return-value]

    def box_rgb(self, x0: float, y0: float, x1: float, y1: float) -> tuple[int, int, int]:
        h, w, _ = self._cur.shape
        ix0 = int(clamp(math.floor(x0 * w / 1000.0), 0, w - 1))
        iy0 = int(clamp(math.floor(y0 * h / 1000.0), 0, h - 1))
        ix1 = int(clamp(math.ceil((x1 + 1.0) * w / 1000.0), ix0 + 1, w))
        iy1 = int(clamp(math.ceil((y1 + 1.0) * h / 1000.0), iy0 + 1, h))
        patch = self._cur[iy0:iy1, ix0:ix1]
        m = patch.mean(axis=(0, 1))
        return (int(m[0]), int(m[1]), int(m[2]))

    def grid(
        self,
        rows: int,
        cols: int,
        box: tuple[float, float, float, float] | None = None,
    ) -> list[list[tuple[int, int, int]]]:
        """Sample mean RGB of each cell in an rows x cols board (capped at 20x20)."""
        R = int(clamp(int(rows), 1, 20))
        C = int(clamp(int(cols), 1, 20))
        x0, y0, x1, y1 = box if box is not None else (0.0, 0.0, 999.0, 999.0)
        h, w, _ = self._cur.shape
        ix0 = int(clamp(math.floor(x0 * w / 1000.0), 0, w - 1))
        iy0 = int(clamp(math.floor(y0 * h / 1000.0), 0, h - 1))
        ix1 = int(clamp(math.ceil((x1 + 1.0) * w / 1000.0), ix0 + 1, w))
        iy1 = int(clamp(math.ceil((y1 + 1.0) * h / 1000.0), iy0 + 1, h))
        roi = self._cur[iy0:iy1, ix0:ix1]
        rh, rw, _ = roi.shape
        out: list[list[tuple[int, int, int]]] = []
        for r in range(R):
            ry0 = int(r * rh / R)
            ry1 = max(ry0 + 1, int((r + 1) * rh / R))
            row_vals = []
            for c in range(C):
                cx0 = int(c * rw / C)
                cx1 = max(cx0 + 1, int((c + 1) * rw / C))
                m = roi[ry0:ry1, cx0:cx1].mean(axis=(0, 1))
                row_vals.append((int(m[0]), int(m[1]), int(m[2])))
            out.append(row_vals)
        return out


class _Budget(Exception):
    pass


def _limited(fn, args, max_lines: int = CTL_MAX_LINES):
    left = [max_lines]

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != _CTL_FILE:
            return None
        if event == "line":
            left[0] -= 1
            if left[0] < 0:
                raise _Budget("too many steps (infinite loop?)")
        return tracer

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        return fn(*args)
    finally:
        sys.settrace(old)


def ctl_source(text: str) -> str:
    t = text.strip()
    in_fence = "```" in t
    if in_fence:
        parts = t.split("```")
        if len(parts) >= 2:
            t = parts[1]
            if re.match(r"^(python|py)\b", t.lstrip(), re.I):
                t = re.sub(r"^\s*(?:python|py)\b", "", t, count=1, flags=re.I)
    lines = [l.rstrip() for l in t.splitlines()]
    ctrl_idx = next((i for i, l in enumerate(lines) if l.lstrip().startswith("def control")), None)
    if ctrl_idx is None:
        return ""
    if in_fence:
        start = next((i for i, l in enumerate(lines[: ctrl_idx + 1]) if l.strip()), ctrl_idx)
    else:
        start = ctrl_idx
        while start > 0 and (
            not lines[start - 1].strip()
            or re.match(r"^([A-Za-z_][A-Za-z0-9_]*\s*=|def\s+\w+|\s+|#)", lines[start - 1])
        ):
            if not re.match(r"^([A-Za-z_][A-Za-z0-9_]*\s*=|def\s+\w+|#)", lines[start - 1]):
                if start < 2 or not lines[start - 1].startswith((" ", "\t")):
                    break
            start -= 1
    end = next((i for i in range(ctrl_idx + 1, len(lines)) if _FIELD.match(lines[i])), len(lines))
    body = lines[start:end]
    lead_ws = min((len(l) - len(l.lstrip()) for l in body if l.strip()), default=0)
    body = [l[lead_ws:] for l in body]
    while body and not body[-1].strip():
        body.pop()
    for cut in range(min(12, len(body))):
        src = "\n".join(body[: len(body) - cut]).rstrip()
        try:
            ast.parse(src)
            return src
        except SyntaxError:
            continue
    return "\n".join(body)


def ctl_compile(src: str):
    if not src or "def control" not in src:
        return None, "no def control(s)"
    src = "\n".join(l for l in src.splitlines() if not _IMPORT_OK.match(l) and not l.lstrip().startswith("#"))
    if len(src) > CTL_SRC_MAX:
        return None, f"too long ({len(src)} chars)"
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return None, f"syntax error line {e.lineno}: {e.msg}"
    for node in ast.walk(tree):
        if isinstance(node, _BAD_NODES):
            return None, f"{type(node).__name__} is not allowed"
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return None, f"attribute {node.attr} is not allowed"
        if isinstance(node, ast.Name) and (node.id in _BAD_NAMES or node.id.startswith("__")):
            return None, f"{node.id} is not allowed"
    g: dict[str, Any] = dict(_MATH_NAMES)
    g.update({"__builtins__": _SAFE_BUILTINS, "math": math, "random": random, "Point": make_point, "Blob": Blob})
    try:
        _limited(exec, (compile(tree, _CTL_FILE, "exec"), g), 5000)
    except BaseException as e:
        return None, f"{type(e).__name__}: {str(e)[:80]}"
    fn = g.get("control")
    if not callable(fn):
        return None, "no def control(s)"
    return fn, ""


class Controller:
    """A compiled controller and its execution state/telemetry."""

    def __init__(self, fn, src: str, el: float) -> None:
        self.fn, self.src = fn, src
        self.t0 = self.renewed = el
        self.mem: dict[str, Any] = {}
        self.n = self.errors = self.still = 0
        self.last, self.last_t, self.err, self.on, self.stopped = "", -1e9, "", True, ""
        self.stop_t = 0.0
        self.trace: collections.deque = collections.deque(maxlen=CTL_TRACE)
        self.last_seen: dict[Any, list[Blob]] = {}
        self.big_streak = 0

    def call(self, cur: np.ndarray, prev: np.ndarray | None, el: float, tracker: CtlTracker | None = None):
        s = CtlState(cur, prev, self.mem, el - self.t0, self.n, self.last, tracker)
        t0 = time.perf_counter()
        why = ""
        try:
            out = _limited(self.fn, (s,))
        except BaseException as e:
            out, why = None, f"{type(e).__name__}: {str(e)[:100]}"
        dt = time.perf_counter() - t0
        self.n += 1
        if not why and dt > CTL_SLOW_S:
            why = f"call took {dt * 1000:.0f} ms"
        if not why and out is not None and not isinstance(out, str):
            why = f"returned {type(out).__name__}, not a command line"
        self.last_seen = s.seen
        if why:
            self.errors += 1
            self.err = why
            self.trace.append(("(error)", {q: len(b) for q, b in s.seen.items()}))
            return None, why
        out = (out or "").strip()
        line = out.splitlines()[0].strip() if out else ""
        if not line or line.upper().startswith("DONE") or parse_program(line):
            self.errors = 0
        self.trace.append((line, {q: len(b) for q, b in s.seen.items()}))
        return line, ""

    def status(self, el: float) -> str:
        head = (
            f"running for {el - self.t0:.0f} s ({self.n} calls)"
            if self.on
            else f"paused ({self.stopped}) after {self.n} calls; CODE: keep resumes it"
        )
        out = [head]
        if self.trace:
            hits: collections.Counter = collections.Counter()
            total: collections.Counter = collections.Counter()
            for _, seen in self.trace:
                for q, k in seen.items():
                    total[q] += 1
                    hits[q] += int(k > 0)
            for q in list(total)[:8]:
                if q[0] == "find":
                    name = f"s.find({q[1]}, tol={q[2]})"
                elif q[0] == "hsv":
                    name = f"s.hsv_find({q[1]}, {q[2]})"
                elif q[0] == "me":
                    name = "s.me()"
                else:
                    name = f"s.moving(tol={q[1]})"
                last = self.last_seen.get(q)
                shown = (
                    " ".join(f"{b!r} rgb({b.r},{b.g},{b.b})" for b in last[:4])
                    + (f" +{len(last) - 4}" if len(last) > 4 else "")
                    if last
                    else "nothing"
                )
                out.append(f"  {name}: hit {hits[q]}/{total[q]} calls; last: {shown}")
            cmds = collections.Counter(c for c, _ in self.trace)
            out.append(
                f"  commands (last {len(self.trace)}): "
                + ", ".join(f"{(c or '(keep)')[:60]} x{k}" for c, k in cmds.most_common(4))
            )
        if self.err:
            out.append(f"  last error: {self.err}")
        return "\n".join(out)


def ctl_trial(fn, src: str, samples: list[tuple[float, np.ndarray]], tracker: CtlTracker | None) -> str:
    """Dry-run compiled controller on recent frames before activation."""
    if not samples:
        return ""
    shadow = Controller(fn, src, samples[0][0])
    prev = None
    error = ""
    for t, view in samples:
        text, error = shadow.call(view, prev, t, tracker)
        if text and not text.upper().startswith("DONE") and not parse_program(text):
            error = "unreadable command " + text[:60]
        if error:
            shadow = Controller(fn, src, t)
        elif text:
            shadow.last = text
        prev = view
    return error
