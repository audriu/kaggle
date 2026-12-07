"""Visual perception scaffolds: game-area auto-crop, 0-999 grid, motion localization, loop & diff imagery."""
from __future__ import annotations

import hashlib
from collections import deque
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

IMG_SIDE = 1024
PREV_THUMB_SIDE = 512
GRID_OVERLAY = True
CROP = True
CROP_TOL = 20
CROP_MIN_CUT = 0.15
CROP_MIN_SIDE = 0.20
CROP_MARGIN = 0.03
UPSCALE_TO = 448
DIFF_EPS = 24
DIFF_MIN_SHARE = 0.0005

_GRID_CACHE: dict[tuple[int, int], Image.Image] = {}


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def grid_overlay(img: Image.Image) -> Image.Image:
    """Faint magenta lines every 100 units of the 0-999 grid with edge labels (cached per resolution)."""
    im = img.convert("RGBA")
    w, h = im.size
    layer = _GRID_CACHE.get((w, h))
    if layer is None:
        if len(_GRID_CACHE) >= 12:
            _GRID_CACHE.pop(next(iter(_GRID_CACHE)))
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        fs = max(10, min(w, h) // 45)
        font = _font(fs)
        for v in range(100, 1000, 100):
            x = round(v * (w - 1) / 999.0)
            y = round(v * (h - 1) / 999.0)
            d.line([(x, 0), (x, h)], fill=(255, 0, 255, 46), width=1)
            d.line([(0, y), (w, y)], fill=(255, 0, 255, 46), width=1)
            for tx, ty in ((x + 2, 1), (1, y + 1)):
                d.rectangle([tx - 1, ty - 1, tx + 3 * fs * 0.62, ty + fs + 1], fill=(0, 0, 0, 120))
                d.text((tx, ty), str(v), fill=(255, 255, 255, 220), font=font)
        _GRID_CACHE[(w, h)] = layer
    return Image.alpha_composite(im, layer).convert("RGB")


def small_gray(img: Image.Image) -> np.ndarray:
    """Compact 96x54x3 normalized RGB thumbnail (catches both luminance and iso-luminant colour changes)."""
    return np.asarray(img.convert("RGB").resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0


def screen_key(small: np.ndarray) -> str:
    q = (small[::6, ::6] * 7).astype(np.uint8)
    return hashlib.md5(q.tobytes()).hexdigest()[:12]


def change_bbox_grid(
    prev_small: np.ndarray | None,
    cur_small: np.ndarray | None,
    eps: float = 0.08,
) -> tuple[int, int, int, int] | None:
    """Return (x0, y0, x1, y1) on the 0-999 grid covering where pixels changed, or None."""
    if prev_small is None or cur_small is None or prev_small.shape != cur_small.shape:
        return None
    adiff = np.abs(cur_small - prev_small)
    diff = (adiff.max(axis=-1) > eps) if adiff.ndim == 3 else (adiff > eps)
    if int(diff.sum()) < 2:
        return None
    ys, xs = np.nonzero(diff)
    h, w = diff.shape
    return (
        int(xs.min() * 999 / max(1, w - 1)),
        int(ys.min() * 999 / max(1, h - 1)),
        int(xs.max() * 999 / max(1, w - 1)),
        int(ys.max() * 999 / max(1, h - 1)),
    )


def jpeg_of(item: Any) -> bytes | None:
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, (tuple, list)):
        for v in item:
            if isinstance(v, (bytes, bytearray)):
                return bytes(v)
    for name in ("image", "jpeg", "data"):
        v = getattr(item, name, None)
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
    return None


def content_box(frame: Image.Image) -> tuple[float, float, float, float] | None:
    """Bounding box (frame px) of content inside a flat-colored page border, or None if full-bleed."""
    fw, fh = frame.size
    k = 4 if min(fw, fh) >= 400 else 1
    a = np.asarray(frame.reduce(k) if k > 1 else frame, dtype=np.int16)
    h, w, _ = a.shape
    ring = np.concatenate([
        a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3),
        a[:, :2].reshape(-1, 3), a[:, -2:].reshape(-1, 3),
    ])
    bg = np.median(ring, axis=0)
    if (np.abs(ring - bg).max(1) > CROP_TOL).mean() > 0.03:
        return None
    mask = np.abs(a - bg).max(2) > CROP_TOL
    rows = np.flatnonzero(mask.sum(1) >= 2)
    cols = np.flatnonzero(mask.sum(0) >= 2)
    if rows.size == 0 or cols.size == 0:
        return (fw * 0.5, fh * 0.5, fw * 0.5, fh * 0.5)
    sx, sy = fw / w, fh / h
    return (cols[0] * sx, rows[0] * sy, (cols[-1] + 1) * sx, (rows[-1] + 1) * sy)


def make_diff_image(prev: Image.Image, cur: Image.Image) -> Image.Image | None:
    """Changed pixels in true color on dark grey; None when unchanged or sizes differ."""
    try:
        a = np.asarray(prev.convert("RGB"), dtype=np.int16)
        b = np.asarray(cur.convert("RGB"), dtype=np.int16)
        if a.shape != b.shape:
            return None
        mask = np.abs(a - b).max(axis=2) > DIFF_EPS
        if float(mask.mean()) < DIFF_MIN_SHARE:
            return None
        out = (b.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.18 + 12).astype(np.uint8)
        out[mask] = b[mask].astype(np.uint8)
        return Image.fromarray(out)
    except Exception:
        return None


def make_thumb(img: Image.Image, max_side: int = PREV_THUMB_SIDE) -> Image.Image:
    out = img.copy()
    out.thumbnail((max_side, max_side))
    return out


class CropTracker:
    """Tracks incremental union bounding box of the game canvas across frames."""

    def __init__(self, enabled: bool = CROP) -> None:
        self.enabled = enabled
        self.reset()

    def reset(self) -> None:
        self.union: tuple[float, float, float, float] | None = None
        self.full = False
        self.box: tuple[int, int, int, int] | None = None   # viewport px
        self.fbox: tuple[int, int, int, int] | None = None  # frame px

    def update(self, frame: Image.Image, W: int, H: int) -> None:
        if not self.enabled or self.full:
            self.box = self.fbox = None
            return
        b = content_box(frame)
        if b is None:
            self.full = True
            self.box = self.fbox = None
            return
        u = self.union
        self.union = b if u is None else (min(u[0], b[0]), min(u[1], b[1]), max(u[2], b[2]), max(u[3], b[3]))
        fw, fh = frame.size
        x0, y0, x1, y1 = self.union
        x0, y0 = max(0.0, x0 - CROP_MARGIN * fw), max(0.0, y0 - CROP_MARGIN * fh)
        x1, y1 = min(float(fw), x1 + CROP_MARGIN * fw), min(float(fh), y1 + CROP_MARGIN * fh)
        if (
            (x1 - x0 < CROP_MIN_SIDE * fw)
            or (y1 - y0 < CROP_MIN_SIDE * fh)
            or ((x1 - x0) * (y1 - y0) > (1.0 - CROP_MIN_CUT) * fw * fh)
        ):
            self.box = self.fbox = None
            return
        self.fbox = tuple(int(round(v)) for v in (x0, y0, x1, y1))  # type: ignore[assignment]
        sx, sy = W / fw, H / fh
        self.box = (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))

    def view(self, frame: Image.Image, max_side: int = IMG_SIDE, overlay: bool = GRID_OVERLAY) -> Image.Image:
        im = frame.crop(self.fbox) if self.fbox else frame.copy()
        side = max(im.size)
        if side < UPSCALE_TO and side > 0:
            k = min(3, -(-UPSCALE_TO // side))
            im = im.resize((im.size[0] * k, im.size[1] * k), Image.NEAREST)
        im.thumbnail((max_side, max_side))
        return grid_overlay(im) if overlay else im


class ScreenCycleDetector:
    """Detects repeating 2-to-4-step visual/command cycles (e.g., menu <-> map oscillations)."""

    def __init__(self, maxlen: int = 16) -> None:
        self.trail: deque[tuple[str, str]] = deque(maxlen=maxlen)

    def reset(self) -> None:
        self.trail.clear()

    def push(self, skey: str, cmd: str) -> None:
        self.trail.append((skey, cmd))

    def cycle_period(self) -> int:
        """Return repeating period k in {2, 3, 4} if the last 2*k (screen, cmd) pairs match, else 0."""
        items = list(self.trail)
        n = len(items)
        for k in (2, 3, 4):
            if n >= 2 * k and items[-k:] == items[-2 * k : -k]:
                # Only count as a non-trivial cycle if it visits >=2 distinct screens
                if len({s for s, _ in items[-k:]}) >= 2:
                    return k
        return 0
