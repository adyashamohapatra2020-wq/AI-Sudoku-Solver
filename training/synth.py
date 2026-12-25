"""Synthetic Sudoku "photos" with known ground truth.

``render_photo(grid, rng, font_path)`` draws a printed board, then degrades it
like a phone/newspaper photo: rotation, perspective, uneven light, blur, noise,
JPEG artefacts. It returns the image and the true board corners, so the whole
vision pipeline can be trained and tested without hand-labelled data.
"""

from __future__ import annotations

import glob
import os
import re
import sys
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIDE = 576  # board side in the flat "paper" image
CELL = SIDE // 9
MARGIN = 48

# Plain, legible faces only (no symbol/script/display fonts).
_FONT_STEMS = (
    "arial", "calibri", "cambria", "candara", "consola", "constan", "corbel", "georgia",
    "gadugi", "segoeui", "tahoma", "times", "trebuc", "verdana", "comic", "bahnschrift",
    "framd", "frabk", "frahv", "gara", "gothic", "lsans", "pala", "per_", "perb", "bell",
    "bookos", "calist", "century", "tcm_", "tcb_", "malgun", "sylfaen", "lucon", "l_10646",
    "micross", "antqua", "ebrima", "cour", "dejavusans", "liberation", "notosans", "helvetica",
    "roboto", "opensans", "freesans", "ubuntu",
)
_SKIP = re.compile(r"(symbol|wing|webdings|dings|emoji|icon|math|italic|oblique|-it\b)", re.I)


def find_fonts(extra_dir: str | None = None) -> list[str]:
    """Return usable font files. ``extra_dir`` fonts are all accepted."""
    if extra_dir:
        files = [
            p
            for ext in ("ttf", "otf", "TTF", "OTF")
            for p in glob.glob(os.path.join(extra_dir, f"**/*.{ext}"), recursive=True)
        ]
        return sorted(set(files))
    dirs = [
        os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        "/System/Library/Fonts",
        "/Library/Fonts",
        os.path.expanduser("~/.fonts"),
        os.path.expanduser("~/Library/Fonts"),
    ]
    found = []
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**/*.[tToO][tT][fF]"), recursive=True):
            stem = os.path.splitext(os.path.basename(p))[0].lower()
            if _SKIP.search(stem):
                continue
            if any(stem.startswith(s) for s in _FONT_STEMS):
                found.append(p)
    return sorted(set(found))


def _usable(path: str) -> bool:
    """A font must draw all of 1-9 as distinct, non-empty glyphs."""
    try:
        f = ImageFont.truetype(path, 60)
        sigs = set()
        for ch in "123456789":
            im = Image.new("L", (90, 90), 0)
            ImageDraw.Draw(im).text((10, 5), ch, fill=255, font=f)
            a = np.asarray(im)
            if a.sum() == 0:
                return False
            sigs.add(a.tobytes())
        return len(sigs) == 9
    except Exception:
        return False


def usable_fonts(extra_dir: str | None = None) -> list[str]:
    fonts = [p for p in find_fonts(extra_dir) if _usable(p)]
    if not fonts:
        sys.exit("No usable fonts found. Pass --fonts DIR with some .ttf files.")
    return fonts


# --------------------------------------------------------------------------- #
def random_grid(rng: np.random.Generator) -> np.ndarray:
    """Random digits in random cells (validity as a Sudoku is irrelevant for OCR)."""
    fill = rng.uniform(0.18, 0.55)
    g = rng.integers(1, 10, (9, 9))
    g[rng.random((9, 9)) > fill] = 0
    return g


def _font_for(path: str, target_h: float) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(path, 100)
    l, t, r, b = f.getbbox("8")
    size = max(8, int(round(100 * target_h / max(1, b - t))))
    return ImageFont.truetype(path, size)


def _draw_paper(grid: np.ndarray, rng: np.random.Generator, font_path: str) -> np.ndarray:
    W = SIDE + 2 * MARGIN
    base = int(rng.integers(205, 256))
    paper = np.clip(base + rng.integers(-14, 15, 3), 0, 255)
    img = Image.new("RGB", (W, W), tuple(int(v) for v in paper))
    d = ImageDraw.Draw(img)
    ink = int(rng.integers(0, 75))
    ink_col = (ink, ink, min(255, ink + int(rng.integers(0, 25))))

    # Fake page text around the board (bars of "text").
    if rng.random() < 0.6:
        for band in (range(6, MARGIN - 12, 14), range(MARGIN + SIDE + 12, W - 6, 14)):
            for y in band:
                if rng.random() < 0.7:
                    x0 = int(rng.integers(4, W // 3))
                    x1 = int(rng.integers(W // 2, W - 4))
                    g = int(rng.integers(90, 170))
                    d.rectangle([x0, y, x1, y + int(rng.integers(3, 7))], fill=(g, g, g))

    # Shaded boxes (newspaper style).
    if rng.random() < 0.3:
        shade = int(rng.integers(205, 238))
        for br in range(3):
            for bc in range(3):
                if (br + bc) % 2 == 1:
                    x, y = MARGIN + bc * 3 * CELL, MARGIN + br * 3 * CELL
                    d.rectangle([x, y, x + 3 * CELL, y + 3 * CELL], fill=(shade, shade, shade))

    # Grid lines.
    thin = int(rng.integers(1, 3))
    thick = thin + int(rng.integers(1, 3))
    line_gray = min(200, ink + int(rng.integers(0, 90)))
    for i in range(10):
        w = thick if i % 3 == 0 else thin
        col = ink_col if i % 3 == 0 else (line_gray,) * 3
        p = MARGIN + i * CELL
        h = w // 2
        d.line([(p, MARGIN - h), (p, MARGIN + SIDE + h)], width=w, fill=col)
        d.line([(MARGIN - h, p), (MARGIN + SIDE + h, p)], width=w, fill=col)

    # Digits.
    target_h = CELL * rng.uniform(0.48, 0.72)
    font = _font_for(font_path, target_h)
    stroke = int(rng.random() < 0.25)
    for r in range(9):
        for c in range(9):
            v = int(grid[r, c])
            if not v:
                continue
            ch = str(v)
            l, t, rr, b = font.getbbox(ch, stroke_width=stroke)
            cx = MARGIN + c * CELL + CELL / 2 + rng.uniform(-0.07, 0.07) * CELL
            cy = MARGIN + r * CELL + CELL / 2 + rng.uniform(-0.07, 0.07) * CELL
            d.text((cx - (l + rr) / 2, cy - (t + b) / 2), ch, fill=ink_col, font=font, stroke_width=stroke, stroke_fill=ink_col)

    arr = np.asarray(img).astype(np.float32)

    # Smudges and dust.
    for _ in range(int(rng.integers(0, 4)) if rng.random() < 0.35 else 0):
        cx, cy = rng.uniform(0, W, 2)
        rad = rng.uniform(8, 34)
        yy, xx = np.mgrid[0:W, 0:W]
        blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (rad / 2) ** 2)))
        arr -= (blob * rng.uniform(10, 70))[..., None] * np.array([0.6, 0.8, 1.0], dtype=np.float32)
    for _ in range(int(rng.integers(0, 40)) if rng.random() < 0.4 else 0):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, W))
        cv2.circle(arr, (x, y), int(rng.integers(1, 3)), float(rng.integers(40, 140)), -1)
    return np.clip(arr, 0, 255)


def render_photo(
    grid: np.ndarray,
    rng: np.random.Generator,
    font_path: str,
    out_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (BGR uint8 image, true board corners TL,TR,BR,BL as float32 (4,2))."""
    paper = _draw_paper(grid, rng, font_path)
    W = paper.shape[0]
    Ho, Wo = int(rng.integers(520, 900)), int(rng.integers(520, 900))

    # Background: flat colour with low-frequency variation.
    bg = rng.integers(50, 235, 3).astype(np.float32)
    low = cv2.resize(rng.uniform(0.75, 1.15, (3, 3)).astype(np.float32), (Wo, Ho), interpolation=cv2.INTER_CUBIC)
    canvas = bg[None, None, :] * low[..., None]

    scale = rng.uniform(0.62, 1.0) * min(Ho, Wo) / W
    theta = 0.0 if rng.random() < 0.3 else float(np.clip(rng.normal(0, 8), -25, 25))
    cs, sn = np.cos(np.radians(theta)), np.sin(np.radians(theta))
    rot = np.array([[cs, -sn], [sn, cs]])
    center = np.array([Wo / 2, Ho / 2]) + rng.uniform(-0.04, 0.04, 2) * [Wo, Ho]
    src = np.array([[0, 0], [W, 0], [W, W], [0, W]], dtype=np.float32)
    dst = ((src - W / 2) * scale) @ rot.T + center
    dst = dst + rng.normal(0, 0.02 * scale * W, (4, 2)) * (rng.random() < 0.8)
    dst = dst.astype(np.float32)
    mtx = cv2.getPerspectiveTransform(src, dst)

    if scale < 0.8:
        paper = cv2.GaussianBlur(paper, (0, 0), 0.45 / scale)
    warped = cv2.warpPerspective(paper, mtx, (Wo, Ho), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpPerspective(np.ones((W, W), np.float32), mtx, (Wo, Ho), flags=cv2.INTER_LINEAR)
    canvas = canvas * (1 - mask[..., None]) + warped * mask[..., None]

    board = np.array(
        [[MARGIN, MARGIN], [MARGIN + SIDE, MARGIN], [MARGIN + SIDE, MARGIN + SIDE], [MARGIN, MARGIN + SIDE]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    corners = cv2.perspectiveTransform(board, mtx).reshape(4, 2)

    # Lighting.
    if rng.random() < 0.7:
        field = cv2.resize(rng.uniform(0.5, 1.05, (3, 3)).astype(np.float32), (Wo, Ho), interpolation=cv2.INTER_CUBIC)
        canvas *= field[..., None]
    canvas *= rng.uniform(0.75, 1.1)

    # Optics and sensor.
    if rng.random() < 0.75:
        canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(0.3, 2.2))
    if rng.random() < 0.15:
        k = int(rng.integers(5, 12))
        kernel = np.zeros((k, k), np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1
        else:
            kernel[:, k // 2] = 1
        canvas = cv2.filter2D(canvas, -1, kernel / kernel.sum())
    canvas += rng.normal(0, rng.uniform(0, 9), canvas.shape)
    img = np.clip(canvas, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 96))])
    if ok:
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    if out_size and rng.random() < 0.5:  # squash to a square, like the dataset photos
        corners = corners * [out_size / Wo, out_size / Ho]
        img = cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return img, corners.astype(np.float32)


def sample_fonts(fonts: Sequence[str], rng: np.random.Generator) -> str:
    return fonts[int(rng.integers(0, len(fonts)))]


# --------------------------------------------------------------------------- #
# Negatives: things the extractor can hand to the CNN that are not digits.
# --------------------------------------------------------------------------- #
def _negative_mask(rng: np.random.Generator, font_path: str) -> np.ndarray:
    n = 64
    m = np.zeros((n, n), np.uint8)
    kind = int(rng.integers(0, 5))
    cx, cy = rng.uniform(22, 42, 2)
    if kind == 0:  # short straight stroke, kept away from vertical so it is not a "1"
        ang = np.radians(rng.choice([-1, 1]) * rng.uniform(20, 90))
        half = rng.uniform(0.12, 0.4) * n
        dx, dy = np.sin(ang) * half, -np.cos(ang) * half
        cv2.line(m, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), 255, int(rng.integers(1, 5)))
    elif kind == 1:  # blob / smudge
        cv2.ellipse(m, (int(cx), int(cy)), (int(rng.uniform(4, 14)), int(rng.uniform(4, 14))),
                    float(rng.uniform(0, 180)), 0, 360, 255, -1)
    elif kind == 2:  # cluster of specks
        for _ in range(int(rng.integers(3, 9))):
            x, y = cx + rng.normal(0, 7), cy + rng.normal(0, 7)
            cv2.circle(m, (int(x), int(y)), int(rng.integers(1, 4)), 255, -1)
    elif kind == 3:  # open arc
        a0 = float(rng.uniform(0, 360))
        cv2.ellipse(m, (int(cx), int(cy)), (int(rng.uniform(6, 16)), int(rng.uniform(6, 16))),
                    float(rng.uniform(0, 180)), a0, a0 + float(rng.uniform(60, 200)), 255, int(rng.integers(1, 4)))
    else:  # a digit with a large part cut away
        f = _font_for(font_path, n * rng.uniform(0.45, 0.7))
        im = Image.new("L", (n, n), 0)
        ch = str(int(rng.integers(1, 10)))
        l, t, r, b = f.getbbox(ch)
        ImageDraw.Draw(im).text((n / 2 - (l + r) / 2, n / 2 - (t + b) / 2), ch, fill=255, font=f)
        m = np.asarray(im).copy()
        cut = int(n * rng.uniform(0.3, 0.6))
        side = int(rng.integers(0, 4))
        if side == 0:
            m[:, :cut] = 0
        elif side == 1:
            m[:, n - cut :] = 0
        elif side == 2:
            m[:cut, :] = 0
        else:
            m[n - cut :, :] = 0
    return m


def random_negatives(rng: np.random.Generator, font_path: str, count: int) -> list[np.ndarray]:
    """``count`` normalised 28x28 'not a digit' crops (via the production normaliser)."""
    from sudoku.vision import normalize_digit

    out, tries = [], 0
    while len(out) < count and tries < count * 6:
        tries += 1
        d = normalize_digit(_negative_mask(rng, font_path))
        if d is not None:
            out.append(d)
    return out
