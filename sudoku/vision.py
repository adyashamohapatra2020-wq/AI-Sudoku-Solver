"""Classical computer vision: photo -> perspective-corrected board -> 81 digit crops.

Everything here is shared between inference and training-data generation, so
the CNN sees exactly the kind of crops it was trained on.
"""

from __future__ import annotations

import os

# Refuse absurdly large images (decompression bombs) before OpenCV decodes them.
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(60_000_000))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

BOARD = 576  # side of the rectified board in pixels
CELL = BOARD // 9  # 64
DIGIT = 28  # CNN input side
_MIN_INK = 40  # minimum ink pixels (in a 64px cell) to count as a digit
_MIN_HEIGHT = 0.22  # minimum digit height as a fraction of the cell


class ImageError(ValueError):
    """The upload is not a usable image."""


class BoardNotFound(ValueError):
    """No Sudoku grid could be located in the image."""


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
def decode_image(data: bytes, max_side: int = 1280) -> np.ndarray:
    """Decode bytes to a BGR image, downscaled so its longest side <= max_side."""
    if not data:
        raise ImageError("Empty file.")
    arr = np.frombuffer(data, dtype=np.uint8)
    try:
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)  # applies EXIF orientation
    except cv2.error as exc:  # pragma: no cover - depends on OpenCV build
        raise ImageError("Could not decode the image.") from exc
    if img is None:
        raise ImageError("Could not decode the image. Use a JPEG, PNG or WebP photo.")
    h, w = img.shape[:2]
    if min(h, w) < 100:
        raise ImageError("Image is too small to contain a readable puzzle.")
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img


# --------------------------------------------------------------------------- #
# Locating the board
# --------------------------------------------------------------------------- #
def _odd(n: int) -> int:
    n = int(n)
    return n if n % 2 else n + 1


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def _quad_from_contour(contour: np.ndarray) -> np.ndarray | None:
    peri = cv2.arcLength(contour, True)
    for eps in (0.02, 0.03, 0.04, 0.05, 0.07):
        approx = cv2.approxPolyDP(contour, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.04, 0.05, 0.07, 0.09):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return None


def _plausible_quad(quad: np.ndarray, img_area: float) -> bool:
    q = order_corners(quad)
    area = cv2.contourArea(q)
    if area < 0.05 * img_area:
        return False
    sides = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
    if min(sides) < 1 or max(sides) / min(sides) > 2.0:  # roughly square, even in perspective
        return False
    # Interior angles must be reasonably close to right angles.
    for i in range(4):
        a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        cosang = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if abs(cosang) > 0.6:  # > ~53 degrees off a right angle
            return False
    return True


_SCORE_SIDE = 252  # 28 px per cell
MIN_GRID_SCORE = 0.25  # below this, a candidate does not look like a 9x9 grid


def grid_score(gray: np.ndarray, quad: np.ndarray) -> float:
    """How strongly ``quad`` looks like a 9x9 grid (0 = not at all, ~0.8 = clean grid).

    The quad is rectified and the 10 horizontal / 10 vertical lines that a 9x9
    grid must have, at multiples of 1/9, are looked for. A page outline or a
    single 3x3 box fails because its lines do not land on those positions.
    """
    s = _SCORE_SIDE
    dst = np.array([[0, 0], [s, 0], [s, s], [0, s]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(order_corners(quad), dst)
    warped = cv2.warpPerspective(gray, m, (s, s), flags=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(
        cv2.GaussianBlur(warped, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 6
    )
    total = 0.0
    for profile in (ink.mean(axis=1) / 255.0, ink.mean(axis=0) / 255.0):
        hits = []
        for k in range(10):
            p = min(max(int(round(k * s / 9)), 0), s - 1)
            hits.append(profile[max(0, p - 3) : p + 4].max())
        total += float(np.mean(hits)) - float(np.median(profile))
    return total / 2.0


def find_board_corners(img_bgr: np.ndarray) -> np.ndarray | None:
    """Return the 4 grid corners (TL, TR, BR, BL) or None if no grid is found.

    Candidate quadrilaterals come from the outlines of large connected dark
    structures (at two threshold scales). The one that looks most like a 9x9
    grid wins, not simply the biggest, so a white page margin around the grid
    does not hijack the detection.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    img_area = float(h * w)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    best, best_score = None, MIN_GRID_SCORE
    for frac in (40, 20):  # thin/faint lines vs. thick/blurry ones
        block = _odd(max(11, min(h, w) // frac))
        thr = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 4
        )
        thr = cv2.dilate(thr, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(thr, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
        for cnt in contours:
            if cv2.contourArea(cnt) < 0.05 * img_area:
                break
            quad = _quad_from_contour(cnt)
            if quad is None or not _plausible_quad(quad, img_area):
                continue
            score = grid_score(gray, quad)
            if score > best_score:
                best, best_score = quad, score
    return order_corners(best) if best is not None else None


def warp_board(img_bgr: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Perspective-correct the board to a BOARD x BOARD grayscale image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dst = np.array([[0, 0], [BOARD, 0], [BOARD, BOARD], [0, BOARD]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(gray, m, (BOARD, BOARD), flags=cv2.INTER_AREA)


# --------------------------------------------------------------------------- #
# Binarisation and digit extraction
# --------------------------------------------------------------------------- #
def binarize_board(gray: np.ndarray, remove_lines: bool = True) -> np.ndarray:
    """Return a uint8 mask (255 = ink) of a rectified board, grid lines suppressed."""
    side = gray.shape[0]
    cell = side / 9.0
    k = _odd(max(9, round(cell * 0.45)))
    # Estimate the paper (bright background) with a grey closing, then take the
    # darkness relative to it. This removes shadows and uneven lighting.
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    diff = cv2.subtract(bg, gray)
    diff = cv2.GaussianBlur(diff, (3, 3), 0)
    otsu, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(otsu), 22.0)  # floor: don't turn paper noise into ink
    _, ink = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)

    if remove_lines:
        n = max(15, int(cell * 0.85))
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (n, 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, n))
        lines = cv2.bitwise_or(cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk), cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk))
        lines = cv2.dilate(lines, np.ones((3, 3), np.uint8), iterations=1)
        ink = cv2.bitwise_and(ink, cv2.bitwise_not(lines))
    return ink


def extract_digit(cell_ink: np.ndarray) -> np.ndarray | None:
    """Turn one binary cell mask into a centred 28x28 float image, or None if empty."""
    side = cell_ink.shape[0]
    cell = np.ascontiguousarray(cell_ink)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(cell, connectivity=8)
    keep = np.zeros_like(cell)
    scale = (side / CELL) ** 2
    lo, hi = 0.14 * side, 0.86 * side
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        cx, cy = centroids[i]
        # Digits sit in the middle of their cell. Leftover grid-line pieces and
        # spill from neighbouring cells have their centre near the cell border.
        if area < 6 * scale or not (lo <= cx <= hi and lo <= cy <= hi):
            continue
        keep[labels == i] = 255
    return normalize_digit(keep)


def normalize_digit(keep: np.ndarray) -> np.ndarray | None:
    """Crop, scale and centre a binary cell mask into the CNN's 28x28 input.

    Returns None when the mask holds too little ink or is too short to be a digit.
    Shared by inference and by training-negative generation.
    """
    side = keep.shape[0]
    scale = (side / CELL) ** 2
    ys, xs = np.nonzero(keep)
    if len(xs) < _MIN_INK * scale:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    if (y1 - y0) < _MIN_HEIGHT * side:
        return None
    crop = keep[y0:y1, x0:x1]
    ch, cw = crop.shape
    s = 20.0 / max(ch, cw)
    crop = cv2.resize(crop, (max(1, round(cw * s)), max(1, round(ch * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((DIGIT, DIGIT), dtype=np.float32)
    # Centre by centre of mass, as MNIST does.
    ch, cw = crop.shape
    cy, cx = np.nonzero(crop)
    wts = crop[cy, cx].astype(np.float32)
    com_y = float((cy * wts).sum() / wts.sum())
    com_x = float((cx * wts).sum() / wts.sum())
    oy = int(round(DIGIT / 2 - com_y))
    ox = int(round(DIGIT / 2 - com_x))
    oy = min(max(oy, 0), DIGIT - ch)
    ox = min(max(ox, 0), DIGIT - cw)
    out[oy : oy + ch, ox : ox + cw] = crop.astype(np.float32) / 255.0
    return out


def extract_cells(board_gray: np.ndarray) -> list[np.ndarray | None]:
    """81 digit crops (row-major); None where the cell looks empty."""
    ink = binarize_board(board_gray)
    step = board_gray.shape[0] // 9
    return [
        extract_digit(ink[r * step : (r + 1) * step, c * step : (c + 1) * step])
        for r in range(9)
        for c in range(9)
    ]
