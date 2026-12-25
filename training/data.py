"""Build the digit-crop training set by pushing synthetic photos through the real pipeline."""

from __future__ import annotations

import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sudoku import vision

from . import synth

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
NEGATIVES_PER_BOARD = 8  # synthetic "not a digit" crops added per board


def _code_hash() -> str:
    """Cache key that changes whenever the extraction or rendering code changes."""
    h = hashlib.sha1()
    root = os.path.dirname(os.path.dirname(__file__))
    for rel in ("sudoku/vision.py", "training/synth.py", "training/data.py"):
        with open(os.path.join(root, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:8]


def board_samples(seed: int, fonts: list[str]):
    """One synthetic photo -> (crops, labels, stats) using the production extraction code."""
    rng = np.random.default_rng(seed)
    grid = synth.random_grid(rng)
    font = synth.sample_fonts(fonts, rng)
    img, true_corners = synth.render_photo(grid, rng, font, out_size=600)

    found = vision.find_board_corners(img)
    side = float(np.linalg.norm(true_corners[0] - true_corners[1]))
    detected = found is not None and float(np.abs(found - true_corners).max()) < 0.04 * max(side, 1.0)
    # Only train on well-aligned boards; mis-detections would label the wrong cells.
    corners = found if detected else None
    stats = {"boards": 1, "detected": int(detected), "cells": 0, "digits": 0, "digits_extracted": 0,
             "noise_crops": 0, "synthetic_negatives": 0}
    if corners is None:
        return np.zeros((0, 28, 28), np.float32), np.zeros(0, np.int64), stats

    board = vision.warp_board(img, corners)
    cells = vision.extract_cells(board)
    xs, ys = [], []
    for i, crop in enumerate(cells):
        truth = int(grid[i // 9, i % 9])
        stats["cells"] += 1
        if truth:
            stats["digits"] += 1
        if crop is None:
            continue
        if truth:
            stats["digits_extracted"] += 1
        else:
            stats["noise_crops"] += 1
        xs.append(crop)
        ys.append(truth)  # 0 for an empty cell that still produced a crop
    for neg in synth.random_negatives(rng, font, NEGATIVES_PER_BOARD):
        xs.append(neg)
        ys.append(0)
        stats["synthetic_negatives"] += 1
    if not xs:
        return np.zeros((0, 28, 28), np.float32), np.zeros(0, np.int64), stats
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64), stats


def _worker(args):
    seed, fonts = args
    return board_samples(seed, fonts)


def build(n_boards: int, seed: int, fonts: list[str], workers: int | None = None, tag: str = "train"):
    """Generate (or load cached) crops. Returns X (N,28,28), y (N,), board_id (N,), stats."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{tag}_{n_boards}_{seed}_{len(fonts)}_{_code_hash()}.npz")
    if os.path.isfile(path):
        z = np.load(path)
        return z["x"], z["y"], z["b"], {k[2:]: int(z[k]) for k in z.files if k.startswith("s_")}

    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    t0 = time.time()
    seeds = [(seed * 1_000_003 + i, fonts) for i in range(n_boards)]
    X, Y, B = [], [], []
    tot: dict = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (x, y, st) in enumerate(ex.map(_worker, seeds, chunksize=16)):
            X.append(x)
            Y.append(y)
            B.append(np.full(len(y), i, dtype=np.int32))
            for k, v in st.items():
                tot[k] = tot.get(k, 0) + v
            if (i + 1) % 250 == 0:
                print(f"  generated {i + 1}/{n_boards} boards ({time.time() - t0:.0f}s)", flush=True)
    X, Y, B = np.concatenate(X), np.concatenate(Y), np.concatenate(B)
    np.savez_compressed(path, x=X, y=Y, b=B, **{f"s_{k}": v for k, v in tot.items()})
    return X, Y, B, tot
