"""Measure the pipeline on a folder of real Sudoku photos (no labels needed).

    python -m training.evaluate PATH_TO_PHOTOS [--limit 300] [--debug-dir DIR]

A misread digit almost always makes a puzzle unsolvable or non-unique, so the
share of photos that solve to exactly one solution is a good proxy for
accuracy. (It is a lower bound on correctness: a wrong but still-unique reading
is possible, just rare.)
"""

from __future__ import annotations

import argparse
import collections
import glob
import os
import random
import time

import cv2

from sudoku import pipeline, vision


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--debug-dir", default=None, help="write failed photos here")
    args = ap.parse_args()

    files = sorted(
        p for ext in ("jpg", "jpeg", "png", "webp") for p in glob.glob(os.path.join(args.folder, f"*.{ext}"))
    )
    random.Random(args.seed).shuffle(files)
    files = files[: args.limit]
    if not files:
        raise SystemExit(f"No images found in {args.folder}")
    if args.debug_dir:
        os.makedirs(args.debug_dir, exist_ok=True)

    counts = collections.Counter()
    givens = []
    t0 = time.time()
    for p in files:
        with open(p, "rb") as f:
            data = f.read()
        try:
            res = pipeline.solve_image(data)
            status = res["status"]
            givens.append(res["givens"])
        except vision.BoardNotFound:
            status = "no_board"
        except vision.ImageError:
            status = "bad_image"
        counts[status] += 1
        if status != "solved" and args.debug_dir:
            cv2.imwrite(os.path.join(args.debug_dir, f"{status}_{os.path.basename(p)}.png"), cv2.imread(p))

    n = len(files)
    print(f"{n} photos in {time.time() - t0:.1f}s ({(time.time() - t0) / n * 1000:.0f} ms each)")
    for k, v in counts.most_common():
        print(f"  {k:10s} {v:4d}  {v / n:6.1%}")
    if givens:
        print(f"  median givens detected: {sorted(givens)[len(givens) // 2]}")


if __name__ == "__main__":
    main()
