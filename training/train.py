"""Train the digit CNN on synthetic Sudoku photos and export NumPy weights.

    python -m training.train                 # defaults, a few minutes on a laptop CPU
    python -m training.train --boards 600 --epochs 4     # quick smoke run

Needs: pip install -r requirements-train.txt
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

from sudoku.classifier import DEFAULT_WEIGHTS, DigitClassifier

from . import data, synth


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boards", type=int, default=3000, help="synthetic boards to render")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fonts", default=None, help="directory of .ttf/.otf files (default: system fonts)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=str(DEFAULT_WEIGHTS))
    args = ap.parse_args()

    fonts = synth.usable_fonts(args.fonts)
    print(f"{len(fonts)} usable fonts", flush=True)

    t0 = time.time()
    X, y, b, st = data.build(args.boards, args.seed, fonts, args.workers)
    print(f"data: {len(y)} crops from {args.boards} boards in {time.time() - t0:.0f}s; {st}")
    print(f"  board detection rate {st['detected'] / st['boards']:.1%}, "
          f"digit extraction rate {st['digits_extracted'] / max(1, st['digits']):.1%}, "
          f"noise crops {st['noise_crops']}, synthetic negatives {st['synthetic_negatives']}")
    print("  class counts:", np.bincount(y, minlength=10).tolist(), flush=True)

    import torch  # imported here so data workers never load it
    import torch.nn.functional as F

    from .model import Net, augment, export

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # Hold out whole boards for validation.
    val_boards = set(rng.choice(args.boards, size=max(1, args.boards // 10), replace=False).tolist())
    is_val = np.array([bb in val_boards for bb in b])
    Xt, yt = torch.from_numpy(X[~is_val])[:, None], torch.from_numpy(y[~is_val])
    Xv, yv = torch.from_numpy(X[is_val])[:, None], torch.from_numpy(y[is_val])

    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = args.epochs * ((len(yt) + 127) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(yt))
        tot_loss = 0.0
        for i in range(0, len(perm), 128):
            idx = perm[i : i + 128]
            xb = Xt[idx]
            xb = torch.where(torch.rand(len(idx), 1, 1, 1) < 0.7, augment(xb), xb)
            loss = F.cross_entropy(model(xb), yt[idx], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            pred = model(Xv).argmax(1)
        acc = (pred == yv).float().mean().item()
        print(f"epoch {ep + 1:2d}/{args.epochs}  loss {tot_loss / len(yt):.4f}  val acc {acc:.4f}", flush=True)

    model.eval()
    with torch.no_grad():
        pred = model(Xv).argmax(1)
    print("per-class val accuracy:")
    for c in range(10):
        m = yv == c
        if m.any():
            print(f"  {c}: {(pred[m] == c).float().mean().item():.4f}  (n={int(m.sum())})")

    export(model, args.out)
    print("wrote", args.out, f"({os.path.getsize(args.out) / 1024:.0f} KB)")

    # The shipped NumPy forward pass must match PyTorch.
    clf = DigitClassifier(args.out)
    sample = Xv[:256, 0].numpy()
    with torch.no_grad():
        ref = F.softmax(model(Xv[:256]), 1).numpy()
    err = float(np.abs(clf.predict_proba(sample) - ref).max())
    print(f"numpy vs torch max prob diff: {err:.2e}")
    assert err < 1e-4, "NumPy inference does not match PyTorch"


if __name__ == "__main__":
    main()
