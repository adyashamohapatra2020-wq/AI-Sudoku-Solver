"""Digit classifier inference in plain NumPy.

The network is trained with PyTorch (see ``training/``) and exported to a small
``.npz`` file, so running the web app needs neither TensorFlow nor PyTorch.

Classes: 0 = "not a digit" (noise / stray grid-line pieces), 1..9 = the digit.
Architecture (must match training/train.py):

    conv3x3(1->16)+ReLU -> maxpool2 -> conv3x3(16->32)+ReLU -> maxpool2
    -> flatten(32*7*7) -> dense(64)+ReLU -> dense(10)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

DEFAULT_WEIGHTS = Path(__file__).parent / "weights" / "digit_cnn.npz"
_KEYS = ("conv1_w", "conv1_b", "conv2_w", "conv2_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b")


def _conv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """x: (N,Cin,H,W), w: (Cout,Cin,3,3), 'same' padding, stride 1."""
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    win = sliding_window_view(xp, (3, 3), axis=(2, 3))  # N,Cin,H,W,3,3
    out = np.einsum("nchwij,ocij->nohw", win, w, optimize=True)
    return out + b[None, :, None, None]


def _maxpool2(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class DigitClassifier:
    def __init__(self, weights_path: Path | str = DEFAULT_WEIGHTS):
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Digit model weights not found at {path}. "
                "Run `python -m training.train` to create them."
            )
        with np.load(path) as z:
            missing = [k for k in _KEYS if k not in z]
            if missing:
                raise ValueError(f"Weights file {path} is missing arrays: {missing}")
            self.p = {k: z[k].astype(np.float32) for k in _KEYS}

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        """batch: (N,28,28) floats in [0,1] -> (N,10) class probabilities."""
        x = np.asarray(batch, dtype=np.float32).reshape(-1, 1, 28, 28)
        p = self.p
        x = np.maximum(_conv3x3(x, p["conv1_w"], p["conv1_b"]), 0)
        x = _maxpool2(x)
        x = np.maximum(_conv3x3(x, p["conv2_w"], p["conv2_b"]), 0)
        x = _maxpool2(x)
        x = x.reshape(x.shape[0], -1)
        x = np.maximum(x @ p["fc1_w"].T + p["fc1_b"], 0)
        return _softmax(x @ p["fc2_w"].T + p["fc2_b"])

    def predict(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (digits, confidences); digit 0 means 'not a digit'."""
        proba = self.predict_proba(batch)
        idx = proba.argmax(axis=1)
        return idx, proba[np.arange(len(idx)), idx]
