"""PyTorch model + helpers. Imported lazily by train.py so that data-generation
worker processes (which re-import the main module on Windows) stay light."""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    """Must stay in sync with sudoku/classifier.py."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = self.drop(F.relu(self.fc1(x.flatten(1))))
        return self.fc2(x)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Small random affine jitter (shift, scale, rotation, shear) on a batch."""
    n = x.shape[0]
    ang = (torch.rand(n) - 0.5) * 2 * np.radians(8)
    sc = 1 + (torch.rand(n) - 0.5) * 0.24
    sh = (torch.rand(n) - 0.5) * 0.2
    tx, ty = (torch.rand(n) - 0.5) * 0.18, (torch.rand(n) - 0.5) * 0.18
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin + sh, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


def export(model: Net, path: str) -> None:
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        conv1_w=sd["conv1.weight"], conv1_b=sd["conv1.bias"],
        conv2_w=sd["conv2.weight"], conv2_b=sd["conv2.bias"],
        fc1_w=sd["fc1.weight"], fc1_b=sd["fc1.bias"],
        fc2_w=sd["fc2.weight"], fc2_b=sd["fc2.bias"],
    )
