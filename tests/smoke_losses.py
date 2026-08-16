#!/usr/bin/env python
"""Smoke test for src/losses.py (StainingLoss).

Run from the project root:
    python tests/smoke_losses.py

Checks the reconstruction objective (soft-weighted L1 + (1 - SSIM) + (1 - Pearson)):
forward returns a finite scalar, gradients flow to the prediction, and a perfect
prediction does not score worse than a random one.
"""
import sys
sys.path.insert(0, ".")

import torch

from src.config import Config
from src.losses import StainingLoss

cfg = Config.default()

print("=" * 60)
print("StainingLoss forward + backward")
loss_fn = StainingLoss(
    l1_w=cfg.STAINING_L1_W,
    ssim_w=cfg.STAINING_SSIM_W,
    pearson_w=cfg.STAINING_PEARSON_W,
    bg_weight=cfg.STAINING_BG_WEIGHT,
)

pred   = torch.rand(4, 3, 64, 64, requires_grad=True)
target = torch.rand(4, 3, 64, 64)
mask   = torch.zeros(4, 1, 64, 64, dtype=torch.bool)
mask[:, :, 20:44, 20:44] = True   # central foreground

loss = loss_fn(pred, target, mask)
assert loss.dim() == 0, "loss should be a scalar"
assert torch.isfinite(loss), "loss is not finite"
loss.backward()
assert pred.grad is not None, "no gradient to pred"
print(f"   loss = {loss.item():.4f}; finite; gradients flow")

with torch.no_grad():
    perfect = loss_fn(target, target, mask)
print(f"   loss(perfect) = {perfect.item():.4f}  <=  loss(random) = {loss.item():.4f}")
assert perfect.item() <= loss.item(), "perfect prediction should not score worse"

print("=" * 60)
print("ALL SMOKE CHECKS PASSED")
