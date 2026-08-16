#!/usr/bin/env python
"""Smoke test for src/model.py (the virtual stainer).

Run from the project root:
    python tests/smoke_model.py

Checks:
  1. Forward on a [B=4, 1, 64, 64] dummy batch returns staining [4, 3, 64, 64] in [0, 1].
  2. Total parameter count is printed and asserted < 10 M.
  3. Backward through a dummy L1 staining loss completes and gradients flow.
  4. freeze_decoder_for_ablation() stops decoder gradients; unfreeze_all() restores them.
"""
import sys
sys.path.insert(0, ".")

import torch

from src.config import Config
from src.model import StemCellNet

cfg = Config.default()

print("=" * 60)
print("1. Forward pass on dummy batch [4, 1, 64, 64]")
net = StemCellNet(cfg)
net.eval()
x = torch.randn(4, 1, 64, 64)
with torch.no_grad():
    out = net(x)
assert tuple(out["staining"].shape) == (4, 3, 64, 64), f"staining shape: {out['staining'].shape}"
assert out["staining"].min() >= 0.0 and out["staining"].max() <= 1.0, "staining not in [0, 1]"
print(f"   staining: {tuple(out['staining'].shape)}  range "
      f"[{out['staining'].min():.3f}, {out['staining'].max():.3f}]")
print("   OK")

print("=" * 60)
print("2. Parameter count")
n_params = sum(p.numel() for p in net.parameters())
print(f"   trainable params: {n_params:,}")
assert n_params < 10_000_000, "model larger than expected"
print("   OK: < 10 M")

print("=" * 60)
print("3. Backward pass through a dummy L1 staining loss")
net.train()
pred = net(torch.randn(4, 1, 64, 64))["staining"]
loss = (pred - torch.rand(4, 3, 64, 64)).abs().mean()
loss.backward()
assert any(p.grad is not None for p in net.decoder.parameters()), "no decoder gradient"
print(f"   loss = {loss.item():.4f}; gradients flow")
print("   OK")

print("=" * 60)
print("4. freeze / unfreeze decoder")
net.freeze_decoder_for_ablation()
assert all(not p.requires_grad for p in net.decoder.parameters()), "decoder not frozen"
net.unfreeze_all()
assert all(p.requires_grad for p in net.parameters()), "params not all unfrozen"
print("   OK")

print("=" * 60)
print("ALL SMOKE CHECKS PASSED")
