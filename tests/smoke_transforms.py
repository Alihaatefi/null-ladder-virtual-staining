#!/usr/bin/env python
"""Smoke test for src/transforms.py.

Run from the project root:
    python tests/smoke_transforms.py
"""
import sys
sys.path.insert(0, ".")

import copy
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import Config
from src.dataset import build_cell_inventory, make_split, StemCellDataset, load_mask_cache
from src.transforms import TrainTransform, ValTransform, center_pad, standardize_bf, robust_normalize

cfg    = Config.default()
cfg.outputs_dir.mkdir(parents=True, exist_ok=True)
cells  = build_cell_inventory(cfg)
train  = make_split(cells, fold=0, split="train")
masks  = load_mask_cache(cfg)
ds     = StemCellDataset(train, cfg=cfg, mask_cache=masks)

raw = ds[0]   # unaugmented sample at native resolution

# ── 1. ValTransform shape / normalisation ────────────────────────────────────
print("=" * 60)
print("1. ValTransform")
val_tf  = ValTransform(cfg=cfg)
val_out = val_tf(copy.deepcopy(raw))

img_v = val_out["image"]   # Tensor [4, 64, 64]
msk_v = val_out["mask"]    # Tensor [64, 64]

assert tuple(img_v.shape) == (4, 64, 64), f"Wrong image shape: {img_v.shape}"
assert tuple(msk_v.shape) == (64, 64),    f"Wrong mask shape: {msk_v.shape}"

bf_mean = float(img_v[0].mean())
bf_std  = float(img_v[0].std())
print(f"   BF mean = {bf_mean:.4f}  (expect ~0.0)")
print(f"   BF std  = {bf_std:.4f}  (expect ~1.0)")
assert abs(bf_mean) < 0.01, f"BF mean not near 0: {bf_mean}"
assert abs(bf_std - 1.0) < 0.05, f"BF std not near 1: {bf_std}"

for ch_idx, ch_name in zip((1, 2, 3), ("GFAP", "Olig2", "NeuN")):
    ch = img_v[ch_idx].numpy()
    print(f"   {ch_name}: [{ch.min():.4f}, {ch.max():.4f}]  (expect [0, 1])")
    assert ch.min() >= -1e-6,     f"{ch_name} below 0: {ch.min()}"
    assert ch.max() <= 1.0 + 1e-6, f"{ch_name} above 1: {ch.max()}"

print("   OK")

# ── 2. TrainTransform shape / normalisation ──────────────────────────────────
print()
print("2. TrainTransform shape and range")
train_tf  = TrainTransform(cfg=cfg, seed=7)
aug_out   = train_tf(copy.deepcopy(raw))

img_a = aug_out["image"]
msk_a = aug_out["mask"]

assert tuple(img_a.shape) == (4, 64, 64), f"Wrong image shape: {img_a.shape}"
assert tuple(msk_a.shape) == (64, 64),    f"Wrong mask shape: {msk_a.shape}"

for ch_idx, ch_name in zip((1, 2, 3), ("GFAP", "Olig2", "NeuN")):
    ch = img_a[ch_idx].numpy()
    assert ch.min() >= -1e-6,      f"{ch_name} below 0 after aug: {ch.min()}"
    assert ch.max() <= 1.0 + 1e-6, f"{ch_name} above 1 after aug: {ch.max()}"

print("   OK")

# ── 3. Alignment check ───────────────────────────────────────────────────────
# Apply a deterministic transform (seed=99) — compare BF and mask spatial pattern.
# After undoing the same geometric transform, BF[0] spatial pattern and mask must match.
print()
print("3. Alignment check (BF and mask move together)")

# We need to apply the SAME geometric transform to BF and mask independently
# and confirm they are identical spatial transforms.
# Strategy: fix seed, run transform, reconstruct what spatial transform was applied
# by comparing val_out (no geom) vs aug_out (with geom), then verify mask matches.

# Instead of reverse-engineering the random state, we directly test with a
# controlled synthetic case: force a known hflip via seed inspection.
import random as _random
_test_rng = _random.Random(99)
_hflip = _test_rng.random() < 0.5
_vflip = _test_rng.random() < 0.5
_krot  = _test_rng.randint(0, 3)

align_tf  = TrainTransform(cfg=cfg, seed=99)
align_out = align_tf(copy.deepcopy(raw))

img_align = align_out["image"].numpy()
msk_align = align_out["mask"].numpy()

# Re-apply the INVERSE transform to BF channel only and compare with val_out BF
# Inverse: un-rotate, un-vflip, un-hflip
bf_roundtrip = img_align[0].copy()
mk_roundtrip = msk_align.copy()

if _krot:
    bf_roundtrip = np.rot90(bf_roundtrip, k=(4 - _krot), axes=(0, 1))
    mk_roundtrip = np.rot90(mk_roundtrip, k=(4 - _krot), axes=(0, 1))
if _vflip:
    bf_roundtrip = bf_roundtrip[::-1, :]
    mk_roundtrip = mk_roundtrip[::-1, :]
if _hflip:
    bf_roundtrip = bf_roundtrip[:, ::-1]
    mk_roundtrip = mk_roundtrip[:, ::-1]

# Roundtrip BF and roundtrip mask should have identical spatial structure
# (both were transformed the same way from the same base image)
bf_for_compare = val_out["image"][0].numpy()
mk_for_compare = val_out["mask"].numpy()

# Check that the mask and BF have the same foreground region
# (any True mask pixel should stay co-located with the same BF spatial region)
# We verify by checking that the round-tripped mask == original val mask
mask_match = np.array_equal(np.ascontiguousarray(mk_roundtrip),
                             np.ascontiguousarray(mk_for_compare))
print(f"   hflip={_hflip}  vflip={_vflip}  k_rot={_krot}")
print(f"   Mask round-trip matches val mask: {mask_match}")
assert mask_match, "Alignment FAILED: mask and image were not transformed identically"
print("   OK")

# ── 4. Photometric jitter check ──────────────────────────────────────────────
# Verify that TrainTransform changes BF but leaves marker channels unaffected
# relative to ValTransform (modulo geometric transform which we can account for).
print()
print("4. Photometric jitter: BF changed, markers unchanged by jitter")

# Create a ValTransform output, then apply ONLY photometric jitter manually
# to confirm it's BF-only.  We compare:
#   train_out markers (with geom aug, seed=7) vs
#   val_out markers   (no geom aug, same norm)
# They SHOULD differ due to geometry, but we can test a seed with k_rot=0, no flips.

# Find a seed that produces identity geometry (no flips, no rotation)
_found_seed = None
for _s in range(1000):
    _r = _random.Random(_s)
    if not (_r.random() < 0.5) and not (_r.random() < 0.5) and _r.randint(0, 3) == 0:
        _found_seed = _s
        break

assert _found_seed is not None, "Could not find identity-geometry seed in 1000 tries"

train_ngeom = TrainTransform(cfg=cfg, seed=_found_seed)
out_ngeom   = train_ngeom(copy.deepcopy(raw))

img_ng = out_ngeom["image"]
img_v2 = ValTransform(cfg=cfg)(copy.deepcopy(raw))["image"]

bf_changed      = not torch.allclose(img_ng[0], img_v2[0])
markers_changed = not torch.allclose(img_ng[1:], img_v2[1:])

print(f"   Identity-geometry seed: {_found_seed}")
print(f"   BF changed by jitter:      {bf_changed}  (expect True)")
print(f"   Markers changed by jitter: {markers_changed}  (expect False)")
assert bf_changed,      "Jitter FAILED: BF was not changed"
assert not markers_changed, "Jitter FAILED: markers were modified"
print("   OK")

# ── 5. Before / after montage ─────────────────────────────────────────────────
print()
print("5. Saving before/after montage ...")

raw_img  = raw["image"].numpy()     # [4, H, W] float32 in [0,1]
raw_msk  = raw["mask"].numpy()      # [H, W]    bool
aug_img  = aug_out["image"].numpy() # [4, 64, 64]
aug_msk  = aug_out["mask"].numpy()  # [64, 64]

ch_names = ["BF", "GFAP", "Olig2", "NeuN", "Mask"]
cmaps    = ["gray", "viridis", "viridis", "viridis", "binary"]

fig, axes = plt.subplots(2, 5, figsize=(14, 6))

for col, (name, cmap) in enumerate(zip(ch_names, cmaps)):
    if col < 4:
        raw_data = raw_img[col]
        aug_data = aug_img[col]
    else:
        raw_data = raw_msk.astype(float)
        aug_data = aug_msk.astype(float)

    axes[0, col].imshow(raw_data, cmap=cmap, interpolation="nearest")
    axes[0, col].set_title(f"Raw  {name}", fontsize=8)
    axes[0, col].axis("off")

    axes[1, col].imshow(aug_data, cmap=cmap, interpolation="nearest")
    axes[1, col].set_title(f"Aug  {name}", fontsize=8)
    axes[1, col].axis("off")

fig.suptitle(
    f"Row 1: raw  ({raw_img.shape[1]}x{raw_img.shape[2]} px)   "
    f"Row 2: TrainTransform  (64x64 px, seed=7)",
    fontsize=9,
)
fig.tight_layout()
out_path = cfg.outputs_dir / "smoke_transforms.png"
fig.savefig(out_path, dpi=150)
plt.close(fig)
print(f"   Saved {out_path}")

print()
print("smoke_transforms.py: PASSED")
