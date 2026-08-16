#!/usr/bin/env python
"""Smoke test for src/dataset.py.

Run from the project root:
    python tests/smoke_dataset.py
"""
import random
import sys

sys.path.insert(0, ".")

import cv2
import numpy as np

from src.config import Config
from src.dataset import build_cell_inventory, make_split, StemCellDataset

cfg = Config.default()

# ── 1. Build / load inventory ────────────────────────────────────────────────
print("=" * 60)
print("1. Inventory")
cells = build_cell_inventory(cfg)
print(f"   total cells : {len(cells)}")
print(f"   columns     : {cells.columns.tolist()}")
assert len(cells) == 120_924, f"Expected 120 924 cells, got {len(cells)}"

# ── 2. Channel verification (3-channel → grayscale claim) ────────────────────
print()
print("2. Channel verification")
sample_path = cells["bf_path"].iloc[0]
bgr  = cv2.imread(str(sample_path))
gray = cv2.imread(str(sample_path), cv2.IMREAD_GRAYSCALE)
identical = (
    np.array_equal(bgr[:, :, 0], bgr[:, :, 1]) and
    np.array_equal(bgr[:, :, 1], bgr[:, :, 2])
)
max_diff = int(np.max(np.abs(bgr[:, :, 0].astype(np.int16) -
                              bgr[:, :, 2].astype(np.int16))))
print(f"   file         : {sample_path.split(chr(92))[-1]}")
print(f"   BGR shape    : {bgr.shape}")
print(f"   gray shape   : {gray.shape}")
print(f"   ch identical : {identical}  (max diff = {max_diff})")
print(f"   -> IMREAD_GRAYSCALE is {'SAFE' if identical else 'NOT SAFE -- revise load_gray!'}")
assert identical, "FAIL: channels are not identical"

# ── 3. Sample-level split invariants ─────────────────────────────────────────
print()
print("3. Split invariants")
for fold in (0, 1):
    tr = make_split(cells, fold, "train")
    te = make_split(cells, fold, "test")
    tr_samples = sorted(tr["sample"].unique().tolist())
    te_samples = sorted(te["sample"].unique().tolist())
    print(f"   fold {fold}: train={len(tr):6d} (sample{tr_samples})  "
          f"test={len(te):6d} (sample{te_samples})")
    assert len(tr) + len(te) == len(cells), "train+test != total"
    assert set(tr["sample"].unique()).isdisjoint(set(te["sample"].unique())), \
        "sample leakage between train and test!"

# Verify fold 0 train = sample 1, fold 1 train = sample 2
assert sorted(make_split(cells, 0, "train")["sample"].unique()) == [1]
assert sorted(make_split(cells, 0, "test") ["sample"].unique()) == [2]
assert sorted(make_split(cells, 1, "train")["sample"].unique()) == [2]
assert sorted(make_split(cells, 1, "test") ["sample"].unique()) == [1]
print("   OK: fold assignments correct")

# ── 4. Per-class split counts (fold 0) ───────────────────────────────────────
print()
print("4. Per-class cell counts (fold 0)")
for split_name in ("train", "test"):
    df = make_split(cells, 0, split_name)
    print(f"   {split_name}:")
    for cls_name, grp in df.groupby("class_name"):
        print(f"     {cls_name}: {len(grp)}")

# ── 5. Eight random cells from fold-0 train ──────────────────────────────────
print()
print("5. Eight random cells (fold 0 train)")
train_df = make_split(cells, fold=0, split="train")
ds = StemCellDataset(train_df, cfg=cfg)
rng = random.Random(42)
indices = rng.sample(range(len(ds)), 8)
for i in indices:
    s = ds[i]
    img = s["image"].numpy()
    msk = s["mask"].numpy()
    cov = msk.mean() * 100.0
    print(
        f"   [{i:6d}]  shape={tuple(img.shape)}"
        f"  range=[{img.min():.3f},{img.max():.3f}]"
        f"  mask={cov:4.1f}%  ok={s['mask_ok']}"
        f"  {s['class_name']:<20s}  t={s['time_label']}  sample={s['sample']}"
    )
    assert img.shape[0] == 4,             "expected 4 channels"
    assert img.dtype == np.float32,       "expected float32"
    assert 0.0 <= img.min(),              "pixel below 0"
    assert img.max() <= 1.0,             "pixel above 1"
    assert msk.dtype == bool,             "mask should be bool"
    assert isinstance(s["mask_ok"], bool), "mask_ok should be bool"
    assert s["sample"] == 1,             "fold 0 train must be sample 1 only"

print()
print("smoke_dataset.py: PASSED")
