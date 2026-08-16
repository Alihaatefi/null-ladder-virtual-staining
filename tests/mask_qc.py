#!/usr/bin/env python
"""Mask QC script: regenerate the mask cache with the new cell_mask algorithm
and produce two diagnostic outputs:

  outputs/mask_qc_coverage.png  -- histogram of foreground coverage across all cells
  outputs/mask_qc_worst20.png   -- BF + mask overlay montage for the 20 worst cells

Run from the project root:
    python tests/mask_qc.py
"""
import sys
sys.path.insert(0, ".")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.config import Config
from src.dataset import build_cell_inventory, precompute_masks, load_gray, cell_mask

cfg   = Config.default()
cells = build_cell_inventory(cfg)

# ── 1. Regenerate mask cache ──────────────────────────────────────────────────
print("Regenerating mask cache with background-deviation algorithm ...")
masks = precompute_masks(cfg, cells)

# ── 2. Collect per-cell stats ─────────────────────────────────────────────────
coverages  = np.empty(len(masks), dtype=np.float32)
ok_flags   = np.empty(len(masks), dtype=bool)
keys_list  = list(masks.keys())

for i, key in enumerate(keys_list):
    m, ok = masks[key]
    coverages[i] = m.sum() / m.size
    ok_flags[i]  = ok

n_total  = len(masks)
n_bad    = int((~ok_flags).sum())
median_c = float(np.median(coverages))

print(f"\nMedian coverage : {median_c * 100:.1f} %")
print(f"mask_ok=False   : {n_bad / n_total * 100:.2f} % of cells  ({n_bad} / {n_total})")

# Break down by failure mode (a cell may fail more than one check)
low_mask    = coverages < cfg.MASK_COV_LO
high_mask   = coverages > cfg.MASK_COV_HI
tiny_mask   = np.array([masks[k][0].sum() < cfg.MASK_MIN_AREA for k in keys_list], dtype=bool)

# Border check: load the actual mask from cache
border_mask = np.array([
    (lambda m: m[0,:].any() or m[-1,:].any() or m[:,0].any() or m[:,-1].any())(masks[k][0])
    for k in keys_list
], dtype=bool)

print(f"  low  (<{cfg.MASK_COV_LO * 100:.0f}%)     : {low_mask.sum():6d}")
print(f"  high (>{cfg.MASK_COV_HI * 100:.0f}%)    : {high_mask.sum():6d}")
print(f"  tiny (<{cfg.MASK_MIN_AREA}px)    : {tiny_mask.sum():6d}")
print(f"  border touch      : {border_mask.sum():6d}")

# ── 3. Coverage histogram ─────────────────────────────────────────────────────
cfg.outputs_dir.mkdir(parents=True, exist_ok=True)
hist_path = cfg.outputs_dir / "mask_qc_coverage.png"

fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(coverages, bins=100, color="steelblue", edgecolor="none", alpha=0.8)
ax.axvline(cfg.MASK_COV_LO, color="crimson",  linestyle="--", linewidth=1.5,
           label=f"COV_LO = {cfg.MASK_COV_LO}")
ax.axvline(cfg.MASK_COV_HI, color="darkorange", linestyle="--", linewidth=1.5,
           label=f"COV_HI = {cfg.MASK_COV_HI}")
ax.set_xlabel("Foreground coverage (fraction of image)")
ax.set_ylabel("Cell count")
ax.set_title(f"Mask coverage distribution  (n={n_total:,}  |  "
             f"median={median_c*100:.1f}%  |  bad={n_bad/n_total*100:.1f}%)")
ax.legend()
fig.tight_layout()
fig.savefig(hist_path, dpi=150)
plt.close(fig)
print(f"\nSaved {hist_path}")

# ── 4. Worst-20 montage ───────────────────────────────────────────────────────
montage_path = cfg.outputs_dir / "mask_qc_worst20.png"
NCOLS, NROWS = 4, 5  # 20 panels

order      = np.argsort(coverages)        # ascending coverage
worst_keys = [keys_list[i] for i in order[:NCOLS * NROWS]]

# Build a lookup from key -> row in cells DataFrame for the BF path
cells["_key"] = (
    cells["class"].astype(str) + "_" +
    cells["time_label"].astype(str) + "_" +
    cells["sample"].astype(str) + "_" +
    cells["cell_id"].astype(str)
)
key_to_bf = dict(zip(cells["_key"], cells["bf_path"]))

fig, axes = plt.subplots(NROWS, NCOLS, figsize=(NCOLS * 3, NROWS * 3))
for ax, key in zip(axes.flat, worst_keys):
    mask, ok   = masks[key]
    bf_path    = key_to_bf.get(key)
    gray       = load_gray(bf_path) if bf_path else np.zeros_like(mask, dtype=np.uint8)
    cov_pct    = mask.sum() / mask.size * 100.0

    # Composite: BF as grey background, mask as semi-transparent red overlay
    rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32) / 255.0
    overlay = rgb.copy()
    overlay[mask, 0] = np.clip(overlay[mask, 0] * 0.5 + 0.5, 0, 1)
    overlay[mask, 1] = overlay[mask, 1] * 0.4
    overlay[mask, 2] = overlay[mask, 2] * 0.4

    ax.imshow(overlay, interpolation="nearest")
    ax.set_title(f"{cov_pct:.1f}%  ok={ok}", fontsize=7, pad=2)
    ax.axis("off")

# Hide any unused axes (shouldn't be any for 4x5)
for ax in axes.flat[len(worst_keys):]:
    ax.axis("off")

fig.suptitle("20 lowest-coverage cells  (BF + mask overlay)", fontsize=11, y=1.01)
fig.tight_layout()
fig.savefig(montage_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved {montage_path}")
print("\nmask_qc.py: DONE")
