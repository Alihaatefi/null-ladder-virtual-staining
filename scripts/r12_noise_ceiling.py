"""A ceiling for the null ladder (NO model inference, NO training).

The ladder has four floors and no top. That leaves 0.891 floating between a known
floor (shape prior 0.688) and an unknown ceiling, which is the exact condition the
paper argues makes a correlation uninterpretable. A reviewer can fairly ask how much
of the remaining 0.109 is even reachable.

Some of it is not, because the target is noisy. Write the real marker map inside the
mask as signal plus additive acquisition noise. If the noise has variance s_n^2 and
the observed map has variance s_obs^2, then even a predictor that recovers the signal
exactly correlates with the OBSERVED map at only

    rho_ceiling = s_signal / s_obs = sqrt(1 - s_n^2 / s_obs^2)

We estimate s_n per cell from the background region the paper already uses for this
purpose (outside ELLIPSE_OUTER_R, where there is no cell and hence no signal; the same
region gives metrics.json r6.bg_std_real_mean = 0.0511), and s_obs per cell from the
real own-marker map inside the Otsu mask. Everything is measured on the per-cell
normalized maps, so it is on the same scale as the reported Pearson.

Two caveats, both stated in the output:
  - It assumes additive, signal-independent noise. Fluorescence noise is partly
    shot noise and grows with intensity, so in-mask noise is likely LARGER than the
    background estimate. That makes this ceiling an over-estimate, which is the
    conservative direction: the true reachable ceiling is at or below what we report.
  - It bounds correlation with the noisy target, which is what the paper scores. It
    is not a bound on recovering the underlying biology.

Reads frozen per-cell tables plus the image planes. Writes nothing under
outputs/paper_recon/ or checkpoints/.

Output -> outputs/ceiling/noise_ceiling.{csv,md}

Run from repo root:  python scripts/paper_recon/r12_noise_ceiling.py
"""
from __future__ import annotations
import os
import sys
import dataclasses
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.dataset import StemCellDataset, build_cell_inventory, load_mask_cache, make_split
from src.transforms import ValTransform
from src.train_stage1 import _build_central_ellipse

PERCELL = "outputs/paper_recon/percell"
OUTDIR = "outputs/ceiling"
OWN = {"a": 0, "o": 1, "n": 2}
IDX2CLS = {0: "a", 1: "n", 2: "o"}


def main():
    cfg0 = Config.default()
    pad = cfg0.PAD if hasattr(cfg0, "PAD") else 64
    outer = _build_central_ellipse(pad, cfg0.ELLIPSE_OUTER_R)
    bg_mask = ~outer                      # background = outside the outer ellipse

    rows = []
    for fold in (0, 1):
        cfg = dataclasses.replace(Config.default(), FOLD=fold)
        cells = build_cell_inventory(cfg)
        masks = load_mask_cache(cfg)
        test = make_split(cells, fold=fold, split="test")
        ds = StemCellDataset(test.reset_index(drop=True), cfg=cfg,
                             transform=ValTransform(cfg), mask_cache=masks)
        loader = DataLoader(ds, batch_size=256, shuffle=False,
                            num_workers=cfg.NUM_WORKERS, pin_memory=False)
        print(f"[fold {fold}] {len(ds):,} test cells", flush=True)
        for b in loader:
            real3 = b["image"][:, 1:4].numpy()
            mask = b["mask"].numpy().astype(bool)
            cidx = b["class_idx"].numpy()
            for i in range(real3.shape[0]):
                cls = IDX2CLS[int(cidx[i])]
                r = real3[i, OWN[cls]]
                m = mask[i]
                if m.sum() < 5:
                    continue
                s_obs = float(r[m].std())
                s_bg = float(r[bg_mask].std())
                rows.append({"fold": fold, "class": cls, "s_obs": s_obs, "s_bg": s_bg})

    df = pd.DataFrame(rows)
    # Per cell: rho_ceiling = sqrt(1 - s_bg^2 / s_obs^2), clipped at 0 where noise
    # estimate exceeds observed variance (very dim cells).
    ratio = np.clip(1.0 - (df["s_bg"] ** 2) / (df["s_obs"] ** 2), 0.0, 1.0)
    df["rho_ceiling"] = np.sqrt(ratio)

    os.makedirs(OUTDIR, exist_ok=True)
    df.to_csv(f"{OUTDIR}/noise_ceiling.csv", index=False)

    ceil_mean = float(df["rho_ceiling"].mean())
    by_cls = df.groupby("class")["rho_ceiling"].mean()
    MODEL, PRIOR = 0.891, 0.688

    lines = ["# Noise ceiling for the null ladder", "",
             f"n = {len(df):,} test cells (both folds). All quantities on the per-cell",
             "normalized maps, so directly comparable with the reported Pearson.", "",
             "| quantity | value |", "|---|---|",
             f"| mean in-mask std of the real own-marker map | {df['s_obs'].mean():.4f} |",
             f"| mean background std (noise estimate) | {df['s_bg'].mean():.4f} |",
             f"| **rho_ceiling** | **{ceil_mean:.3f}** |",
             f"| model | {MODEL:.3f} |",
             f"| shape prior | {PRIOR:.3f} |", "",
             "Per lineage:", "", "| lineage | rho_ceiling |", "|---|---|"]
    for c, v in by_cls.items():
        lines.append(f"| {c} | {v:.3f} |")
    lines += ["", "## Reading", "",
              f"The reachable range is not [{PRIOR:.3f}, 1.000] but roughly "
              f"[{PRIOR:.3f}, {ceil_mean:.3f}].",
              f"The model at {MODEL:.3f} therefore closes "
              f"{(MODEL - PRIOR) / (ceil_mean - PRIOR) * 100:.0f}% of the distance between the",
              "shape-prior floor and the noise ceiling, rather than the "
              f"{(MODEL - PRIOR) / (1.0 - PRIOR) * 100:.0f}% that a ceiling of 1.0 would imply.", "",
              "Caveats, which matter for how hard this number should be pushed:", "",
              "1. It assumes additive, signal-independent noise. Fluorescence noise is partly",
              "   shot noise and grows with intensity, so in-mask noise is probably larger than",
              "   this background estimate and the true ceiling is at or below the value above.",
              "   The direction is conservative: the model is at least as close to the ceiling",
              "   as reported, not further.",
              "2. It bounds correlation with the NOISY target, which is what the paper scores.",
              "   It says nothing about recovering the underlying biology.",
              "3. The background region is signal-free by construction (outside the outer",
              "   ellipse), but it is also outside the cell, so it does not capture any",
              "   cell-dependent component of the noise.", ""]

    with open(f"{OUTDIR}/noise_ceiling.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines[3:14]))
    print(f"\nsaved -> {OUTDIR}/noise_ceiling.csv and .md")


if __name__ == "__main__":
    main()
