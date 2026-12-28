"""Every other per-cell quantity of the paper on the 120,924 training/test cells.

`src/null_ladder.py` scores the ladder itself (data/ladder_scores.pkl.gz). This script adds
what the remaining tables and paragraphs are computed from, for the paper's network and the
same cells and partners, and writes data/percell/cells.csv.gz:

    matched_*, shuffled_*          signed r in the intersection and the union of the two masks
    n_inter, n_union               pixels of the two regions
    prior_s1 ... prior_s4          signed r of the shape prior at six blur widths
    iou{50,75,90}_{model,prior,shuffled}   overlap of the top pixels, each map thresholded at
                                   its own within-mask percentile
    s_obs, s_bg                    in-mask and background SD of the real map; the noise ceiling
                                   of a cell is sqrt(1 - s_bg^2 / s_obs^2), clipped to [0, 1]
    bg_sd_pred, hf_real, hf_pred   background SD of the prediction; share of the radial power
                                   spectrum above half the largest radius
    mean_real, mean_pred           mean in-mask intensity of the own marker
    real_gfap_olig2, ...           signed r between the cell's own real maps
    prior_olig2                    shape prior against the real Olig2 map
    ambiguous                      share of in-mask pixels whose false color has a second,
                                   different marker triplet (tolerance 0.10)
    bf_mean ... bf_p95             in-mask brightfield statistics at native resolution

Run from the repository root, after `python -m analyses.prepare`:
    python -m analyses.cells [--out data/percell] [--max-cells N]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyses.shared import (OWN, ROOT, SIGMA, SIGMAS, Cells, background, blur, device, main_net, masked_mean,
                             masked_r, masked_std, noise_ceiling, tensor, write_table)
from src.null_ladder import build_shuffled_pairs

QUANTILES = (0.50, 0.75, 0.90)
TOLERANCE = 0.10
BF = ["bf_mean", "bf_std", "bf_p5", "bf_p25", "bf_p50", "bf_p75", "bf_p95"]


def top_set(a: torch.Tensor, m: torch.Tensor, q: float) -> torch.Tensor:
    """Pixels of m at or above the within-mask q quantile of a."""
    v = torch.where(m, a.double(), torch.full_like(a, float("nan"), dtype=torch.float64)).flatten(1)
    t = torch.nanquantile(v, q, dim=1).view(-1, 1, 1)
    return m & (a.double() >= t)


def iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a & b).sum((1, 2)).double() / (a | b).sum((1, 2)).double()


def high_frequency_share(a: torch.Tensor) -> torch.Tensor:
    """Share of the radially averaged power spectrum above half of the largest radius."""
    size = a.shape[-1]
    y, x = np.indices((size, size))
    radius = np.sqrt((x - size / 2) ** 2 + (y - size / 2) ** 2).round().astype(np.int64)
    n_bins = int(radius.max()) + 1
    index = torch.as_tensor(radius.ravel(), device=a.device)
    power = torch.fft.fftshift(torch.fft.fft2(a.double()), dim=(-2, -1)).abs().pow(2).flatten(1)
    total = torch.zeros((len(a), n_bins), dtype=torch.float64, device=a.device).index_add_(1, index, power)
    profile = total / torch.bincount(index, minlength=n_bins).clamp(min=1)
    cut = int(round(0.5 * (n_bins - 1)))
    return profile[:, cut:].sum(1) / profile.sum(1).clamp(min=1e-12)


def ambiguous_share(real: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """The false color R = clip(Olig2 + NeuN), G = clip(GFAP + Olig2) does not change along the
    direction (-1, +1, -1) in (GFAP, Olig2, NeuN). A pixel is ambiguous if its triplet can move
    along it by at least the tolerance (L2) and stay inside [0, 1]."""
    g, o, n = real[:, 0], real[:, 1], real[:, 2]
    up = torch.minimum(torch.minimum(g, 1 - o), n)
    down = torch.minimum(torch.minimum(1 - g, o), 1 - n)
    return masked_mean((torch.maximum(up, down) >= TOLERANCE / np.sqrt(3)).double(), m)


def score_fold(cells: Cells, fold: int, dev: torch.device, max_cells: int, bs: int) -> pd.DataFrame:
    rows = cells.fold_index(fold)[: max_cells or None]
    meta = cells.meta.iloc[rows].reset_index(drop=True)
    n = len(rows)
    own = np.array([OWN[c] for c in meta["class"]])
    partner = build_shuffled_pairs(meta)[0]
    partner = np.where(partner < 0, np.arange(n), partner)
    net, bg = main_net(fold, dev), background(dev)

    real_own = torch.empty((n, 64, 64), dtype=torch.float32, device=dev)
    for s in range(0, n, bs):
        _, real, _ = cells.batch(rows[s:s + bs])
        real_own[s:s + bs] = tensor(real[np.arange(len(real)), own[s:s + bs]], dev)
    mask_all = tensor(np.asarray(cells.mask[rows]), dev)

    parts = []
    with torch.no_grad():
        for s in range(0, n, bs):
            bf, real3, _ = cells.batch(rows[s:s + bs])
            real3, m = tensor(real3, dev), mask_all[s:s + bs]
            k = torch.arange(len(m), device=dev)
            p = net(tensor(bf[:, None], dev))["staining"][k, torch.as_tensor(own[s:s + bs], device=dev)]
            r = real_own[s:s + bs]
            j = torch.as_tensor(partner[s:s + bs], device=dev)
            rj, mj = real_own[j], mask_all[j]
            inter, union = m & mj, m | mj
            row = {"matched_inter": masked_r(p, r, inter), "shuffled_inter": masked_r(p, rj, inter),
                   "matched_union": masked_r(p, r, union), "shuffled_union": masked_r(p, rj, union),
                   "n_inter": inter.sum((1, 2)), "n_union": union.sum((1, 2))}
            for sigma in SIGMAS:
                prior = blur(m, sigma)
                row[f"prior_s{sigma:g}"] = masked_r(prior, r, m)
                if sigma == SIGMA:
                    row["prior_olig2"] = masked_r(prior, real3[:, 1], m)
                    shape = prior
            for q in QUANTILES:
                tp, tr = top_set(p, m, q), top_set(r, m, q)
                row[f"iou{int(q * 100)}_model"] = iou(tp, tr)
                row[f"iou{int(q * 100)}_prior"] = iou(top_set(shape, m, q), tr)
                row[f"iou{int(q * 100)}_shuffled"] = iou(tp, top_set(rj, mj, q))
            row["s_obs"], row["s_bg"] = noise_ceiling(r, m, bg)
            row["bg_sd_pred"] = masked_std(p, bg.expand_as(m))
            row["hf_real"], row["hf_pred"] = high_frequency_share(r), high_frequency_share(p)
            row["mean_real"], row["mean_pred"] = masked_mean(r, m), masked_mean(p, m)
            row["real_gfap_olig2"] = masked_r(real3[:, 0], real3[:, 1], m)
            row["real_gfap_neun"] = masked_r(real3[:, 0], real3[:, 2], m)
            row["real_olig2_neun"] = masked_r(real3[:, 1], real3[:, 2], m)
            row["ambiguous"] = ambiguous_share(real3, m)
            parts.append(pd.DataFrame({c: v.cpu().numpy() for c, v in row.items()}))
    print(f"fold {fold}: {n:,} cells scored", flush=True)
    return pd.concat([meta[["cell_key"]], pd.concat(parts, ignore_index=True), meta[BF]], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "percell")
    ap.add_argument("--max-cells", type=int, default=0, help="score only the first N cells of each fold (a quick test)")
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()
    cells, dev = Cells("main"), device()
    df = pd.concat([score_fold(cells, f, dev, args.max_cells, args.batch_size) for f in (0, 1)], ignore_index=True)
    write_table(df, "cells.csv.gz", args.out)


if __name__ == "__main__":
    main()
