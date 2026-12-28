"""The six independent experiments: 86,632 cells that no network was trained on.

Both networks of the paper are applied unchanged to every cell, so a score of a condition is
the mean over two passes per cell. GFAP and NeuN are scored on all six conditions; Olig2 only
on NT-3 and LN. Partners of the shuffled pairing are drawn within condition x time.
Writes data/percell/independent.csv.gz, one row per cell:

    r_<marker>_f<fold>             signed r of the network of that fold
    shuffled_<marker>_f<fold>      the shuffled pairing, each image inside its own mask
    prior_<marker>_s<sigma>        signed r of the shape prior
    s_obs_<marker>, s_bg_<marker>  in-mask and background SD of the real map (noise ceiling)
    mask_area, mask_area_native    mask pixels on the 64 x 64 canvas and in the original image

Run from the repository root, after `python -m analyses.prepare`:
    python -m analyses.independent [--out data/percell] [--max-cells N]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyses.shared import (ROOT, SIGMA, SIGMAS, Cells, background, blur, device, main_net, masked_r, noise_ceiling,
                             own_masks_r, tensor, write_table)
from src.null_ladder import build_shuffled_pairs

CHANNEL = {"gfap": 0, "neun": 2}


def score_stratum(cells: Cells, rows: np.ndarray, nets: dict, bg: torch.Tensor, dev: torch.device, bs: int) -> pd.DataFrame:
    meta = cells.meta.iloc[rows].reset_index(drop=True)
    n = len(rows)
    olig2 = meta["inducer"].iloc[0] in ("nt3", "ln")
    partner = build_shuffled_pairs(meta.assign(**{"class": meta["inducer"]}))[0]
    partner = np.where(partner < 0, np.arange(n), partner)
    real_all = torch.empty((n, 3, 64, 64), dtype=torch.float32, device=dev)
    bf_all = np.empty((n, 1, 64, 64), dtype=np.float32)
    for s in range(0, n, bs):
        bf, real, _ = cells.batch(rows[s:s + bs])
        real_all[s:s + bs], bf_all[s:s + bs, 0] = tensor(real, dev), bf
    mask_all = tensor(np.asarray(cells.mask[rows]), dev)
    parts = []
    with torch.no_grad():
        for s in range(0, n, bs):
            real, m = real_all[s:s + bs], mask_all[s:s + bs]
            j = torch.as_tensor(partner[s:s + bs], device=dev)
            row = {}
            for f, net in nets.items():
                pred = net(tensor(bf_all[s:s + bs], dev))["staining"]
                for marker, c in CHANNEL.items():
                    row[f"r_{marker}_f{f}"] = masked_r(pred[:, c], real[:, c], m)
                    row[f"shuffled_{marker}_f{f}"] = own_masks_r(pred[:, c], m, real_all[j, c], mask_all[j])
                row[f"r_olig2_f{f}"] = masked_r(pred[:, 1], real[:, 1], m)
            for sigma in SIGMAS[:5]:
                prior = blur(m, sigma)
                for marker, c in CHANNEL.items():
                    row[f"prior_{marker}_s{sigma:g}"] = masked_r(prior, real[:, c], m)
                if sigma == SIGMA:
                    row["prior_olig2_s2"] = masked_r(prior, real[:, 1], m)
            for marker, c in CHANNEL.items():
                row[f"s_obs_{marker}"], row[f"s_bg_{marker}"] = noise_ceiling(real[:, c], m, bg)
            parts.append(pd.DataFrame({k: v.cpu().numpy() for k, v in row.items()}))
    df = pd.concat(parts, ignore_index=True)
    if not olig2:
        df[["r_olig2_f0", "r_olig2_f1", "prior_olig2_s2"]] = np.nan          # Olig2 is not scored there
    ids = meta[["inducer", "condition", "time_label", "cell_id", "mask_area", "mask_area_native"]]
    return pd.concat([ids, df], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "percell")
    ap.add_argument("--max-cells", type=int, default=0, help="score only the first N cells of each stratum (a quick test)")
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()
    cells, dev = Cells("independent"), device()
    nets, bg = {f: main_net(f, dev) for f in (0, 1)}, background(dev)
    parts = []
    for (inducer, time), idx in cells.meta.groupby(["inducer", "time_label"], sort=True).indices.items():
        parts.append(score_stratum(cells, np.sort(idx)[: args.max_cells or None], nets, bg, dev, args.batch_size))
        print(f"{inducer} {time}: {len(parts[-1]):,} cells scored", flush=True)
    write_table(pd.concat(parts, ignore_index=True), "independent.csv.gz", args.out)


if __name__ == "__main__":
    main()
