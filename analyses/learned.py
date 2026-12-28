"""Score every trained network of the paper on its held-out cells.

The two networks of the paper are in `checkpoints/`. The other 30 weight files (three runs
of the regression and pix2pix baselines, the extra seeds, the all-channel control, the loss
and preprocessing ablations and the temporal-transfer networks) are a separate download;
`weights/README.md` says where. Tables written to data/percell/:

    learned_models.csv.gz      12 runs x 120,924 cells: signed r per marker, own-marker mean
                               absolute error, the shuffled pairing of the baselines and the
                               marker with the highest mean in-mask intensity (0/1/2)
    ablations.csv.gz           6 single-fold networks on the 60,387 cells of fold 0
    temporal_transfer.csv.gz   networks trained without the last time point, scored on it

Run from the repository root, after `python -m analyses.prepare`:
    python -m analyses.learned [--weights weights] [--out data/percell] [--max-cells N]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyses.shared import (MARKERS, OWN, ROOT, Cells, device, load_net, masked_mean, masked_r,
                             own_masks_r, tensor, write_table)
from src.null_ladder import build_shuffled_pairs

RUNS = ["own_seed42", "own_seed123", "own_seed456", "allch_seed42", "allch_seed123", "allch_seed456",
        "regression_run1", "regression_run2", "regression_run3", "pix2pix_run1", "pix2pix_run2", "pix2pix_run3"]
SHUFFLED = ["regression_run1", "pix2pix_run1"]          # the main network's is in data/ladder_scores.pkl.gz
ABLATIONS = ["full", "l1_heavy", "l1_ssim", "l1_only", "allch", "raw_bf"]
LATE = {"a": "2d", "n": "5d", "o": "3d"}                # the time point the transfer networks never saw


def weight_file(run: str, fold: int, weights: Path) -> Path:
    if run == "own_seed42":
        return ROOT / "checkpoints" / f"model_fold{fold}.pt"
    return weights / f"{run}_fold{fold}.pt"


def score_fold(cells: Cells, fold: int, weights: Path, dev: torch.device, max_cells: int, bs: int):
    rows = cells.fold_index(fold)[: max_cells or None]
    meta = cells.meta.iloc[rows].reset_index(drop=True)
    n = len(rows)
    own = np.array([OWN[c] for c in meta["class"]])
    late = (meta["time_label"] == meta["class"].map(LATE)).to_numpy()
    partner = build_shuffled_pairs(meta)[0]
    partner = np.where(partner < 0, np.arange(n), partner)

    nets = {run: load_net(weight_file(run, fold, weights), dev) for run in RUNS}
    nets["earlymid"] = load_net(weight_file("earlymid", fold, weights), dev)
    if fold == 0:
        nets.update({f"ablation_{a}": load_net(weight_file(f"ablation_{a}", 0, weights), dev) for a in ABLATIONS})

    # the partners' real maps are needed before their own batch comes up
    real_own = torch.empty((n, 64, 64), dtype=torch.float32, device=dev)
    for s in range(0, n, bs):
        _, real, _ = cells.batch(rows[s:s + bs])
        real_own[s:s + bs] = tensor(real[np.arange(len(real)), own[s:s + bs]], dev)
    mask_all = tensor(np.asarray(cells.mask[rows]), dev)

    got: dict[str, list] = {}
    with torch.no_grad():
        for s in range(0, n, bs):
            idx = rows[s:s + bs]
            bf, real, _ = cells.batch(idx)
            x, real, m = tensor(bf[:, None], dev), tensor(real, dev), mask_all[s:s + bs]
            m3 = m[:, None].expand_as(real)
            k = torch.arange(len(idx), device=dev)
            o = torch.as_tensor(own[s:s + bs], device=dev)
            j = torch.as_tensor(partner[s:s + bs], device=dev)
            add = lambda name, v: got.setdefault(name, []).append(v.cpu().numpy())      # noqa: E731
            add("dominant_real", masked_mean(real, m3).argmax(1))
            for run, net in nets.items():
                inp = tensor(cells.batch(idx, raw_bf=True)[0][:, None], dev) if run == "ablation_raw_bf" else x
                pred = net(inp)["staining"]
                r = masked_r(pred, real, m3)
                if run not in RUNS:
                    add(run, r[k, o])
                    continue
                for c, marker in enumerate(MARKERS):
                    add(f"{run}_{marker}", r[:, c])
                add(f"{run}_mae", masked_mean((pred[k, o] - real[k, o]).abs(), m))
                if run in SHUFFLED:
                    add(f"{run}_shuffled", own_masks_r(pred[k, o], m, real_own[j], mask_all[j]))
                if run.startswith(("own_", "allch_")):
                    add(f"{run}_dominant", masked_mean(pred, m3).argmax(1))
    df = pd.concat([meta[["cell_key", "class"]], pd.DataFrame({c: np.concatenate(v) for c, v in got.items()})], axis=1)
    return df, late


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=ROOT / "weights")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "percell")
    ap.add_argument("--max-cells", type=int, default=0, help="score only the first N cells of each fold (a quick test)")
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()
    dev, cells = device(), Cells("main")
    main_rows, abl, transfer = [], None, []
    for fold in (0, 1):
        df, late = score_fold(cells, fold, args.weights, dev, args.max_cells, args.batch_size)
        if fold == 0:
            cols = [f"ablation_{a}" for a in ABLATIONS]
            abl = df[["cell_key"] + cols].rename(columns={c: c.removeprefix("ablation_") for c in cols})
            df = df.drop(columns=cols)
        transfer.append(df.loc[late, ["cell_key", "earlymid"]])
        main_rows.append(df.drop(columns=["earlymid", "class"]))
        print(f"fold {fold}: {len(df):,} cells scored", flush=True)
    write_table(pd.concat(main_rows, ignore_index=True), "learned_models.csv.gz", args.out)
    write_table(abl, "ablations.csv.gz", args.out)
    write_table(pd.concat(transfer, ignore_index=True), "temporal_transfer.csv.gz", args.out)


if __name__ == "__main__":
    main()
