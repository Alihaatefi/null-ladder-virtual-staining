"""Null ladder on the independent-inducer cells (INFERENCE ONLY).

Section 4.7 reports the inducer transfer as bare per-channel Pearson, with no null.
That is the one place the paper asks the reader to accept a correlation on faith
while spending the rest of its length arguing that no correlation is interpretable
without one. It also leaves an unforced opening: the shape-prior null on the
in-distribution set is 0.688, and NeuN on several inducers sits near that value, so
a reader can do the subtraction and conclude the flagship generalization result is
indistinguishable from a blurred mask.

This script closes that gap. It scores the SAME frozen checkpoints on the SAME
inducer cells with the SAME two nulls the paper's ladder uses:

  model        the frozen stainer's prediction vs the real marker
  mask-prior   Gaussian blur (sigma=2) of the brightfield-derived Otsu mask,
               scored against the real marker  (null_ladder.py:388)
  shuffled     the model's prediction for cell i scored against a DIFFERENT
               cell's real marker, the partner drawn from the same stratum with
               mask area within +-10%, seed 42  (null_ladder.py:167, :398-402)

Two deliberate departures from the in-distribution ladder, both forced by the data:
  - The stratum is (inducer, time_label) rather than (lineage, time_label). These
    cells have no lineage-directed condition; the inducer is the analogous grouping.
  - Scoring is per channel (GFAP, NeuN) rather than own-marker. These cultures have
    no "own" channel, and Olig2 (Ch3) is not acquired for them at all. This matches
    how eval_inducer.py already scores the model.

Never trains, never writes to checkpoints/, never touches outputs/paper_recon/.
Loads stage1_f{0,1}_best.pt read-only.
Output -> outputs/inducer/inducer_nulls.csv , outputs/inducer/inducer_nulls.md

Run from repo root:  python scripts/inducer/eval_inducer_nulls.py
"""
from __future__ import annotations
import os
import sys
sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy.ndimage import gaussian_filter

from src.config import Config
from src.dataset import StemCellDataset
from src.transforms import ValTransform
from src.model import StemCellNet

from eval_inducer import build_inducer_inventory, _pearson
from null_ladder import build_shuffled_pairs

OUTDIR = "outputs/inducer"
SIGMA = 2.0          # matches null_ladder.py:388
CHANNELS = {"gfap": 0, "neun": 2}     # Olig2 (index 1) is not acquired for these cells

# In-distribution reference values, for the comparison the reader will make anyway.
# Source: outputs/paper_recon/metrics.json r2.ladder_means (own-marker, not per-channel).
REF_LADDER = {"model": 0.891, "mask-prior": 0.688, "shuffled": 0.417}


def _masked_pearson_stack(pred, real, mask):
    """Per-cell within-mask Pearson. Same contract as r2_nulls._masked_pearson_stack."""
    n = pred.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        m = mask[i]
        if int(m.sum()) < 2:
            continue
        out[i] = _pearson(pred[i][m], real[i][m])
    return out


def run_stratum(model, df, dev, cfg):
    """Inference on one (inducer, time_label) stratum -> arrays needed by the nulls."""
    ds = StemCellDataset(df.reset_index(drop=True), cfg=cfg,
                         transform=ValTransform(cfg), mask_cache=None)
    loader = DataLoader(ds, batch_size=128, shuffle=False,
                        num_workers=cfg.NUM_WORKERS, pin_memory=(dev.type == "cuda"))
    preds, reals, masks = [], [], []
    with torch.no_grad():
        for b in loader:
            bf = b["image"][:, 0:1].to(dev)
            reals.append(b["image"][:, 1:4].numpy().astype(np.float32))
            masks.append(b["mask"].numpy().astype(bool))
            preds.append(model(bf)["staining"].cpu().numpy().astype(np.float32))
    return (np.concatenate(preds), np.concatenate(reals), np.concatenate(masks))


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config.default()
    print("device:", dev, flush=True)

    inv = build_inducer_inventory()
    if len(inv) == 0:
        raise SystemExit("no inducer cells found under data/")
    print(f"inducer cells: {len(inv):,}", flush=True)

    rows = []
    for fold in (0, 1):
        ckpt_path = f"{cfg.checkpoints_dir}/stage1_f{fold}_best.pt"
        assert os.path.exists(ckpt_path), f"missing {ckpt_path}"
        model = StemCellNet(cfg).to(dev)
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        print(f"\n--- fold {fold} ({os.path.basename(ckpt_path)}, read-only) ---", flush=True)

        for (ind, tlab), g in inv.groupby(["inducer", "time_label"], sort=True):
            pred, real, mask = run_stratum(model, g, dev, cfg)
            n = len(g)

            # Partner index: same stratum by construction (we are inside one), matched
            # on mask area within +-10%, seed 42. build_shuffled_pairs keys on the
            # "class" column, so the inducer stands in for the lineage here.
            meta = pd.DataFrame({
                "class": ind,
                "time_label": tlab,
                "mask_area": mask.reshape(n, -1).sum(axis=1).astype(np.int64),
            })
            partner = build_shuffled_pairs(meta)[0]

            # A stratum of one cell cannot be shuffled against anything.
            if (partner < 0).any():
                partner = np.where(partner < 0, np.arange(n), partner)

            blur = np.stack([gaussian_filter(mask[i].astype(np.float32), sigma=SIGMA)
                             for i in range(n)])

            for ch, ci in CHANNELS.items():
                r = real[:, ci]
                rows.append({
                    "fold": fold, "inducer": ind, "time_label": tlab,
                    "channel": ch, "n": n,
                    "model": np.nanmean(_masked_pearson_stack(pred[:, ci], r, mask)),
                    "mask_prior": np.nanmean(_masked_pearson_stack(blur, r, mask)),
                    "shuffled": np.nanmean(_masked_pearson_stack(pred[:, ci], r[partner], mask)),
                })
            print(f"  {ind:>5s} {tlab:>4s}  n={n:6,}  "
                  + "  ".join("%s model %.3f / prior %.3f / shuf %.3f"
                              % (c, rows[-2 + i]["model"], rows[-2 + i]["mask_prior"],
                                 rows[-2 + i]["shuffled"])
                              for i, c in enumerate(CHANNELS)), flush=True)
            del pred, real, mask, blur

    df = pd.DataFrame(rows)
    os.makedirs(OUTDIR, exist_ok=True)
    df.to_csv(f"{OUTDIR}/inducer_nulls.csv", index=False)

    # ---- aggregate: weight strata by cell count, so pooled == per-cell mean ----
    def wmean(g, col):
        return float(np.average(g[col], weights=g["n"]))

    lines = ["# Null ladder on the independent-inducer cells", "",
             "Frozen stage1_f{0,1} checkpoints, inference only. Nulls defined exactly as in",
             "`scripts/null_ladder.py`; stratum is (inducer, time_label) and scoring",
             "is per channel, because these cultures have no own-marker channel and Olig2 is",
             "not acquired for them.", "",
             "Delta_spec = model - shuffled. Delta_shape = model - mask-prior.", ""]

    print("\n===== NULL LADDER, INDUCER CELLS =====")
    for ch in CHANNELS:
        sub = df[df["channel"] == ch]
        m, p, s = (wmean(sub, "model"), wmean(sub, "mask_prior"), wmean(sub, "shuffled"))
        print(f"\n{ch.upper()}  (n = {int(sub['n'].sum()):,} cell-passes)")
        print(f"   model      {m:.3f}")
        print(f"   mask-prior {p:.3f}    delta_shape {m - p:+.3f}")
        print(f"   shuffled   {s:.3f}    delta_spec  {m - s:+.3f}")
        lines += [f"## {ch.upper()} (pooled over both folds, n = {int(sub['n'].sum()):,} cell-passes)", "",
                  "| rung | rho |", "|---|---|",
                  f"| model | {m:.3f} |", f"| mask-prior | {p:.3f} |", f"| shuffled | {s:.3f} |", "",
                  f"Delta_shape = {m - p:+.3f}, Delta_spec = {m - s:+.3f}", ""]

        by = sub.groupby("inducer").apply(
            lambda g: pd.Series({"n": int(g["n"].sum()),
                                 "model": wmean(g, "model"),
                                 "mask_prior": wmean(g, "mask_prior"),
                                 "shuffled": wmean(g, "shuffled")}),
            include_groups=False)
        by["d_shape"] = by["model"] - by["mask_prior"]
        by["d_spec"] = by["model"] - by["shuffled"]
        print(by.round(3).to_string())
        lines += ["Per inducer:", "", "| inducer | n | model | mask-prior | shuffled | d_shape | d_spec |",
                  "|---|---|---|---|---|---|---|"]
        for ind, r in by.iterrows():
            lines.append("| %s | %d | %.3f | %.3f | %.3f | %+.3f | %+.3f |"
                         % (ind, r["n"], r["model"], r["mask_prior"], r["shuffled"],
                            r["d_shape"], r["d_spec"]))
        lines.append("")

    lines += ["## In-distribution reference (own-marker, metrics.json r2.ladder_means)", "",
              "| rung | rho |", "|---|---|"]
    for k, v in REF_LADDER.items():
        lines.append(f"| {k} | {v:.3f} |")
    lines += ["", "Note: the reference is own-marker and these are per-channel, so the two",
              "ladders are not directly comparable rung for rung. What IS comparable is the",
              "sign and size of each gap: whether the model still clears its own nulls",
              "out of distribution.", ""]

    with open(f"{OUTDIR}/inducer_nulls.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    print(f"\nsaved -> {OUTDIR}/inducer_nulls.csv\nsaved -> {OUTDIR}/inducer_nulls.md")


if __name__ == "__main__":
    main()
