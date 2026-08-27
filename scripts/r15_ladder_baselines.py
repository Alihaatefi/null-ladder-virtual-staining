"""Does the null ladder separate methods that a bare correlation ties? (INFERENCE ONLY.)

The paper claims the ladder changes conclusions, but demonstrates it only against its
own model. Table IV reports raw own-marker rho for the learned baselines (regression
0.887, pix2pix 0.878) against ours (0.891) and no ladder rungs for either, so the
central claim is self-referential.

This runs the ladder on all three. The question is well posed because the rungs differ
in how they depend on the model:

  Delta_shape  model minus the blurred-mask prior. The prior is a fixed predictor on
               fixed cells, so it is MODEL-INDEPENDENT and must rank methods exactly
               as raw rho does. It cannot separate anything raw rho does not.
  Delta_spec   model minus the shuffled-pairing null. The null re-scores THIS model's
               prediction for cell i against a different cell j's real map, so it IS
               model-dependent and can rank methods differently from raw rho.

So Delta_spec is the discriminating rung, and the informative case is pix2pix: an
adversarial objective rewards plausible marker texture, which a shuffled partner may
also accept. If pix2pix shows a smaller Delta_spec at comparable rho, the ladder
separates methods a correlation ties, which is the strongest demonstration the paper
could make of its own thesis. If all three are near-identical, that is worth knowing
and reporting too: it would mean the ladder is an interpretive device rather than a
model-selection device, which is a narrower claim than the paper currently implies.

Null construction is imported from r2_nulls so the rungs are identical to the
manuscript's, not a reimplementation: same stratum, same +-10% area matching, same
seed, and cell i's own mask used for scoring the shuffled pair.

Never trains. Loads every checkpoint read-only. Writes nothing under
outputs/paper_recon/ or checkpoints/.

Output -> outputs/baseline/ladder_baselines.{csv,md}

Run from repo root:  python scripts/paper_recon/r15_ladder_baselines.py
"""
from __future__ import annotations
import os
import sys
import dataclasses
sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy.ndimage import gaussian_filter

from src.config import Config
from src.dataset import StemCellDataset, build_cell_inventory, load_mask_cache, make_split
from src.transforms import ValTransform
from src.model import StemCellNet
from r2_nulls import build_shuffled_pairs, _masked_pearson_stack, SEED

OUTDIR = "outputs/baseline"
SIGMA = 2.0
OWN = {"a": 0, "o": 1, "n": 2}
IDX2CLS = {0: "a", 1: "n", 2: "o"}

MODELS = [
    ("ours (own-channel)", "checkpoints/stage1_f{f}_best.pt", "model_state_dict"),
    ("regression",         "checkpoints/baseline/regression_f{f}_best.pt", "model"),
    ("pix2pix",            "checkpoints/baseline/pix2pix_f{f}_best.pt", "model"),
]


def load_model(path, key, cfg, dev):
    m = StemCellNet(cfg).to(dev)
    ck = torch.load(path, map_location=dev, weights_only=False)
    sd = ck[key] if key in ck else (ck["model"] if "model" in ck else ck["G"])
    m.load_state_dict(sd)
    m.eval()
    return m


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, flush=True)
    rows = []

    for fold in (0, 1):
        cfg = dataclasses.replace(Config.default(), FOLD=fold)
        cells = build_cell_inventory(cfg)
        masks = load_mask_cache(cfg)
        test = make_split(cells, fold=fold, split="test").reset_index(drop=True)
        ds = StemCellDataset(test, cfg, ValTransform(cfg), masks)
        loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                            num_workers=cfg.NUM_WORKERS, pin_memory=(dev.type == "cuda"))
        print(f"\n[fold {fold}] {len(test):,} test cells", flush=True)

        nets = {name: load_model(tmpl.format(f=fold), key, cfg, dev)
                for name, tmpl, key in MODELS}

        P = cfg.PAD_SIZE
        N = len(test)
        real_own = np.empty((N, P, P), dtype=np.float32)
        mask_arr = np.empty((N, P, P), dtype=bool)
        preds = {name: np.empty((N, P, P), dtype=np.float32) for name in nets}
        cls_list, i0 = [], 0

        with torch.no_grad():
            for b in loader:
                bf = b["image"][:, 0:1].to(dev)
                tg = b["image"][:, 1:4].numpy()
                mk = b["mask"].numpy().astype(bool)
                ci = b["class_idx"].numpy()
                n = bf.shape[0]
                out = {name: net(bf)["staining"].cpu().numpy() for name, net in nets.items()}
                for i in range(n):
                    c = IDX2CLS[int(ci[i])]
                    o = OWN[c]
                    real_own[i0 + i] = tg[i, o]
                    mask_arr[i0 + i] = mk[i]
                    for name in nets:
                        preds[name][i0 + i] = out[name][i, o]
                    cls_list.append(c)
                i0 += n

        meta = pd.DataFrame({
            "class": cls_list,
            "time_label": test["time_label"].values[:N],
            "mask_area": mask_arr.reshape(N, -1).sum(axis=1).astype(np.int64),
        })
        partner = build_shuffled_pairs(meta, n_perms=6, tol=0.10, seed=SEED)[0]

        # model-independent rung, computed once
        blur = np.stack([gaussian_filter(mask_arr[i].astype(np.float32), sigma=SIGMA)
                         for i in range(N)])
        prior = _masked_pearson_stack(blur, real_own, mask_arr)

        for name in nets:
            matched = _masked_pearson_stack(preds[name], real_own, mask_arr)
            shuffled = _masked_pearson_stack(preds[name], real_own[partner], mask_arr)
            rows.append({
                "fold": fold, "model": name, "n": N,
                "rho": np.nanmean(matched),
                "shuffled": np.nanmean(shuffled),
                "prior": np.nanmean(prior),
                "d_spec": np.nanmean(matched) - np.nanmean(shuffled),
                "d_shape": np.nanmean(matched) - np.nanmean(prior),
            })
            print("   %-20s rho %.4f  shuf %.4f  d_spec %+.4f  d_shape %+.4f"
                  % (name, rows[-1]["rho"], rows[-1]["shuffled"],
                     rows[-1]["d_spec"], rows[-1]["d_shape"]), flush=True)
        del preds, real_own, mask_arr, blur

    df = pd.DataFrame(rows)
    os.makedirs(OUTDIR, exist_ok=True)
    df.to_csv(f"{OUTDIR}/ladder_baselines.csv", index=False)

    g = df.groupby("model").apply(
        lambda x: pd.Series({c: float(np.average(x[c], weights=x["n"]))
                             for c in ("rho", "shuffled", "prior", "d_spec", "d_shape")}),
        include_groups=False).reindex([m[0] for m in MODELS])

    lines = ["# The null ladder applied to the learned baselines", "",
             "Same rungs as the main ladder, imported from `r2_nulls.py`. Pooled over both",
             "folds, weighted by cell count.", "",
             "| method | own rho | shuffled | Delta_spec | shape prior | Delta_shape |",
             "|---|---|---|---|---|---|"]
    for name, r in g.iterrows():
        lines.append("| %s | %.4f | %.4f | %+.4f | %.4f | %+.4f |"
                     % (name, r["rho"], r["shuffled"], r["d_spec"], r["prior"], r["d_shape"]))

    rho_rank = list(g["rho"].sort_values(ascending=False).index)
    spec_rank = list(g["d_spec"].sort_values(ascending=False).index)
    spread_rho = g["rho"].max() - g["rho"].min()
    spread_spec = g["d_spec"].max() - g["d_spec"].min()

    lines += ["", "## Does the ladder separate what rho ties?", "",
              "Ranking by raw rho:        " + " > ".join(rho_rank),
              "", "Ranking by Delta_spec:     " + " > ".join(spec_rank), "",
              "Spread in raw rho:        %.4f" % spread_rho,
              "Spread in Delta_spec:     %.4f" % spread_spec, ""]
    if rho_rank != spec_rank:
        lines += ["**The two rankings differ.** The ladder reorders methods that raw",
                  "correlation ranks differently, so Delta_spec carries information the raw",
                  "score does not.", ""]
    elif spread_spec > spread_rho * 1.5:
        lines += ["The ranking is unchanged, but Delta_spec separates the methods by %.4f"
                  % spread_spec,
                  "against %.4f for raw rho, a %.1fx wider margin, so the ladder resolves a"
                  % (spread_rho, spread_spec / max(spread_rho, 1e-9)),
                  "difference that raw correlation compresses.", ""]
    else:
        lines += ["The ranking is unchanged and the spreads are comparable. On this evidence",
                  "the ladder is an interpretive device (it tells you where a score sits",
                  "between floor and ceiling) rather than a model-selection device. That is a",
                  "narrower claim than 'the ladder changes conclusions' and the manuscript",
                  "should be worded accordingly.", ""]
    lines += ["Note that Delta_shape cannot separate anything raw rho does not: the shape",
              "prior is a fixed predictor on fixed cells, so it is model-independent and",
              "shifts every method by the same constant. Only Delta_spec is model-dependent.", ""]

    with open(f"{OUTDIR}/ladder_baselines.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    print("\n" + "\n".join(lines[4:]))
    print(f"saved -> {OUTDIR}/ladder_baselines.csv and .md")


if __name__ == "__main__":
    main()
