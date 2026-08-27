"""Reconstruction leakage ladder (within-replicate vs random-split vs cross-replicate).

Inference only, same frozen Stage-1 per-fold checkpoints. Three regimes:
  1. within-replicate : val_inner of the fold the checkpoint was trained on
                        (same biological sample as training; held out from
                        weight updates, used only for early stopping).
  2. random-split      : a single per-image random 80/20 draw over the pooled
                        inventory (seed=42, shared across both folds), scored
                        with each fold's checkpoint. Permanently labelled the
                        LEAKY regime -- a demonstration, never a headline.
  3. cross-replicate   : Protocol B, i.e. the R1 numbers (reused, not rerun).

Requires outputs/paper_recon/percell/r1_f{0,1}.pkl.gz (run reconstruction_fidelity.py first).

Run from project root:
    python scripts/leakage_ladder.py [--max-cells N]
"""
from __future__ import annotations

import argparse
import dataclasses
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.dataset import build_cell_inventory, load_mask_cache, make_split, make_inner_val_split, StemCellDataset
from src.model import StemCellNet
from src.transforms import ValTransform
from src.train_stage1 import _OWN_CH

from _common import (
    PERCELDIR, TABDIR, SEED, SINGLE_W, OKABE_ITO,
    bootstrap_ci, metrics_leaf, update_metrics_json, save_fig,
)

IDX_TO_CLASS = {0: "a", 1: "n", 2: "o"}


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64); b = b.astype(np.float64)
    if a.size < 2:
        return float("nan")
    ac = a - a.mean(); bc = b - b.mean()
    denom = np.sqrt((ac * ac).sum() * (bc * bc).sum())
    if denom < 1e-12:
        return float("nan")
    return float((ac * bc).sum() / denom)


def score_checkpoint_on_df(fold: int, df: pd.DataFrame, device: torch.device) -> np.ndarray:
    """Run stage1_f{fold}_best on an arbitrary cell DataFrame; return per-cell own-marker Pearson."""
    cfg = dataclasses.replace(Config.default(), FOLD=fold)
    masks = load_mask_cache(cfg)
    ckpt_path = cfg.checkpoints_dir / f"stage1_f{fold}_best.pt"
    model = StemCellNet(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = StemCellDataset(df.reset_index(drop=True), cfg, ValTransform(cfg), masks)
    loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                        num_workers=cfg.NUM_WORKERS, pin_memory=(device.type == "cuda"))

    out = np.full(len(df), np.nan, dtype=np.float64)
    ptr = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"r3 score fold{fold}", unit="batch", leave=False):
            bf     = batch["image"][:, 0:1].to(device)
            target = batch["image"][:, 1:4].numpy()
            mask   = batch["mask"].numpy().astype(bool)
            pred   = model(bf)["staining"].cpu().numpy()
            class_idx = batch["class_idx"].numpy()
            B = pred.shape[0]
            for b in range(B):
                own_ch = _OWN_CH[int(class_idx[b])]
                m = mask[b]
                if int(m.sum()) >= 2:
                    out[ptr] = _pearson(pred[b, own_ch][m], target[b, own_ch][m])
                ptr += 1
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def fig_recon_ladder(rows: list[dict]) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(SINGLE_W, 2.8))
    regimes = ["within-replicate", "random-split (LEAKY)", "cross-replicate (headline)"]
    x = np.arange(len(regimes))
    means = [np.nanmean([r["mean"] for r in rows if r["regime"] == reg]) for reg in regimes]
    colors = [OKABE_ITO["sky_blue"], OKABE_ITO["vermillion"], OKABE_ITO["blue"]]
    ax.bar(x, means, color=colors, width=0.55)
    for fold, sym in ((0, "o"), (1, "^")):
        fold_vals = [next(r["mean"] for r in rows if r["regime"] == reg and r["fold"] == fold)
                    for reg in regimes]
        ax.scatter(x, fold_vals, color="black", marker=sym, s=22, zorder=5, label=f"fold {fold}")
    ax.set_xticks(x)
    ax.set_xticklabels(["within-\nreplicate", "random-split\n(LEAKY)", "cross-replicate\n(headline)"],
                       fontsize=6.5)
    ax.set_ylabel("Own-marker Pearson r")
    ax.legend(fontsize=6)
    ax.set_title("the leakage ladder: reconstruction leakage ladder", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "F_recon_ladder")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cells", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[r3] device={device}")

    r1_paths = {f: PERCELDIR / f"r1_f{f}.pkl.gz" for f in (0, 1)}
    for f in (0, 1):
        assert r1_paths[f].exists(), f"the fidelity analysis must run first: missing {r1_paths[f]}"

    rows: list[dict] = []
    percell_rows = []

    # --- shared random 80/20 split over the pooled inventory (seed=42) ---
    cfg0 = Config.default()
    pooled = build_cell_inventory(cfg0)
    strat_key = pooled["class"].astype(str) + "_" + pooled["time_label"].astype(str) + "_" + pooled["sample"].astype(str)
    _, random_test = train_test_split(pooled, test_size=0.2, random_state=SEED, stratify=strat_key)
    if args.max_cells > 0:
        random_test = random_test.sample(n=min(args.max_cells, len(random_test)), random_state=SEED)
    print(f"[r3] random-split test: {len(random_test):,} cells "
         f"(sample counts: {random_test['sample'].value_counts().to_dict()})")

    for fold in (0, 1):
        print(f"\n[r3] === fold {fold} ===")
        cfg = dataclasses.replace(Config.default(), FOLD=fold)
        cells = build_cell_inventory(cfg)
        s_train = make_split(cells, fold=fold, split="train")
        train_inner, val_inner = make_inner_val_split(s_train, cfg.VAL_INNER_FRAC, cfg.INNER_SPLIT_SEED)
        if args.max_cells > 0:
            val_inner = val_inner.sample(n=min(args.max_cells, len(val_inner)), random_state=SEED)

        # 1. within-replicate
        within_pearson = score_checkpoint_on_df(fold, val_inner, device)
        v, lo, hi = bootstrap_ci(within_pearson)
        rows.append({"regime": "within-replicate", "fold": fold, "mean": v, "ci_lo": lo, "ci_hi": hi, "n": len(within_pearson)})
        print(f"  within-replicate:  {v:.4f} [{lo:.4f},{hi:.4f}]  n={len(within_pearson):,}")
        for cell_key, val in zip(
            (val_inner["class"] + "_" + val_inner["time_label"] + "_" + val_inner["sample"].astype(str) + "_" + val_inner["cell_id"]).values,
            within_pearson,
        ):
            percell_rows.append({"fold": fold, "regime": "within-replicate", "cell_key": cell_key, "pearson_own": val})

        # 2. random-split (LEAKY)
        rand_pearson = score_checkpoint_on_df(fold, random_test, device)
        v, lo, hi = bootstrap_ci(rand_pearson)
        rows.append({"regime": "random-split (LEAKY)", "fold": fold, "mean": v, "ci_lo": lo, "ci_hi": hi, "n": len(rand_pearson)})
        print(f"  random-split(LEAKY): {v:.4f} [{lo:.4f},{hi:.4f}]  n={len(rand_pearson):,}")
        for cell_key, val in zip(
            (random_test["class"] + "_" + random_test["time_label"] + "_" + random_test["sample"].astype(str) + "_" + random_test["cell_id"]).values,
            rand_pearson,
        ):
            percell_rows.append({"fold": fold, "regime": "random-split", "cell_key": cell_key, "pearson_own": val})

        # 3. cross-replicate -- reused from the fidelity analysis, not rerun
        r1_df = pd.read_pickle(r1_paths[fold])
        cross_pearson = r1_df["pearson_own"].values
        v, lo, hi = bootstrap_ci(cross_pearson)
        rows.append({"regime": "cross-replicate (headline)", "fold": fold, "mean": v, "ci_lo": lo, "ci_hi": hi, "n": len(cross_pearson)})
        print(f"  cross-replicate:    {v:.4f} [{lo:.4f},{hi:.4f}]  n={len(cross_pearson):,}  (reused from the fidelity analysis)")

    percell_df = pd.DataFrame(percell_rows)
    percell_path = PERCELDIR / "r3_ladder.pkl.gz"
    percell_df.to_pickle(percell_path)
    print(f"\n[r3] wrote {percell_path}")

    agg_df = pd.DataFrame(rows)
    agg_path = TABDIR / "T4_ladder.csv"
    agg_df.round(4).to_csv(agg_path, index=False)
    print(f"[r3] wrote {agg_path}")

    # green-light: monotone within >= random >= cross, per fold
    print("\n[r3] === GREEN-LIGHT CHECK (monotone within >= random >= cross) ===")
    all_monotone = True
    for fold in (0, 1):
        w = next(r["mean"] for r in rows if r["regime"] == "within-replicate" and r["fold"] == fold)
        ra = next(r["mean"] for r in rows if r["regime"] == "random-split (LEAKY)" and r["fold"] == fold)
        c = next(r["mean"] for r in rows if r["regime"] == "cross-replicate (headline)" and r["fold"] == fold)
        mono = (w >= ra) and (ra >= c)
        all_monotone &= mono
        print(f"  fold={fold}: within={w:.4f}  random={ra:.4f}  cross={c:.4f}  "
             f"{'MONOTONE' if mono else 'NOT MONOTONE -- report as-is, this is itself a finding'}")
    print(f"  overall: {'PASS (monotone)' if all_monotone else 'FLAT/NON-MONOTONE LADDER -- report honestly, do not hide'}")

    r3_metrics: dict = {"monotone": bool(all_monotone)}
    for regime in ["within-replicate", "random-split (LEAKY)", "cross-replicate (headline)"]:
        f0 = next(r for r in rows if r["regime"] == regime and r["fold"] == 0)
        f1 = next(r for r in rows if r["regime"] == regime and r["fold"] == 1)
        pooled_n = f0["n"] + f1["n"]
        pooled_mean = (f0["mean"] * f0["n"] + f1["mean"] * f1["n"]) / pooled_n
        r3_metrics[regime] = metrics_leaf(
            pooled_mean, min(f0["ci_lo"], f1["ci_lo"]), max(f0["ci_hi"], f1["ci_hi"]), pooled_n,
            fold0=f0["mean"], fold1=f1["mean"],
        )
    update_metrics_json("r3", r3_metrics)

    print("\n[r3] plotting F_recon_ladder ...")
    fig_recon_ladder(rows)
    print("[r3] done.")


if __name__ == "__main__":
    main()
