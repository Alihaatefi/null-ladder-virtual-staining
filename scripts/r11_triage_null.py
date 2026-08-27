"""Staining-triage enrichment WITH its null (INFERENCE-FREE, reuses frozen per-cell tables).

The utility claim in Sec. Practical Utility is the one headline in the paper reported
without a null: "staining the top 20% recovers 54% of all high expressers (2.7x the
random rate)". The text concedes a floor exists ("a brightfield/size-only ranking
already achieves partial enrichment, since per-cell positivity is ~38% predictable
from such features") but gives no curve, no AUC and no number for it. A paper whose
central methodological argument is that no correlation is interpretable without an
explicit null cannot leave its own utility headline without one.

This computes the enrichment curves under one definition:

  model              rank held-out cells by the model's predicted own-marker positivity
  bf_only_crossfit   rank by a brightfield/size-only linear model's predicted
                     positivity, fitted on the OTHER replicate and applied to this one,
                     so the baseline runs under the same replicate-swap protocol as the
                     model. This is the fair comparison and the one to quote.
  bf_only_insample   the same baseline fitted in sample, which is what r2_extra2 does
                     for its reported R^2. Generous to the null; kept as a bound on how
                     much of the model's margin survives the null's best case.
  random             the diagonal

Both baselines use exactly the paper's label-free design matrix
(r2_extra2._bf_only_design_matrix: cubic polynomial in z-scored mask area, plus
z-scored mean/std/p5/p25/p50/p75/p95 of in-mask BF intensity). The in-sample R^2
reproduces metrics.json r2.label_free_baseline.positivity.r2_base_bf_only (0.3818)
exactly, which is the check that the design matrix really is the paper's.

"High expressers" are the top quartile of REAL own-marker positivity, as in the paper.

Reads only frozen tables (outputs/paper_recon/percell/r1_f{0,1}.pkl.gz) plus the
brightfield images, for the features. No model inference, no training, and it does not
overwrite anything under outputs/paper_recon/.

Output -> outputs/triage/triage_null.{csv,md}, outputs/triage/bf_features.pkl.gz (cache)

Run from repo root:  python scripts/paper_recon/r11_triage_null.py
"""
from __future__ import annotations
import os
import sys
import dataclasses
sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm
from sklearn.linear_model import LinearRegression

from src.config import Config
from src.dataset import build_cell_inventory, load_mask_cache
from r2_extra2 import BF_STAT_NAMES, _bf_only_design_matrix

PERCELL = "outputs/paper_recon/percell"
OUTDIR = "outputs/triage"
CACHE = f"{OUTDIR}/bf_features.pkl.gz"
HIGH_Q = 0.75          # "high expressers" = top quartile of real positivity


def bf_features() -> pd.DataFrame:
    """Per-cell in-mask brightfield statistics. Cached: the images are read once."""
    if os.path.exists(CACHE):
        print(f"[cache] {CACHE}")
        return pd.read_pickle(CACHE)
    rows = []
    for fold in (0, 1):
        cfg = dataclasses.replace(Config.default(), FOLD=fold)
        cells = build_cell_inventory(cfg).copy()
        masks = load_mask_cache(cfg)
        r1 = pd.read_pickle(f"{PERCELL}/r1_f{fold}.pkl.gz")
        cells["cell_key"] = (cells["class"] + "_" + cells["time_label"] + "_"
                             + cells["sample"].astype(str) + "_" + cells["cell_id"])
        idx = cells.set_index("cell_key")
        for key in tqdm(r1["cell_key"].values, desc=f"BF features fold{fold}", unit="cell"):
            base = {"cell_key": key, "fold": fold}
            row = idx.loc[key] if key in idx.index else None
            entry = masks.get(key) if masks is not None else None
            if row is None or entry is None:
                rows.append({**base, **{f"bf_{s}": np.nan for s in BF_STAT_NAMES}})
                continue
            img = cv2.imread(str(row["bf_path"]), cv2.IMREAD_GRAYSCALE)
            m, _ = entry
            if img is None or m.sum() < 2:
                rows.append({**base, **{f"bf_{s}": np.nan for s in BF_STAT_NAMES}})
                continue
            pix = img[m].astype(np.float32)
            vals = {"bf_mean": float(pix.mean()), "bf_std": float(pix.std())}
            for p, nm in zip([5, 25, 50, 75, 95], ["p5", "p25", "p50", "p75", "p95"]):
                vals[f"bf_{nm}"] = float(np.percentile(pix, p))
            rows.append({**base, **vals})
    df = pd.DataFrame(rows)
    os.makedirs(OUTDIR, exist_ok=True)
    df.to_pickle(CACHE)
    return df


def enrichment(score: np.ndarray, is_high: np.ndarray):
    """Cumulative fraction of true high expressers captured vs fraction of cells stained."""
    order = np.argsort(-score)
    cum = np.cumsum(is_high[order]) / is_high.sum()
    frac = np.arange(1, len(order) + 1) / len(order)
    return frac, cum


def at(frac, cum, x):
    return float(cum[min(int(round(x * len(frac))) - 1, len(frac) - 1)])


def main():
    r1 = pd.concat([pd.read_pickle(f"{PERCELL}/r1_f{f}.pkl.gz") for f in (0, 1)],
                   ignore_index=True)
    feat = bf_features()
    df = r1.merge(feat, on=["cell_key", "fold"], how="left")
    need = ["pos_pred_own", "pos_real_own", "mask_area"] + [f"bf_{s}" for s in BF_STAT_NAMES]
    df = df.dropna(subset=need).reset_index(drop=True)
    print(f"cells scored: {len(df):,}")

    is_high = (df["pos_real_own"].values >= df["pos_real_own"].quantile(HIGH_Q)).astype(np.int64)

    # BF-only predicted positivity: the paper's own label-free design matrix.
    X = _bf_only_design_matrix(df)
    y = df["pos_real_own"].values.astype(np.float64)

    # (a) in-sample, matching how r2_extra2 reports its R^2. Generous to the null.
    reg = LinearRegression().fit(X, y)
    bf_pred = reg.predict(X)
    print(f"BF-only in-sample R^2 = {reg.score(X, y):.4f}   "
          f"(metrics.json r2.label_free_baseline.positivity.r2_base_bf_only = 0.3818)")

    # (b) cross-fitted under the SAME replicate-swap protocol as the model. The model's
    # predictions are genuinely out of sample (trained on the other replicate), so an
    # in-sample baseline is not protocol-matched and understates the model's margin.
    # Here each fold's cells are scored by a baseline fitted on the OTHER fold, which is
    # the replicate the model saw in training for that fold.
    fold = df["fold"].values
    bf_pred_cv = np.full(len(df), np.nan)
    for f in (0, 1):
        te, tr = (fold == f), (fold != f)
        bf_pred_cv[te] = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
    print(f"BF-only cross-fitted R^2 = "
          f"{1 - np.sum((y - bf_pred_cv) ** 2) / np.sum((y - y.mean()) ** 2):.4f}")

    curves = {
        "model": enrichment(df["pos_pred_own"].values.astype(np.float64), is_high),
        "bf_only_crossfit": enrichment(bf_pred_cv, is_high),
        "bf_only_insample": enrichment(bf_pred, is_high),
    }

    rows, lines = [], []
    lines += ["# Staining-triage enrichment, with its null", "",
              f"n = {len(df):,} held-out cells. High expressers = top quartile of REAL",
              "own-marker positivity. The BF-only ranking uses the same design matrix as the",
              "paper's label-free baseline, in two variants: cross-fitted under the same",
              "replicate-swap protocol as the model (the fair comparison), and fitted in",
              "sample as r2_extra2 reports it (generous to the null).", "",
              "| ranking | top 10% | top 20% | top 30% | AUC |", "|---|---|---|---|---|"]
    for name, (frac, cum) in curves.items():
        auc = float(np.trapezoid(cum, frac))
        c10, c20, c30 = at(frac, cum, .10), at(frac, cum, .20), at(frac, cum, .30)
        rows.append({"ranking": name, "top10": c10, "top20": c20, "top30": c30, "auc": auc,
                     "lift20_vs_random": c20 / 0.20})
        lines.append("| %s | %.3f | %.3f | %.3f | %.3f |" % (name, c10, c20, c30, auc))
        print(f"{name:>8s}: top20 {c20:.3f}  top30 {c30:.3f}  AUC {auc:.3f}  "
              f"lift {c20/0.20:.2f}x")
    rows.append({"ranking": "random", "top10": .10, "top20": .20, "top30": .30,
                 "auc": 0.5, "lift20_vs_random": 1.0})
    lines.append("| random | 0.100 | 0.200 | 0.300 | 0.500 |")

    m = [r for r in rows if r["ranking"] == "model"][0]
    b = [r for r in rows if r["ranking"] == "bf_only_crossfit"][0]
    lines += ["", "## The margin that matters", "",
              f"At the paper's operating point (stain 20%), the model captures "
              f"{m['top20']:.1%} against {b['top20']:.1%} for a brightfield/size-only",
              f"ranking and 20% for random. So of the "
              f"{(m['top20'] - 0.20) / 0.20:+.1f}x lift over random, the part not already",
              f"available from cell size and brightfield statistics is "
              f"{m['top20'] - b['top20']:+.3f} in absolute capture",
              f"({(m['top20'] - b['top20']) / max(b['top20'] - 0.20, 1e-9):+.2f} of the "
              f"baseline's own margin over random).", "",
              f"AUC: model {m['auc']:.3f}, BF-only {b['auc']:.3f}, random 0.500.", "",
              "The cross-fitted baseline is the protocol-matched one: the model's",
              "predictions are out of sample under replicate swap, so the baseline is fitted",
              "on the other replicate too. The in-sample row is kept because it is what the",
              "paper's own R^2 reports, and it bounds how much of the margin is an artifact",
              "of giving the null its best case.", ""]

    os.makedirs(OUTDIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{OUTDIR}/triage_null.csv", index=False)
    np.savez_compressed(f"{OUTDIR}/triage_curves.npz",
                        **{f"{k}_{p}": v for k, (f_, c_) in curves.items()
                           for p, v in (("frac", f_), ("cum", c_))},
                        is_high=is_high)
    with open(f"{OUTDIR}/triage_null.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    print(f"\nsaved -> {OUTDIR}/triage_null.csv\nsaved -> {OUTDIR}/triage_null.md")
    print("\n" + "\n".join(lines[-9:]))


if __name__ == "__main__":
    main()
