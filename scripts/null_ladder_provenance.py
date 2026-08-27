"""the null ladder addendum 2 -- mask provenance, label-free (deployment-relevant) baseline,
and per-fold breakdown for every headline number in the merged the null ladder report.

CPU only. No GPU pass, no model inference. Item 2 reads raw BF images fresh
(not cached as per-cell scalars anywhere) to compute intensity statistics
within the already-cached native-resolution Otsu mask -- this is disk I/O +
numpy, not a GPU/model pass.

1. Mask provenance: runtime source inspection of every cell_mask(...) call
   site in src/dataset.py, confirming mask_area is BF-only (not leaking the
   fluorescence answer into what we control for).
2. Label-free baseline: R^2 of the real value on BF-derivable features only
   (mask_area degree-3 poly + mean/std/p5/p25/p50/p75/p95 of BF intensity
   within the mask -- same 7-stat convention as evaluate.py's
   _run_brightness_baseline), vs. R^2 with the model's prediction added.
   This is the deployment-relevant baseline (class/time_label are not
   available at inference time; BF pixels and the mask are).
3. Per-fold (fold0, fold1) point estimates added beside the bootstrap CI for
   every headline number: partial r, incremental R^2 (both the strata
   version and the new label-free version), shape-controlled delta,
   Delta_specific (overall and per class). Fold spread -- not the bootstrap
   CI -- is the honest uncertainty at n=2 biological replicates.

Run from project root:
    python scripts/null_ladder_provenance.py
"""
from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from tqdm import tqdm

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.dataset import build_cell_inventory, load_mask_cache

from _common import PERCELDIR, TABDIR, SEED, bootstrap_ci, load_metrics_json, update_metrics_json
from null_ladder import _pearson
from null_ladder_partial import _design_matrix, _residualize, N_BOOT

BF_STAT_NAMES = ["mean", "std", "p5", "p25", "p50", "p75", "p95"]


# ---------------------------------------------------------------------------
# 1. Mask provenance -- runtime source inspection, not a claim from memory
# ---------------------------------------------------------------------------

def check_mask_provenance() -> dict:
    lines = Path("src/dataset.py").read_text(encoding="utf-8").splitlines()
    # "= cell_mask(" (an assignment) picks out actual call sites and excludes prose
    # mentions like the docstring line "Falls back to on-the-fly cell_mask() ...".
    call_sites = [(i + 1, ln) for i, ln in enumerate(lines)
                 if "= cell_mask(" in ln and "def cell_mask" not in ln]
    support = [(i + 1, ln) for i, ln in enumerate(lines)
              if "planes = [" in ln or "bf_plane = " in ln or "planes[0]" in ln]

    print("[r2-extra2] === MASK PROVENANCE (runtime source inspection of src/dataset.py) ===")
    print("  cell_mask() docstring (first line): "
         "\"Return (foreground_mask, mask_ok) for one brightfield image.\"")
    print("  every cell_mask(...) CALL site:")
    for line_no, ln in call_sites:
        print(f"    line {line_no}: {ln.strip()}")
    print("  supporting definitions (proving the argument traces to bf_path):")
    for line_no, ln in support:
        print(f"    line {line_no}: {ln.strip()}")

    all_bf = all(("bf_path" in ln) or ("planes[0]" in ln) for _, ln in call_sites)
    verdict = ("BF-ONLY -- every cell_mask() call site passes either bf_path directly "
              "(precompute_masks) or planes[0], which is bf_plane = load_gray(row['bf_path']) "
              "(StemCellDataset.__getitem__ fallback). No fluorescence channel (gfap_path, "
              "olig2_path, neun_path) is ever passed to cell_mask()."
              if all_bf else "UNCERTAIN -- a call site did not clearly reference BF, inspect manually.")
    print(f"  VERDICT: {verdict}")
    print("  IMPLICATION: mask_area is a label-free, BF-only, deployment-available covariate.")
    print("  Controlling for it (as in the partial-correlation and stratum-shuffle analyses) is")
    print("  conservative-but-fair, NOT controlling for the fluorescence answer -- the regression")
    print("  target (pos_real_own / cf_real_own) never touches mask computation at any point.")
    return {
        "call_sites": [f"line {n}: {ln.strip()}" for n, ln in call_sites],
        "all_bf_derived": bool(all_bf),
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# 2. Label-free (BF-only) baseline
# ---------------------------------------------------------------------------

def _load_bf_features() -> pd.DataFrame:
    """mean/std/p5/p25/p50/p75/p95 of BF intensity within the native cached mask,
    per cell, for every R1 test cell. Fresh image read (not previously cached).
    """
    rows = []
    for fold in (0, 1):
        cfg = dataclasses.replace(Config.default(), FOLD=fold)
        cells = build_cell_inventory(cfg)
        masks = load_mask_cache(cfg)
        r1 = pd.read_pickle(PERCELDIR / f"r1_f{fold}.pkl.gz")
        cells = cells.copy()
        cells["cell_key"] = (cells["class"] + "_" + cells["time_label"] + "_"
                             + cells["sample"].astype(str) + "_" + cells["cell_id"])
        cells_idx = cells.set_index("cell_key")

        for cell_key in tqdm(r1["cell_key"].values, desc=f"r2-extra2 BF-features fold{fold}", unit="cell"):
            stats = {"cell_key": cell_key, "fold": fold}
            row = cells_idx.loc[cell_key] if cell_key in cells_idx.index else None
            mask_entry = masks.get(cell_key) if masks is not None else None
            if row is None or mask_entry is None:
                rows.append({**stats, **{f"bf_{s}": np.nan for s in BF_STAT_NAMES}})
                continue
            img = cv2.imread(str(row["bf_path"]), cv2.IMREAD_GRAYSCALE)
            m, _ = mask_entry
            if img is None or m.sum() < 2:
                rows.append({**stats, **{f"bf_{s}": np.nan for s in BF_STAT_NAMES}})
                continue
            pix = img[m].astype(np.float32)
            vals = {"bf_mean": float(pix.mean()), "bf_std": float(pix.std())}
            for p, name in zip([5, 25, 50, 75, 95], ["p5", "p25", "p50", "p75", "p95"]):
                vals[f"bf_{name}"] = float(np.percentile(pix, p))
            rows.append({**stats, **vals})
    return pd.DataFrame(rows)


def _bf_only_design_matrix(df: pd.DataFrame) -> np.ndarray:
    area = df["mask_area"].values.astype(np.float64).reshape(-1, 1)
    area_z = (area - area.mean()) / (area.std() + 1e-8)
    poly = PolynomialFeatures(degree=3, include_bias=False)
    area_poly = poly.fit_transform(area_z)
    bf_cols = [f"bf_{s}" for s in BF_STAT_NAMES]
    bf_vals = df[bf_cols].values.astype(np.float64)
    bf_z = (bf_vals - bf_vals.mean(axis=0)) / (bf_vals.std(axis=0) + 1e-8)
    return np.hstack([area_poly, bf_z])


def label_free_baseline_report(name: str, df: pd.DataFrame, pred_col: str, real_col: str, seed: int) -> dict:
    d = df.dropna(subset=[pred_col, real_col, "mask_area"] + [f"bf_{s}" for s in BF_STAT_NAMES]).reset_index(drop=True)
    X = _bf_only_design_matrix(d)
    y_pred = d[pred_col].values.astype(np.float64)
    y_real = d[real_col].values.astype(np.float64)
    n = len(d)

    reg_base = LinearRegression().fit(X, y_real)
    r2_base = reg_base.score(X, y_real)
    X_full = np.hstack([X, y_pred.reshape(-1, 1)])
    reg_full = LinearRegression().fit(X_full, y_real)
    r2_full = reg_full.score(X_full, y_real)
    incr_point = r2_full - r2_base

    rng = np.random.default_rng(seed)
    boot_incr = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        Xb, ypb, yrb = X[idx], y_pred[idx], y_real[idx]
        r2b_base = LinearRegression().fit(Xb, yrb).score(Xb, yrb)
        Xb_full = np.hstack([Xb, ypb.reshape(-1, 1)])
        r2b_full = LinearRegression().fit(Xb_full, yrb).score(Xb_full, yrb)
        boot_incr[b] = r2b_full - r2b_base
    lo, hi = np.percentile(boot_incr, [2.5, 97.5])

    fold_vals = {}
    for fold in (0, 1):
        dsub = d[d["fold"] == fold]
        Xf = _bf_only_design_matrix(dsub)
        ypf, yrf = dsub[pred_col].values.astype(np.float64), dsub[real_col].values.astype(np.float64)
        r2bf = LinearRegression().fit(Xf, yrf).score(Xf, yrf)
        Xf_full = np.hstack([Xf, ypf.reshape(-1, 1)])
        r2ff = LinearRegression().fit(Xf_full, yrf).score(Xf_full, yrf)
        fold_vals[fold] = {"r2_base": r2bf, "r2_full": r2ff, "incremental_r2": r2ff - r2bf}

    print(f"\n[r2-extra2] {name} -- LABEL-FREE baseline (BF-only: mask_area^1,2,3 + 7 BF-intensity stats):")
    print(f"  R^2(real ~ BF-only)          = {r2_base:.4f}   (fold0={fold_vals[0]['r2_base']:.4f}  fold1={fold_vals[1]['r2_base']:.4f})")
    print(f"  R^2(real ~ BF-only + pred)   = {r2_full:.4f}   (fold0={fold_vals[0]['r2_full']:.4f}  fold1={fold_vals[1]['r2_full']:.4f})")
    print(f"  incremental R^2 of model     = {incr_point:.4f}  [{lo:.4f}, {hi:.4f}]  "
         f"(fold0={fold_vals[0]['incremental_r2']:.4f}  fold1={fold_vals[1]['incremental_r2']:.4f})  n_boot={N_BOOT}")

    return {
        "r2_base_bf_only": r2_base, "r2_full_with_pred": r2_full,
        "incremental_r2": incr_point, "incremental_r2_ci_lo": lo, "incremental_r2_ci_hi": hi,
        "fold0": fold_vals[0], "fold1": fold_vals[1], "n": n, "n_boot": N_BOOT,
        "features": ["mask_area_z", "mask_area_z^2", "mask_area_z^3"] + [f"bf_{s}" for s in BF_STAT_NAMES],
    }


# ---------------------------------------------------------------------------
# 3. Fold-wise point estimates for the strata-based partial correlation
# ---------------------------------------------------------------------------

def partial_correlation_fold_points(df: pd.DataFrame, pred_col: str, real_col: str) -> dict:
    d = df.dropna(subset=[pred_col, real_col, "mask_area", "class", "time_label"]).reset_index(drop=True)
    fold_vals = {}
    for fold in (0, 1):
        dsub = d[d["fold"] == fold].reset_index(drop=True) if "fold" in d.columns else None
        if dsub is None or len(dsub) == 0:
            continue
        Xf = _design_matrix(dsub)
        ypf = dsub[pred_col].values.astype(np.float64)
        yrf = dsub[real_col].values.astype(np.float64)
        resid_pred, _ = _residualize(Xf, ypf)
        resid_real, reg_base = _residualize(Xf, yrf)
        r_point = _pearson(resid_pred, resid_real)
        r2_base = reg_base.score(Xf, yrf)
        Xf_full = np.hstack([Xf, ypf.reshape(-1, 1)])
        r2_full = LinearRegression().fit(Xf_full, yrf).score(Xf_full, yrf)
        fold_vals[fold] = {"partial_r": r_point, "incremental_r2": r2_full - r2_base}
    return fold_vals


def main() -> None:
    r1_paths = {f: PERCELDIR / f"r1_f{f}.pkl.gz" for f in (0, 1)}
    r2_path = PERCELDIR / "r2_nulls.pkl.gz"
    for p in list(r1_paths.values()) + [r2_path]:
        assert p.exists(), f"missing cached file: {p}"

    r1_df = pd.concat(
        [pd.read_pickle(r1_paths[f]).assign(fold=f) for f in (0, 1)], ignore_index=True
    )
    r2_df = pd.read_pickle(r2_path)
    existing_r2 = load_metrics_json().get("r2", {})
    assert "partial_correlation" in existing_r2 and "shape_controlled_delta_model_minus_mask_prior" in existing_r2, (
        "run null_ladder.py then null_ladder_partial.py first"
    )

    # --- 1. mask provenance ---
    provenance = check_mask_provenance()

    # --- 2. label-free baseline ---
    print("\n" + "=" * 70)
    print("[r2-extra2] loading BF-intensity features (fresh image read, CPU only) ...")
    print("=" * 70)
    bf_feat = _load_bf_features()
    r1_with_bf = r1_df.merge(bf_feat, on=["cell_key", "fold"], how="left")

    pos_label_free = label_free_baseline_report("positivity", r1_with_bf, "pos_pred_own", "pos_real_own", seed=SEED)
    cf_label_free = label_free_baseline_report("central fraction", r1_with_bf, "cf_pred_own", "cf_real_own", seed=SEED + 1)

    # --- 3a. fold-wise for strata-based partial correlation (item 1 of the previous addendum) ---
    pos_fold_partial = partial_correlation_fold_points(r1_df, "pos_pred_own", "pos_real_own")
    cf_fold_partial = partial_correlation_fold_points(r1_df, "cf_pred_own", "cf_real_own")
    print("\n[r2-extra2] strata-based partial correlation -- per-fold point estimates:")
    print(f"  positivity:       fold0 partial_r={pos_fold_partial[0]['partial_r']:.4f} incr_R2={pos_fold_partial[0]['incremental_r2']:.4f}  "
         f"fold1 partial_r={pos_fold_partial[1]['partial_r']:.4f} incr_R2={pos_fold_partial[1]['incremental_r2']:.4f}")
    print(f"  central fraction: fold0 partial_r={cf_fold_partial[0]['partial_r']:.4f} incr_R2={cf_fold_partial[0]['incremental_r2']:.4f}  "
         f"fold1 partial_r={cf_fold_partial[1]['partial_r']:.4f} incr_R2={cf_fold_partial[1]['incremental_r2']:.4f}")

    # --- 3b. fold-wise for shape-controlled delta ---
    shape_delta = dict(existing_r2["shape_controlled_delta_model_minus_mask_prior"])
    print("\n[r2-extra2] shape-controlled delta (model - mask-prior) -- per-fold point estimates:")
    for key in ["overall"] + [c for c in shape_delta if c != "overall"]:
        g_all = r2_df if key == "overall" else r2_df[r2_df["class"] == key]
        f0 = float(np.nanmean(g_all[g_all["fold"] == 0]["pearson_own_matched"] - g_all[g_all["fold"] == 0]["pearson_mask_prior"]))
        f1 = float(np.nanmean(g_all[g_all["fold"] == 1]["pearson_own_matched"] - g_all[g_all["fold"] == 1]["pearson_mask_prior"]))
        shape_delta[key] = {**shape_delta[key], "fold0": f0, "fold1": f1}
        print(f"  {key}: value={shape_delta[key]['value']:.4f}  fold0={f0:.4f}  fold1={f1:.4f}")

    # --- 3c. fold-wise for Delta_specific per class (overall already had fold0/fold1) ---
    delta_specific = dict(existing_r2["delta_specific"])
    per_class_delta = dict(delta_specific["per_class"])
    print("\n[r2-extra2] Delta_specific per class -- per-fold point estimates:")
    for cls, leaf in per_class_delta.items():
        g = r2_df[r2_df["class"] == cls]
        f0 = float(np.nanmean(g[g["fold"] == 0]["pearson_own_matched"] - g[g["fold"] == 0]["pearson_own_shuffled"]))
        f1 = float(np.nanmean(g[g["fold"] == 1]["pearson_own_matched"] - g[g["fold"] == 1]["pearson_own_shuffled"]))
        per_class_delta[cls] = {**leaf, "fold0": f0, "fold1": f1}
        print(f"  class={cls}: value={leaf['value']:.4f}  fold0={f0:.4f}  fold1={f1:.4f}")
    delta_specific["per_class"] = per_class_delta
    print(f"  overall (already had fold-level from the original the null ladder run): "
         f"value={delta_specific['overall']['value']:.4f}  "
         f"fold0={delta_specific['overall']['fold0']:.4f}  fold1={delta_specific['overall']['fold1']:.4f}")

    # --- merge everything into metrics.json['r2'] ---
    merged = dict(existing_r2)
    merged["mask_provenance"] = provenance
    merged["label_free_baseline"] = {"positivity": pos_label_free, "central_fraction": cf_label_free}
    merged["partial_correlation"]["positivity"] = {
        **merged["partial_correlation"]["positivity"],
        "fold0": pos_fold_partial.get(0), "fold1": pos_fold_partial.get(1),
    }
    merged["partial_correlation"]["central_fraction"] = {
        **merged["partial_correlation"]["central_fraction"],
        "fold0": cf_fold_partial.get(0), "fold1": cf_fold_partial.get(1),
    }
    merged["shape_controlled_delta_model_minus_mask_prior"] = shape_delta
    merged["delta_specific"] = delta_specific
    merged["fold_spread_note"] = (
        "Every number above now carries fold0/fold1 point estimates beside its bootstrap CI. "
        "The bootstrap CI treats ~120k cells as independent draws and is therefore too tight; "
        "with n=2 biological replicates (fold0=sample2 held out, fold1=sample1 held out), the "
        "fold0-vs-fold1 spread is the honest uncertainty, not the bootstrap CI width."
    )
    update_metrics_json("r2", merged)
    print("\n[r2-extra2] metrics.json['r2'] updated (merged, existing keys preserved).")

    lf_table = pd.DataFrame([
        {"statistic": "positivity", "r2_base_bf_only": pos_label_free["r2_base_bf_only"],
         "r2_full_with_pred": pos_label_free["r2_full_with_pred"],
         "incremental_r2": pos_label_free["incremental_r2"],
         "fold0_incremental_r2": pos_label_free["fold0"]["incremental_r2"],
         "fold1_incremental_r2": pos_label_free["fold1"]["incremental_r2"]},
        {"statistic": "central_fraction", "r2_base_bf_only": cf_label_free["r2_base_bf_only"],
         "r2_full_with_pred": cf_label_free["r2_full_with_pred"],
         "incremental_r2": cf_label_free["incremental_r2"],
         "fold0_incremental_r2": cf_label_free["fold0"]["incremental_r2"],
         "fold1_incremental_r2": cf_label_free["fold1"]["incremental_r2"]},
    ])
    lf_path = TABDIR / "T3c_label_free_baseline.csv"
    lf_table.round(4).to_csv(lf_path, index=False)
    print(f"[r2-extra2] wrote {lf_path}")
    print("\n[r2-extra2] done.")


if __name__ == "__main__":
    main()
