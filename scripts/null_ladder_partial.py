"""the null ladder addendum -- partial correlation, size-free null, shape-controlled delta,
sign-flipped BF-identity.

CPU only. No GPU pass, no new inference. Reuses only cached per-cell scalars
already on disk:
    outputs/paper_recon/percell/r1_f{0,1}.pkl.gz   (pos/cf pred+real, mask_area, class, time_label)
    outputs/paper_recon/percell/r2_nulls.pkl.gz    (pearson_own_matched, pearson_mask_prior,
                                                     pearson_bf_identity, class, fold)

Merges results into metrics.json['r2'] (does not overwrite the existing the null ladder
sub-keys written by null_ladder.py).

1. Partial correlation: residualize pred and real on [9 strata dummies +
   mask_area degree-3 polynomial], correlate residuals. Bootstrap CI via
   full refit-on-resample (not just residual resampling). Also reports
   incremental R^2 of real ~ (strata+size) vs real ~ (strata+size+pred).
2. Size-free null: shuffle within class x time_label ONLY (no mask_area
   match) -> three-way decomposition of the naive pooled r into
   group / size / residual cell-specific components.
3. Shape-controlled delta: per-cell (pearson_own_matched - pearson_mask_prior),
   bootstrap CI, overall and per class -- same treatment Delta_specific got.
4. BF-identity, sign-flipped: report -BF alongside the original BF-identity.
   Pearson(-X,Y) = -Pearson(X,Y) exactly, so this is a pure sign flip of the
   already-cached per-cell values, not a recomputation.

Run from project root:
    python scripts/null_ladder_partial.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import PERCELDIR, TABDIR, SEED, bootstrap_ci, load_metrics_json, update_metrics_json
from null_ladder import _pearson, _stratum_weighted_r

N_BOOT = 300


# ---------------------------------------------------------------------------
# 1. Partial correlation + incremental R^2
# ---------------------------------------------------------------------------

def _design_matrix(df: pd.DataFrame) -> np.ndarray:
    strata = pd.get_dummies(df["class"].astype(str) + "_" + df["time_label"].astype(str),
                            drop_first=True).values.astype(np.float64)
    area = df["mask_area"].values.astype(np.float64).reshape(-1, 1)
    area_z = (area - area.mean()) / (area.std() + 1e-8)
    poly = PolynomialFeatures(degree=3, include_bias=False)
    area_poly = poly.fit_transform(area_z)   # [area_z, area_z^2, area_z^3]
    return np.hstack([strata, area_poly])


def _residualize(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, LinearRegression]:
    reg = LinearRegression().fit(X, y)
    return y - reg.predict(X), reg


def partial_correlation_report(name: str, df: pd.DataFrame, pred_col: str, real_col: str, seed: int) -> dict:
    d = df.dropna(subset=[pred_col, real_col, "mask_area", "class", "time_label"]).reset_index(drop=True)
    X = _design_matrix(d)
    y_pred = d[pred_col].values.astype(np.float64)
    y_real = d[real_col].values.astype(np.float64)
    n = len(d)

    resid_pred, _ = _residualize(X, y_pred)
    resid_real, reg_real_base = _residualize(X, y_real)
    partial_r_point = _pearson(resid_pred, resid_real)

    r2_base = reg_real_base.score(X, y_real)
    X_full = np.hstack([X, y_pred.reshape(-1, 1)])
    reg_real_full = LinearRegression().fit(X_full, y_real)
    r2_full = reg_real_full.score(X_full, y_real)
    incr_r2_point = r2_full - r2_base

    rng = np.random.default_rng(seed)
    boot_r = np.empty(N_BOOT)
    boot_incr_r2 = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        Xb, ypb, yrb = X[idx], y_pred[idx], y_real[idx]
        rp, _ = _residualize(Xb, ypb)
        rr, reg_rb = _residualize(Xb, yrb)
        boot_r[b] = _pearson(rp, rr)
        r2b_base = reg_rb.score(Xb, yrb)
        Xb_full = np.hstack([Xb, ypb.reshape(-1, 1)])
        r2b_full = LinearRegression().fit(Xb_full, yrb).score(Xb_full, yrb)
        boot_incr_r2[b] = r2b_full - r2b_base

    r_lo, r_hi = np.percentile(boot_r, [2.5, 97.5])
    r2_lo, r2_hi = np.percentile(boot_incr_r2, [2.5, 97.5])

    print(f"\n[r2-extra] {name} -- partial correlation (controls: 9 strata dummies + mask_area^1,2,3):")
    print(f"  partial r = {partial_r_point:.4f}  [{r_lo:.4f}, {r_hi:.4f}]  (n_boot={N_BOOT}, n={n:,})")
    print(f"  R^2(real ~ strata+size)         = {r2_base:.4f}")
    print(f"  R^2(real ~ strata+size+pred)    = {r2_full:.4f}")
    print(f"  incremental R^2 (pred's unique contribution) = {incr_r2_point:.4f}  [{r2_lo:.4f}, {r2_hi:.4f}]")

    return {
        "partial_r": partial_r_point, "partial_r_ci_lo": r_lo, "partial_r_ci_hi": r_hi,
        "r2_base_strata_size": r2_base, "r2_full_with_pred": r2_full,
        "incremental_r2": incr_r2_point, "incremental_r2_ci_lo": r2_lo, "incremental_r2_ci_hi": r2_hi,
        "n": n, "n_boot": N_BOOT,
    }


# ---------------------------------------------------------------------------
# 2. Size-free null (group-only shuffle, no mask_area match)
# ---------------------------------------------------------------------------

def _group_only_partner(sub_df: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random derangement-style partner within (class,time_label) only -- no size match."""
    n = len(sub_df)
    strata = (sub_df["class"].astype(str) + "_" + sub_df["time_label"].astype(str)).values
    rng = np.random.default_rng(seed)
    partner = np.arange(n)
    valid = np.zeros(n, dtype=bool)
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        if len(idx) < 2:
            continue
        perm = rng.permutation(idx)
        shifted = np.roll(perm, -1)
        partner[perm] = shifted
        valid[perm] = True
    return partner, valid


def size_free_decomposition(name: str, pred_col: str, real_col: str, seed: int = SEED) -> dict:
    rows = []
    for fold in (0, 1):
        df = pd.read_pickle(PERCELDIR / f"r1_f{fold}.pkl.gz").reset_index(drop=True)
        partner, valid = _group_only_partner(df, seed)
        sub = df.loc[valid, [pred_col, real_col, "class", "time_label"]].copy()
        sub["real_group_shuffled"] = df[real_col].values[partner][valid]
        sub["fold"] = fold
        rows.append(sub)
    pooled = pd.concat(rows, ignore_index=True)
    strata_all = (pooled["class"].astype(str) + "_" + pooled["time_label"].astype(str)).values

    pred = pooled[pred_col].values.astype(np.float64)
    real = pooled[real_col].values.astype(np.float64)
    real_group_shuffled = pooled["real_group_shuffled"].values.astype(np.float64)

    a_val = _pearson(pred, real)                                              # naive pooled matched
    c_val, c_strata, c_n = _stratum_weighted_r(pred, real, strata_all)         # within-stratum matched
    e_val, e_strata, e_n = _stratum_weighted_r(pred, real_group_shuffled, strata_all)  # group-only shuffle, no size match

    print(f"\n[r2-extra] {name} -- size-free null (shuffle on class x time_label only, no mask_area match):")
    print(f"  (a) naive pooled matched:                r={a_val:.4f}")
    print(f"  (c) within-stratum matched:              r={c_val:.4f}  ({c_strata} strata, n={c_n:,})")
    print(f"  (e) within-stratum, GROUP-ONLY shuffled: r={e_val:.4f}  ({e_strata} strata, n={e_n:,})  <- size unconstrained")
    return {"a_naive_pooled_matched": a_val, "c_within_stratum_matched": c_val,
           "e_within_stratum_group_only_shuffled": e_val, "e_n_strata": e_strata, "e_n_cells": e_n}


def report_three_way(name: str, size_free: dict, existing_stratum_report: dict) -> dict:
    a = size_free["a_naive_pooled_matched"]
    c = size_free["c_within_stratum_matched"]
    e = size_free["e_within_stratum_group_only_shuffled"]
    d = existing_stratum_report["d_within_stratum_shuffled"]   # from the original the null ladder run (size-matched shuffle)

    group_component = a - c
    size_component = d - e
    residual_component = c - d
    telescoped = e + group_component + size_component + residual_component

    print(f"\n[r2-extra] {name} -- three-way decomposition of naive pooled r={a:.4f}:")
    print(f"  floor (within-stratum, no group, no size, no identity): e = {e:.4f}")
    print(f"  + group component  (a - c):                                  {group_component:+.4f}")
    print(f"  + size component   (d - e):                                  {size_component:+.4f}")
    print(f"  + residual cell-specific component (c - d):                  {residual_component:+.4f}")
    print(f"  = telescoped total: {telescoped:.4f}  (should equal a={a:.4f}; diff={telescoped - a:.2e})")

    return {
        "a": a, "c": c, "d": d, "e": e,
        "group_component_a_minus_c": group_component,
        "size_component_d_minus_e": size_component,
        "residual_component_c_minus_d": residual_component,
        "telescoped_check": telescoped,
    }


# ---------------------------------------------------------------------------
# 3. Shape-controlled delta: model minus mask-prior
# ---------------------------------------------------------------------------

def shape_controlled_delta(r2_df: pd.DataFrame) -> dict:
    delta = (r2_df["pearson_own_matched"] - r2_df["pearson_mask_prior"]).values
    v, lo, hi = bootstrap_ci(delta)
    print(f"\n[r2-extra] shape-controlled delta (model - mask-prior), own-marker Pearson:")
    print(f"  overall: {v:.4f}  [{lo:.4f}, {hi:.4f}]  n={len(delta):,}")
    result = {"overall": {"value": v, "ci_low": lo, "ci_high": hi, "n": int(len(delta))}}
    for cls, g in r2_df.groupby("class"):
        d = (g["pearson_own_matched"] - g["pearson_mask_prior"]).values
        v, lo, hi = bootstrap_ci(d)
        print(f"  class={cls}: {v:.4f}  [{lo:.4f}, {hi:.4f}]  n={len(d):,}")
        result[cls] = {"value": v, "ci_low": lo, "ci_high": hi, "n": int(len(d))}
    return result


# ---------------------------------------------------------------------------
# 4. BF-identity, sign-flipped
# ---------------------------------------------------------------------------

def bf_identity_both_signs(r2_df: pd.DataFrame) -> dict:
    bf = r2_df["pearson_bf_identity"].values
    neg_bf = -bf
    v_pos, lo_pos, hi_pos = bootstrap_ci(bf)
    v_neg, lo_neg, hi_neg = bootstrap_ci(neg_bf)
    print(f"\n[r2-extra] BF-identity, both signs (Pearson(-X,Y) = -Pearson(X,Y) exactly -- pure sign flip, no recomputation):")
    print(f"  raw BF (as originally defined):  {v_pos:.4f}  [{lo_pos:.4f}, {hi_pos:.4f}]")
    print(f"  -BF (charitable, inverted contrast): {v_neg:.4f}  [{lo_neg:.4f}, {hi_neg:.4f}]")
    print( "  Mechanism: brightfield is a transmitted-light/absorption signal -- dense cell body "
          "material attenuates transmitted light (appears DARKER); fluorescence is an emission "
          "signal -- the same dense/expressing material emits MORE photons (appears BRIGHTER). "
          "Raw BF used directly as a stain prediction therefore has the right spatial structure "
          "but the wrong intensity polarity, producing a strong NEGATIVE correlation. -BF flips "
          "the polarity and gives the charitable reading of 'how good is a pure shape/location "
          "cue with no learned marker-specific content'.")
    return {
        "raw_bf": {"value": v_pos, "ci_low": lo_pos, "ci_high": hi_pos},
        "neg_bf": {"value": v_neg, "ci_low": lo_neg, "ci_high": hi_neg},
        "mechanism_note": ("brightfield = transmitted-light absorption (dense material -> darker); "
                           "fluorescence = emission (dense/expressing material -> brighter); raw BF "
                           "as a stain predictor has correct shape, inverted intensity polarity."),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    r1_paths = {f: PERCELDIR / f"r1_f{f}.pkl.gz" for f in (0, 1)}
    r2_path = PERCELDIR / "r2_nulls.pkl.gz"
    for p in list(r1_paths.values()) + [r2_path]:
        assert p.exists(), f"missing cached file: {p}  (run reconstruction_fidelity.py and null_ladder.py first)"

    r1_df = pd.concat([pd.read_pickle(r1_paths[f]) for f in (0, 1)], ignore_index=True)
    r2_df = pd.read_pickle(r2_path)

    existing_r2 = load_metrics_json().get("r2", {})
    pos_stratum_report = existing_r2.get("positivity_null_stratum_report")
    cf_stratum_report = existing_r2.get("central_fraction_null_stratum_report")
    assert pos_stratum_report and cf_stratum_report, (
        "metrics.json['r2'] missing positivity/central_fraction stratum reports -- run null_ladder.py first"
    )

    print("=" * 70)
    print("[r2-extra] 1. PARTIAL CORRELATION + INCREMENTAL R^2")
    print("=" * 70)
    pos_partial = partial_correlation_report("positivity", r1_df, "pos_pred_own", "pos_real_own", seed=SEED)
    cf_partial = partial_correlation_report("central fraction", r1_df, "cf_pred_own", "cf_real_own", seed=SEED + 1)

    print("\n" + "=" * 70)
    print("[r2-extra] 2. SIZE-FREE NULL + THREE-WAY DECOMPOSITION")
    print("=" * 70)
    pos_size_free = size_free_decomposition("positivity", "pos_pred_own", "pos_real_own", seed=SEED)
    cf_size_free = size_free_decomposition("central fraction", "cf_pred_own", "cf_real_own", seed=SEED)
    pos_decomp = report_three_way("positivity", pos_size_free, pos_stratum_report)
    cf_decomp = report_three_way("central fraction", cf_size_free, cf_stratum_report)

    print("\n" + "=" * 70)
    print("[r2-extra] 3. SHAPE-CONTROLLED DELTA (model - mask-prior)")
    print("=" * 70)
    shape_delta = shape_controlled_delta(r2_df)

    print("\n" + "=" * 70)
    print("[r2-extra] 4. BF-IDENTITY, SIGN-FLIPPED")
    print("=" * 70)
    bf_signs = bf_identity_both_signs(r2_df)

    merged_r2 = dict(existing_r2)
    merged_r2["partial_correlation"] = {"positivity": pos_partial, "central_fraction": cf_partial}
    merged_r2["size_free_null_decomposition"] = {"positivity": pos_decomp, "central_fraction": cf_decomp}
    merged_r2["shape_controlled_delta_model_minus_mask_prior"] = shape_delta
    merged_r2["bf_identity_sign_flip"] = bf_signs
    update_metrics_json("r2", merged_r2)
    print("\n[r2-extra] metrics.json['r2'] updated (merged, existing keys preserved).")

    agg = pd.DataFrame([
        {"statistic": "positivity", **{k: v for k, v in pos_partial.items() if not isinstance(v, dict)}},
        {"statistic": "central_fraction", **{k: v for k, v in cf_partial.items() if not isinstance(v, dict)}},
    ])
    agg_path = TABDIR / "T3b_partial_correlation.csv"
    agg.round(4).to_csv(agg_path, index=False)
    print(f"[r2-extra] wrote {agg_path}")
    print("\n[r2-extra] done.")


if __name__ == "__main__":
    main()
