"""The positivity/central-fraction result and its calibration.

Pure post-processing of the fidelity analysis' per-cell cache -- no new GPU pass.

Requires outputs/paper_recon/percell/r1_f{0,1}.pkl.gz (run reconstruction_fidelity.py first).

Run from project root:
    python scripts/positivity_calibration.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats as sstats

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import (
    PERCELDIR, TABDIR, SINGLE_W, DOUBLE_W, CLASS_COLOR,
    bootstrap_ci, metrics_leaf, update_metrics_json, save_fig,
)

CLASS_LABEL = {"a": "Astrocyte", "n": "Neuron", "o": "Oligodendrocyte"}


def _regression_stats(x: np.ndarray, y: np.ndarray) -> dict:
    """x=pred, y=real. Returns pearson r, spearman rho, R^2, OLS slope/intercept (y~x)."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return dict(pearson_r=float("nan"), spearman_rho=float("nan"), r2=float("nan"),
                    slope=float("nan"), intercept=float("nan"), n=int(len(x)))
    r, _ = sstats.pearsonr(x, y)
    rho, _ = sstats.spearmanr(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(((y - y_hat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")
    return dict(pearson_r=float(r), spearman_rho=float(rho), r2=float(r2),
               slope=float(slope), intercept=float(intercept), n=int(len(x)))


def _bland_altman(x: np.ndarray, y: np.ndarray) -> dict:
    """x=pred, y=real. mean=(x+y)/2, diff=x-y."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    diff = x - y
    mean = (x + y) / 2
    bias = float(diff.mean())
    sd = float(diff.std())
    return {"bias": bias, "loa_lo": bias - 1.96 * sd, "loa_hi": bias + 1.96 * sd,
           "mean": mean, "diff": diff}


def fig_pos_scatter(df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_W, 2.6))

    # (a) predicted vs real positivity hexbin, identity + fit
    ax = axes[0]
    x, y = df["pos_pred_own"].values, df["pos_real_own"].values
    ok = np.isfinite(x) & np.isfinite(y)
    hb = ax.hexbin(x[ok], y[ok], gridsize=40, cmap="Blues", mincnt=1)
    lims = [min(x[ok].min(), y[ok].min()), max(x[ok].max(), y[ok].max())]
    ax.plot(lims, lims, "k--", lw=0.7, label="identity")
    slope, intercept = np.polyfit(x[ok], y[ok], 1)
    xs = np.linspace(lims[0], lims[1], 50)
    ax.plot(xs, slope * xs + intercept, color="red", lw=0.8, label=f"fit (slope={slope:.2f})")
    ax.set_xlabel("pos_pred_own"); ax.set_ylabel("pos_real_own")
    ax.legend(fontsize=5.5); ax.set_title("(a) positivity: pred vs real", fontsize=7)

    # (b) Bland-Altman
    ax = axes[1]
    ba = _bland_altman(x, y)
    ax.scatter(ba["mean"], ba["diff"], s=2, alpha=0.15, color="steelblue")
    ax.axhline(ba["bias"], color="red", lw=0.8, label=f"bias={ba['bias']:.3f}")
    ax.axhline(ba["loa_hi"], color="gray", ls="--", lw=0.7, label="95% LoA")
    ax.axhline(ba["loa_lo"], color="gray", ls="--", lw=0.7)
    ax.set_xlabel("mean(pred, real)"); ax.set_ylabel("pred - real")
    ax.legend(fontsize=5.5); ax.set_title("(b) Bland-Altman", fontsize=7)

    # (c) Pearson (own-marker) vs real-positivity decile
    ax = axes[2]
    d = df.dropna(subset=["pos_real_own", "pearson_own"]).copy()
    d["decile"] = pd.qcut(d["pos_real_own"], 10, labels=False, duplicates="drop")
    dec_means = d.groupby("decile")["pearson_own"].mean()
    ax.plot(dec_means.index, dec_means.values, "o-", color="steelblue")
    ax.set_xlabel("real-positivity decile (0=dim, 9=bright)")
    ax.set_ylabel("mean own-marker Pearson r")
    ax.set_title("(c) fidelity vs brightness", fontsize=7)

    fig.tight_layout()
    save_fig(fig, "F_pos_scatter")


def main() -> None:
    r1_paths = {f: PERCELDIR / f"r1_f{f}.pkl.gz" for f in (0, 1)}
    for f in (0, 1):
        assert r1_paths[f].exists(), f"the fidelity analysis must run first: missing {r1_paths[f]}"
    df = pd.concat([pd.read_pickle(r1_paths[f]) for f in (0, 1)], ignore_index=True)

    print("[r5] === positivity: pred vs real ===")
    pos_overall = _regression_stats(df["pos_pred_own"].values, df["pos_real_own"].values)
    print(f"  overall: r={pos_overall['pearson_r']:.4f} rho={pos_overall['spearman_rho']:.4f} "
         f"the null ladder={pos_overall['r2']:.4f} slope={pos_overall['slope']:.4f} n={pos_overall['n']:,}")
    pos_per_class = {}
    for cls, g in df.groupby("class"):
        pos_per_class[cls] = _regression_stats(g["pos_pred_own"].values, g["pos_real_own"].values)
        print(f"  class={cls}: r={pos_per_class[cls]['pearson_r']:.4f} "
             f"slope={pos_per_class[cls]['slope']:.4f} n={pos_per_class[cls]['n']:,}")

    print("\n[r5] === central fraction: pred vs real (the r~0.97 headline) ===")
    cf_df = df.dropna(subset=["cf_pred_own", "cf_real_own"])
    cf_overall = _regression_stats(cf_df["cf_pred_own"].values, cf_df["cf_real_own"].values)
    print(f"  overall: r={cf_overall['pearson_r']:.4f} rho={cf_overall['spearman_rho']:.4f} "
         f"the null ladder={cf_overall['r2']:.4f} slope={cf_overall['slope']:.4f} n={cf_overall['n']:,}")
    cf_per_class = {}
    for cls, g in cf_df.groupby("class"):
        cf_per_class[cls] = _regression_stats(g["cf_pred_own"].values, g["cf_real_own"].values)
        print(f"  class={cls}: r={cf_per_class[cls]['pearson_r']:.4f} "
             f"slope={cf_per_class[cls]['slope']:.4f} n={cf_per_class[cls]['n']:,}")

    ba_pos = _bland_altman(df["pos_pred_own"].values, df["pos_real_own"].values)
    ba_cf = _bland_altman(cf_df["cf_pred_own"].values, cf_df["cf_real_own"].values)
    print(f"\n[r5] Bland-Altman positivity: bias={ba_pos['bias']:.4f}  "
         f"LoA=[{ba_pos['loa_lo']:.4f}, {ba_pos['loa_hi']:.4f}]")
    print(f"[r5] Bland-Altman central-fraction: bias={ba_cf['bias']:.4f}  "
         f"LoA=[{ba_cf['loa_lo']:.4f}, {ba_cf['loa_hi']:.4f}]")

    regime_note = ("ranking preserved, absolute intensity compressed" if abs(pos_overall["slope"] - 1) > 0.15
                   else "slope near 1: both ranking and absolute scale preserved")
    print(f"[r5] regime: {regime_note} (slope={pos_overall['slope']:.3f})")

    r5_metrics = {
        "positivity": {"overall": pos_overall, "per_class": pos_per_class,
                       "bland_altman": {"bias": ba_pos["bias"], "loa_lo": ba_pos["loa_lo"], "loa_hi": ba_pos["loa_hi"]},
                       "regime_note": regime_note},
        "central_fraction": {"overall": cf_overall, "per_class": cf_per_class,
                             "bland_altman": {"bias": ba_cf["bias"], "loa_lo": ba_cf["loa_lo"], "loa_hi": ba_cf["loa_hi"]}},
    }
    update_metrics_json("r5", r5_metrics)

    agg_rows = [{"metric": "positivity", "group": "overall", **pos_overall}]
    for cls, s in pos_per_class.items():
        agg_rows.append({"metric": "positivity", "group": cls, **s})
    agg_rows.append({"metric": "central_fraction", "group": "overall", **cf_overall})
    for cls, s in cf_per_class.items():
        agg_rows.append({"metric": "central_fraction", "group": cls, **s})
    agg_df = pd.DataFrame(agg_rows)
    agg_path = TABDIR / "T_r5_positivity.csv"
    agg_df.round(4).to_csv(agg_path, index=False)
    print(f"\n[r5] wrote {agg_path}")

    print("\n[r5] === GREEN-LIGHT CHECK ===")
    print(f"  central-fraction r={cf_overall['pearson_r']:.4f} vs expected ~0.97: "
         f"{'PASS' if abs(cf_overall['pearson_r'] - 0.97) < 0.05 else 'REVIEW -- deviates >0.05 from expected'}")

    print("\n[r5] plotting F_pos_scatter ...")
    fig_pos_scatter(df)
    print("[r5] done.")


if __name__ == "__main__":
    main()
