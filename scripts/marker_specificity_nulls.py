"""Specificity nulls. CPU only, no GPU, no training.

Extends the specificity analysis's marker-identity confusion analysis, which reported agreement
against the flat chance line 1/3 -- not the correct reference when marginals
are unbalanced (they are: real-dominant counts are GFAP=43,277 / Olig2=27,807
/ NeuN=49,840). Adds Cohen's kappa, a majority-class baseline, a
marginal-matched permutation null (the correct reference line), full
per-marker precision/recall/F1, a real-vs-real cross-channel reference for
the bleed numbers (without which bleed_gfap/olig2/neun cannot be
interpreted), and a pre-registered high-margin (unambiguous-cell) secondary
stratification.

Items 1-4, 6 reuse only the fidelity analysis' cached per-cell positivity vectors -- pure numpy/
pandas/sklearn, no image I/O. Item 5 (real-vs-real) needs the raw fluorescence
images (StemCellDataset + ValTransform, same as R1/R4 used) but never touches
the model or CUDA -- image normalisation and Pearson correlation only.

Updates (not a new asset version -- outputs/paper_recon/ is the mutable
working area; paper/assets/v1/ stays frozen as-is until a v2 freeze is
requested):
    outputs/paper_recon/figs/F_spec_bars.*   (marginal-matched null replaces
                                              1/3 as primary reference line;
                                              1/3 kept as secondary annotation;
                                              majority-class baseline added)
    outputs/paper_recon/FIGURE_MANIFEST.md   (mandatory caveat added to the
                                              F_spec_bars entry)
    outputs/paper_recon/metrics.json['r4b']
    outputs/paper_recon/tables/T_r4b_specificity_nulls.csv

Run from project root:
    python scripts/marker_specificity_nulls.py
"""
from __future__ import annotations

import dataclasses
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.dataset import build_cell_inventory, load_mask_cache, make_split, StemCellDataset
from src.transforms import ValTransform
from src.train_stage1 import _OWN_CH

from _common import (
    PERCELDIR, TABDIR, FIGDIR, SEED, SINGLE_W, OKABE_ITO,
    bootstrap_ci, update_metrics_json, save_fig,
)

MARKER_NAMES = ["GFAP", "Olig2", "NeuN"]
IDX_TO_CLASS = {0: "a", 1: "n", 2: "o"}
CLASS_NAME = {"a": "Astrocyte", "n": "Neuron", "o": "Oligodendrocyte"}
N_PERM = 1000
N_BOOT_KAPPA = 1000


def _zscore_argmax(pos: np.ndarray) -> np.ndarray:
    z = (pos - pos.mean(axis=0, keepdims=True)) / (pos.std(axis=0, keepdims=True) + 1e-8)
    return z.argmax(axis=1), z


# ---------------------------------------------------------------------------
# Item 5: real-vs-real cross-channel reference (CPU image pass, no model/CUDA)
# ---------------------------------------------------------------------------

def compute_real_vs_real_bleed(max_cells: int = 0) -> pd.DataFrame:
    rows = []
    for fold in (0, 1):
        cfg = dataclasses.replace(Config.default(), FOLD=fold)
        cells = build_cell_inventory(cfg)
        masks = load_mask_cache(cfg)
        test_df = make_split(cells, fold=fold, split="test")
        if max_cells > 0:
            test_df = test_df.sample(n=min(max_cells, len(test_df)), random_state=SEED).reset_index(drop=True)

        ds = StemCellDataset(test_df, cfg, ValTransform(cfg), masks)
        loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS)

        for batch in tqdm(loader, desc=f"r4b real-vs-real fold{fold}", unit="batch"):
            target = batch["image"][:, 1:4].numpy()      # [B,3,H,W] real channels only -- no BF, no model
            mask = batch["mask"].numpy().astype(bool)
            class_idx = batch["class_idx"].numpy()
            B = target.shape[0]
            for b in range(B):
                cls = int(class_idx[b])
                own_ch = _OWN_CH[cls]
                other_chs = [c for c in range(3) if c != own_ch]
                m = mask[b]
                if int(m.sum()) < 2:
                    continue
                for oc in other_chs:
                    p = target[b, own_ch][m]; r = target[b, oc][m]
                    pc, rc = p - p.mean(), r - r.mean()
                    denom = np.sqrt((pc * pc).sum() * (rc * rc).sum())
                    corr = float((pc * rc).sum() / denom) if denom > 1e-12 else float("nan")
                    rows.append({
                        "fold": fold, "class": IDX_TO_CLASS[cls],
                        "bleed_real_channel": MARKER_NAMES[oc].lower(),
                        "corr": corr,
                    })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figure: F_spec_bars, updated reference lines
# ---------------------------------------------------------------------------

def fig_spec_bars_updated(per_class_agree: dict, marginal_null_mean: float, marginal_null_ci: tuple,
                          majority_baseline: float) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(SINGLE_W, 2.6))
    labels = list(per_class_agree.keys())
    vals = [per_class_agree[k] for k in labels]
    colors = [OKABE_ITO["green"], OKABE_ITO["vermillion"], OKABE_ITO["orange"]]
    ax.bar(range(len(labels)), vals, color=colors, width=0.55)

    ax.axhspan(marginal_null_ci[0], marginal_null_ci[1], color=OKABE_ITO["blue"], alpha=0.15)
    ax.axhline(marginal_null_mean, color=OKABE_ITO["blue"], lw=1.2,
               label=f"marginal-matched null ({marginal_null_mean:.3f})")
    ax.axhline(majority_baseline, color=OKABE_ITO["purple"], ls="-.", lw=1.0,
               label=f"majority-class baseline ({majority_baseline:.3f})")
    ax.axhline(1 / 3, color="gray", ls=":", lw=0.8, label="1/3 (secondary; wrong under unbalanced marginals)")

    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_ylabel("Specificity agreement")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=5.5, loc="upper right")
    ax.set_title("the specificity analysis: per-class agreement vs. correct references", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "F_spec_bars")


def update_figure_manifest_caveat() -> None:
    path = FIGDIR.parent / "FIGURE_MANIFEST.md"
    text = path.read_text(encoding="utf-8")
    marker = "## F_spec_bars"
    if marker not in text:
        print("[r4b] WARNING: F_spec_bars entry not found in FIGURE_MANIFEST.md, skipping caveat insert.")
        return
    lines = text.splitlines()
    out = []
    i = 0
    while i < len(lines):
        out.append(lines[i])
        if lines[i].strip().startswith(marker):
            # insert/replace the following block up to the next "## " heading
            i += 1
            block = []
            while i < len(lines) and not lines[i].startswith("## "):
                block.append(lines[i])
                i += 1
            new_block = [
                "- **plots:** per-class marker-specificity agreement, with the marginal-matched "
                "permutation null (1000 draws) as the primary reference line, majority-class "
                "baseline as a second reference, and 1/3 kept only as a secondary annotation.",
                "- **source:** percell/r1_f{0,1}.pkl.gz (positivity vectors); "
                "metrics.json['r4b'] (kappa, majority baseline, marginal-matched null)",
                "- **n:** 120,924",
                "- **caveat (MANDATORY):** agreement must never be quoted against 1/3 alone -- "
                "the real-dominant marginals are unbalanced (GFAP 43,277 / Olig2 27,807 / "
                "NeuN 49,840), so 1/3 understates chance. Cohen's kappa and the majority-class "
                "baseline must travel with this figure wherever it is cited.",
                "- **caveat (carried over from the specificity analysis):** oligodendrocyte agreement (0.217) is BELOW "
                "the astrocyte/neuron level and worth noting as a real weakness, not smoothed "
                "over. Astrocyte agreement (0.412) is also barely above the majority-class "
                "baseline (0.412) -- effectively indistinguishable from always guessing NeuN.",
            ]
            existing_checkmarks = [ln for ln in block if ln.strip().startswith("- [x]")]
            out.extend(new_block)
            out.extend(existing_checkmarks)
            continue
        i += 1
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"[r4b] FIGURE_MANIFEST.md F_spec_bars entry updated with mandatory caveat.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    r1_paths = {f: PERCELDIR / f"r1_f{f}.pkl.gz" for f in (0, 1)}
    for f in (0, 1):
        assert r1_paths[f].exists(), f"the fidelity analysis must run first: missing {r1_paths[f]}"
    r1_df = pd.concat([pd.read_pickle(r1_paths[f]) for f in (0, 1)], ignore_index=True)

    pos_pred = r1_df[["pos_pred_gfap", "pos_pred_olig2", "pos_pred_neun"]].values.astype(np.float64)
    pos_real = r1_df[["pos_real_gfap", "pos_real_olig2", "pos_real_neun"]].values.astype(np.float64)
    pred_dom, _ = _zscore_argmax(pos_pred)
    real_dom, z_real = _zscore_argmax(pos_real)
    fold_arr = r1_df["fold"].values

    # ---------------- 1. Cohen's kappa ----------------
    kappa_overall = float(cohen_kappa_score(real_dom, pred_dom))
    rng = np.random.default_rng(SEED)
    n = len(real_dom)
    kappa_boot = np.empty(N_BOOT_KAPPA)
    for b in range(N_BOOT_KAPPA):
        idx = rng.integers(0, n, n)
        kappa_boot[b] = cohen_kappa_score(real_dom[idx], pred_dom[idx])
    kappa_lo, kappa_hi = np.percentile(kappa_boot, [2.5, 97.5])
    kappa_fold = {}
    for fold in (0, 1):
        m = fold_arr == fold
        kappa_fold[fold] = float(cohen_kappa_score(real_dom[m], pred_dom[m]))

    print(f"[r4b] 1. Cohen's kappa: {kappa_overall:.4f}  [{kappa_lo:.4f}, {kappa_hi:.4f}]  "
         f"(n_boot={N_BOOT_KAPPA})  fold0={kappa_fold[0]:.4f}  fold1={kappa_fold[1]:.4f}")

    # ---------------- 2. Majority-class baseline ----------------
    counts = np.bincount(real_dom, minlength=3)
    majority_label = int(counts.argmax())
    majority_agree = float((real_dom == majority_label).mean())
    print(f"[r4b] 2. Majority-class baseline: always predict {MARKER_NAMES[majority_label]} "
         f"-> agreement={majority_agree:.4f}  (real marginal counts: "
         f"{dict(zip(MARKER_NAMES, counts.tolist()))})")

    # ---------------- 3. Marginal-matched permutation null ----------------
    perm_agree = np.empty(N_PERM)
    for p in range(N_PERM):
        perm = rng.permutation(pred_dom)
        perm_agree[p] = (perm == real_dom).mean()
    marginal_null_mean = float(perm_agree.mean())
    marginal_null_ci = (float(np.percentile(perm_agree, 2.5)), float(np.percentile(perm_agree, 97.5)))
    print(f"[r4b] 3. Marginal-matched null ({N_PERM} draws): mean={marginal_null_mean:.4f}  "
         f"95% interval=[{marginal_null_ci[0]:.4f}, {marginal_null_ci[1]:.4f}]  "
         f"(replaces 1/3={1/3:.4f} as the F_spec_bars reference line)")

    # ---------------- 4. precision/recall/F1 + marginals ----------------
    precision, recall, f1, support = precision_recall_fscore_support(
        real_dom, pred_dom, labels=[0, 1, 2], zero_division=0)
    pred_marginal = np.bincount(pred_dom, minlength=3)
    real_marginal = np.bincount(real_dom, minlength=3)
    print("[r4b] 4. Per-marker precision/recall/F1 (rows=real, cols=predicted convention):")
    pr_table = []
    for k in range(3):
        print(f"       {MARKER_NAMES[k]:>6}: recall={recall[k]:.4f}  precision={precision[k]:.4f}  "
             f"F1={f1[k]:.4f}  real_marginal={int(real_marginal[k])}  pred_marginal={int(pred_marginal[k])}")
        pr_table.append({
            "marker": MARKER_NAMES[k], "recall": float(recall[k]), "precision": float(precision[k]),
            "f1": float(f1[k]), "real_marginal": int(real_marginal[k]), "pred_marginal": int(pred_marginal[k]),
        })

    # ---------------- overall agreement + per-class (for the figure) ----------------
    match = pred_dom == real_dom
    agree_overall = float(match.mean())
    per_class_agree = {}
    for cls, g_idx in r1_df.groupby("class").groups.items():
        idx = np.array(g_idx)
        per_class_agree[CLASS_NAME[cls]] = float(match[idx].mean())

    # ---------------- 5. real-vs-real cross-channel reference ----------------
    print("\n[r4b] 5. real-vs-real cross-channel reference (CPU image pass, no model/CUDA) ...")
    real_bleed_df = compute_real_vs_real_bleed()
    real_bleed_path = PERCELDIR / "r4b_real_vs_real.pkl.gz"
    real_bleed_df.to_pickle(real_bleed_path)
    real_vs_real_summary = {}
    for ch in ["gfap", "olig2", "neun"]:
        vals = real_bleed_df.loc[real_bleed_df["bleed_real_channel"] == ch, "corr"].values
        v, lo, hi = bootstrap_ci(vals)
        real_vs_real_summary[f"bleed_real_{ch}"] = {"value": v, "ci_low": lo, "ci_high": hi, "n": int(len(vals))}
        print(f"       bleed_real_{ch}: {v:.4f}  [{lo:.4f},{hi:.4f}]  n={len(vals):,}  "
             f"(compare against the specificity analysis's bleed_{ch}, predicted-own vs real-other)")

    # ---------------- 6. pre-registered high-margin stratification ----------------
    z_sorted = np.sort(z_real, axis=1)[:, ::-1]
    margin = z_sorted[:, 0] - z_sorted[:, 1]
    q75 = np.percentile(margin, 75)
    high_margin_mask = margin >= q75
    agree_high_margin = float(match[high_margin_mask].mean())
    agree_low_margin = float(match[~high_margin_mask].mean())
    print(f"\n[r4b] 6. Pre-registered high-margin stratification (top quartile of real "
         f"positivity margin, n={int(high_margin_mask.sum()):,}):")
    print(f"       ALL CELLS (headline, unchanged): {agree_overall:.4f}  n={n:,}")
    print(f"       high-margin (unambiguous) subset: {agree_high_margin:.4f}  n={int(high_margin_mask.sum()):,}")
    print(f"       low-margin (near-tie) subset:     {agree_low_margin:.4f}  n={int((~high_margin_mask).sum()):,}"
         f"  (near-random by construction, as expected)")

    # ---------------- persist ----------------
    r4b_metrics = {
        "cohen_kappa": {"value": kappa_overall, "ci_low": float(kappa_lo), "ci_high": float(kappa_hi),
                       "n_boot": N_BOOT_KAPPA, "fold0": kappa_fold[0], "fold1": kappa_fold[1]},
        "majority_class_baseline": {"label": MARKER_NAMES[majority_label], "agreement": majority_agree,
                                    "real_marginal_counts": dict(zip(MARKER_NAMES, counts.tolist()))},
        "marginal_matched_null": {"mean": marginal_null_mean, "ci_lo": marginal_null_ci[0],
                                  "ci_hi": marginal_null_ci[1], "n_perm": N_PERM,
                                  "note": "replaces 1/3 as the F_spec_bars primary reference line"},
        "precision_recall_f1": pr_table,
        "real_vs_real_cross_channel": real_vs_real_summary,
        "high_margin_stratification": {
            "headline_all_cells": {"agreement": agree_overall, "n": int(n)},
            "high_margin_top_quartile": {"agreement": agree_high_margin, "n": int(high_margin_mask.sum())},
            "low_margin_remainder": {"agreement": agree_low_margin, "n": int((~high_margin_mask).sum())},
            "margin_q75_threshold": float(q75),
            "note": "secondary stratification, pre-registered in the specificity-null analysis request; ALL-cells agreement remains the headline",
        },
    }
    update_metrics_json("r4b", r4b_metrics)
    print("\n[r4b] metrics.json['r4b'] written.")

    agg_rows = [
        {"item": "cohen_kappa", "value": kappa_overall, "ci_lo": kappa_lo, "ci_hi": kappa_hi,
         "fold0": kappa_fold[0], "fold1": kappa_fold[1]},
        {"item": "majority_class_baseline", "value": majority_agree, "ci_lo": np.nan, "ci_hi": np.nan,
         "fold0": np.nan, "fold1": np.nan},
        {"item": "marginal_matched_null_mean", "value": marginal_null_mean,
         "ci_lo": marginal_null_ci[0], "ci_hi": marginal_null_ci[1], "fold0": np.nan, "fold1": np.nan},
        {"item": "agreement_high_margin_q4", "value": agree_high_margin, "ci_lo": np.nan, "ci_hi": np.nan,
         "fold0": np.nan, "fold1": np.nan},
        {"item": "agreement_low_margin", "value": agree_low_margin, "ci_lo": np.nan, "ci_hi": np.nan,
         "fold0": np.nan, "fold1": np.nan},
    ] + [
        {"item": f"precision_{r['marker']}", "value": r["precision"], "ci_lo": np.nan, "ci_hi": np.nan,
         "fold0": np.nan, "fold1": np.nan} for r in pr_table
    ] + [
        {"item": f"recall_{r['marker']}", "value": r["recall"], "ci_lo": np.nan, "ci_hi": np.nan,
         "fold0": np.nan, "fold1": np.nan} for r in pr_table
    ] + [
        {"item": f"f1_{r['marker']}", "value": r["f1"], "ci_lo": np.nan, "ci_hi": np.nan,
         "fold0": np.nan, "fold1": np.nan} for r in pr_table
    ] + [
        {"item": k, "value": v["value"], "ci_lo": v["ci_low"], "ci_hi": v["ci_high"], "fold0": np.nan, "fold1": np.nan}
        for k, v in real_vs_real_summary.items()
    ]
    agg_df = pd.DataFrame(agg_rows)
    agg_path = TABDIR / "T_r4b_specificity_nulls.csv"
    agg_df.round(4).to_csv(agg_path, index=False)
    print(f"[r4b] wrote {agg_path}")

    print("\n[r4b] updating F_spec_bars with corrected reference lines ...")
    fig_spec_bars_updated(per_class_agree, marginal_null_mean, marginal_null_ci, majority_agree)
    update_figure_manifest_caveat()
    print("[r4b] done. NOTE: paper/assets/v1/ was NOT touched -- it stays frozen; "
         "these updates live in outputs/paper_recon/ pending a v2 freeze decision.")


if __name__ == "__main__":
    main()
