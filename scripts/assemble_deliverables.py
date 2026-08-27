"""Deliverables assembly.

CPU only, reads cached metrics.json / percell records / cache/cell_inventory.
Produces:
    tables/T1_dataset.csv
    NUMBERS_FOR_PAPER.md
    FIGURE_MANIFEST.md
    figs/F_decomposition.{png,pdf,svg}

The narrative report is authored directly (narrative
precision on the "claims we can/cannot make" section), not generated here.

Run from project root:
    python scripts/assemble_deliverables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import (
    OUTROOT, FIGDIR, TABDIR, SINGLE_W, DOUBLE_W, OKABE_ITO,
    load_metrics_json, save_fig,
)


# ---------------------------------------------------------------------------
# T1: dataset table
# ---------------------------------------------------------------------------

def build_t1_dataset() -> None:
    cells = pd.read_pickle("cache/cell_inventory.pkl.gz")
    pivot = cells.pivot_table(index=["class", "class_name", "time_label"], columns="sample",
                              values="cell_id", aggfunc="count", fill_value=0)
    pivot.columns = [f"sample{c}" for c in pivot.columns]
    pivot["total"] = pivot.sum(axis=1)
    pivot = pivot.reset_index()
    grand = {"class": "ALL", "class_name": "", "time_label": ""}
    for c in pivot.columns:
        if c.startswith("sample") or c == "total":
            grand[c] = int(pivot[c].sum())
    pivot = pd.concat([pivot, pd.DataFrame([grand])], ignore_index=True)
    path = TABDIR / "T1_dataset.csv"
    pivot.to_csv(path, index=False)
    print(f"[r9] wrote {path}")


# ---------------------------------------------------------------------------
# NUMBERS_FOR_PAPER.md -- flatten metrics.json
# ---------------------------------------------------------------------------

def _fmt_num(x) -> str:
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        if np.isnan(x):
            return "nan"
        return f"{x:.4f}"
    return str(x)


def flatten_metrics(d, prefix: str = "") -> list[str]:
    lines: list[str] = []
    if isinstance(d, dict):
        leaf_keys = {"value", "ci_low", "ci_high", "n"}
        if leaf_keys.issubset(d.keys()):
            fold_str = ""
            if d.get("fold0") is not None and d.get("fold1") is not None:
                fold_str = f", fold0={_fmt_num(d['fold0'])} fold1={_fmt_num(d['fold1'])}"
            note = f"  # {d['note']}" if d.get("note") else ""
            lines.append(f"{prefix} = {_fmt_num(d['value'])} [{_fmt_num(d['ci_low'])}, "
                        f"{_fmt_num(d['ci_high'])}], n={d['n']}{fold_str}{note}")
        else:
            for k, v in d.items():
                child = f"{prefix}.{k}" if prefix else str(k)
                lines.extend(flatten_metrics(v, child))
    elif isinstance(d, list):
        lines.append(f"{prefix} = {d}")
    else:
        lines.append(f"{prefix} = {_fmt_num(d)}")
    return lines


def build_numbers_for_paper() -> None:
    metrics = load_metrics_json()
    lines = ["# NUMBERS_FOR_PAPER.md", "",
            "One line per number. Every number a caption or table cell could need.",
            "Format: `path = value [ci_low, ci_high], n=N, fold0=X fold1=Y`  (fold fields only",
            "where computed; a bare `path = value` line means a plain scalar, not a bootstrapped",
            "statistic). Generated from outputs/paper_recon/metrics.json -- do not hand-edit either",
            "file; if a number needs to change, re-run the phase script that produced it.", ""]
    for phase in sorted(metrics.keys()):
        lines.append(f"## {phase.upper()}")
        lines.extend(flatten_metrics(metrics[phase], phase.upper()))
        lines.append("")
    path = OUTROOT / "NUMBERS_FOR_PAPER.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[r9] wrote {path}  ({sum(1 for l in lines if ' = ' in l)} number lines)")


# ---------------------------------------------------------------------------
# F_decomposition
# ---------------------------------------------------------------------------

def build_f_decomposition() -> None:
    import matplotlib.pyplot as plt
    m = load_metrics_json()
    r2 = m["r2"]

    fig = plt.figure(figsize=(DOUBLE_W, 3.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.1], wspace=0.55)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # --- (a) sequential attribution stacked bar (NOT a variance partition) ---
    decomp = r2["size_free_null_decomposition"]
    stats = ["positivity", "central_fraction"]
    stat_labels = ["Positivity", "Central\nfraction"]
    seg_names = ["floor (e)", "group (a−c)", "size (d−e)", "residual (c−d)"]
    seg_colors = [OKABE_ITO["black"], OKABE_ITO["sky_blue"], OKABE_ITO["orange"], OKABE_ITO["blue"]]
    x = np.arange(len(stats))
    seg_values = {
        "floor (e)": [decomp[s]["e"] for s in stats],
        "group (a−c)": [decomp[s]["group_component_a_minus_c"] for s in stats],
        "size (d−e)": [decomp[s]["size_component_d_minus_e"] for s in stats],
        "residual (c−d)": [decomp[s]["residual_component_c_minus_d"] for s in stats],
    }
    bottoms = np.zeros(len(stats))
    for name, color in zip(seg_names, seg_colors):
        vals = np.array(seg_values[name])
        ax_a.bar(x, vals, bottom=bottoms, color=color, width=0.55, label=name)
        bottoms += vals
    ax_a.axhline(0, color="black", lw=0.5)
    ax_a.set_xticks(x); ax_a.set_xticklabels(stat_labels, fontsize=7)
    ax_a.set_ylabel("Pooled r (sequential attribution)")
    ax_a.legend(fontsize=5, loc="upper left", framealpha=0.9)
    ax_a.set_title("(a) sequential attribution\n(NOT a variance partition)", fontsize=7)

    # --- (b) partial r with CI + per-fold dots, R^2(BF-only) reference line ---
    pc = r2["partial_correlation"]
    lf = r2["label_free_baseline"]
    xb = np.arange(2)
    pr_vals = [pc["positivity"]["partial_r"], pc["central_fraction"]["partial_r"]]
    pr_lo = [pc["positivity"]["partial_r_ci_lo"], pc["central_fraction"]["partial_r_ci_lo"]]
    pr_hi = [pc["positivity"]["partial_r_ci_hi"], pc["central_fraction"]["partial_r_ci_hi"]]
    err_lo = [v - lo for v, lo in zip(pr_vals, pr_lo)]
    err_hi = [hi - v for v, hi in zip(pr_vals, pr_hi)]
    ax_b.bar(xb, pr_vals, yerr=[err_lo, err_hi], color=[OKABE_ITO["blue"], OKABE_ITO["vermillion"]],
            width=0.5, capsize=3, alpha=0.85, label="partial r (95% CI)")
    for i, s in enumerate(["positivity", "central_fraction"]):
        f0 = pc[s]["fold0"]["partial_r"]; f1 = pc[s]["fold1"]["partial_r"]
        ax_b.scatter([xb[i], xb[i]], [f0, f1], color="black", marker="o", s=16, zorder=5)
    for i, s in enumerate(["positivity", "central_fraction"]):
        r2_bf = lf[s]["r2_base_bf_only"]
        ax_b.plot([xb[i] - 0.28, xb[i] + 0.28], [r2_bf, r2_bf], color=OKABE_ITO["green"],
                 lw=1.5, ls="--", zorder=4,
                 label="R²(BF-only)" if i == 0 else None)
    ax_b.set_xticks(xb); ax_b.set_xticklabels(["Positivity", "Central\nfraction"], fontsize=7)
    ax_b.set_ylabel("partial r  /  R²(BF-only)")
    ax_b.legend(fontsize=5.5, loc="lower right")
    ax_b.set_title("(b) partial r vs. BF-only R²\n(different statistics, shared axis for scale)", fontsize=7)

    # --- (c) null ladder, using -BF (sign-flipped) ---
    ladder = dict(r2["ladder_means"])
    neg_bf = r2["bf_identity_sign_flip"]["neg_bf"]["value"]
    order = ["model", "mask-prior", "shuffled", "population-template", "-BF", "constant"]
    vals = [ladder["model"], ladder["mask-prior"], ladder["shuffled"],
           ladder["population-template"], neg_bf, ladder["constant"]]
    colors = [OKABE_ITO["blue"], OKABE_ITO["purple"], OKABE_ITO["vermillion"],
             OKABE_ITO["orange"], OKABE_ITO["sky_blue"], OKABE_ITO["black"]]
    xc = np.arange(len(order))
    ax_c.bar(xc, vals, color=colors, width=0.6)
    ax_c.axhline(0, color="gray", lw=0.5)
    ax_c.set_xticks(xc); ax_c.set_xticklabels(order, rotation=35, ha="right", fontsize=6)
    ax_c.set_ylabel("Own-marker Pearson r")
    ax_c.set_title("(c) null ladder (−BF, charitable sign)", fontsize=7)

    fig.subplots_adjust(bottom=0.30)
    fig.text(0.5, 0.02,
             "Caveat: panel (a) shows successive differences of pooled correlations, not an additive\n"
             "variance decomposition -- differences of correlations are not additive shares. The\n"
             "incremental R² in panel (b) / Section 1 of the null ladder report carries the quantitative claim.",
             ha="center", va="bottom", fontsize=6.5, style="italic")
    save_fig(fig, "F_decomposition")
    print("[r9] wrote figs/F_decomposition.{png,pdf,svg}")


# ---------------------------------------------------------------------------
# FIGURE_MANIFEST.md
# ---------------------------------------------------------------------------

FIGURES = [
    {"name": "F_qual_montage", "phase": "the fidelity analysis", "col": "double",
     "desc": "BF | predicted own-marker | real own-marker | signed error, 5 quantile-sampled cells "
            "(p10/p25/p50/p75/p90 of pearson_own) per class, SEED=42.",
     "source": "percell/r1_f{0,1}.pkl.gz", "n": "15 cells (5 quantiles x 3 classes), drawn from n=120,924",
     "caveat": "p10 row is the worst-decile cell per class -- the honest failure case, kept in the "
              "figure by design, not cherry-picked out."},
    {"name": "F_fidelity_bars", "phase": "the fidelity analysis", "col": "single",
     "desc": "Mean +/- 95% bootstrap CI of Pearson/SSIM/MAE per own-marker channel, fold0/fold1 dots overplotted.",
     "source": "percell/r1_f{0,1}.pkl.gz", "n": "120,924", "caveat": "none"},
    {"name": "F_fidelity_by_time", "phase": "the fidelity analysis", "col": "single",
     "desc": "Own-marker Pearson vs. time-stage rank, one line per class.",
     "source": "percell/r1_f{0,1}.pkl.gz", "n": "120,924", "caveat": "none"},
    {"name": "F_null_ladder", "phase": "the null ladder", "col": "double",
     "desc": "(a) predictor ladder bar chart {model, shuffled, population-template, BF-identity (raw "
            "sign), mask-prior, constant}; (b) matched-vs-shuffled paired violin, 500-cell subsample.",
     "source": "percell/r2_nulls.pkl.gz", "n": "120,924 (violin subsample n=500)",
     "caveat": "BF-identity shown here is the RAW (uninverted) sign, r=-0.249; see F_decomposition "
              "panel (c) for the charitable -BF reading."},
    {"name": "F_decomposition", "phase": "the assembly step (new)", "col": "double",
     "desc": "(a) sequential attribution of the naive pooled positivity/central-fraction correlation "
            "into floor/group/size/residual; (b) partial r (controls: 9 strata + mask_area^1,2,3) "
            "with bootstrap CI and per-fold dots, R^2(BF-only) reference line; (c) null ladder using "
            "the sign-flipped -BF baseline.",
     "source": "metrics.json['r2']: size_free_null_decomposition, partial_correlation, "
              "label_free_baseline, ladder_means, bf_identity_sign_flip",
     "n": "120,924",
     "caveat": "MANDATORY: differences of correlations are not additive shares; the incremental R^2 "
              "carries the quantitative claim, not panel (a)'s stacked-bar heights. Central fraction "
              "must never appear (in this figure or anywhere else) without this decomposition alongside it."},
    {"name": "F_recon_ladder", "phase": "the leakage ladder", "col": "single",
     "desc": "Own-marker Pearson for within-replicate / random-split / cross-replicate regimes, both folds.",
     "source": "percell/r3_ladder.pkl.gz + percell/r1_f{0,1}.pkl.gz", "n": "varies by regime, see T4_ladder.csv",
     "caveat": "random-split is permanently labelled the LEAKY regime -- a demonstration, never a "
              "headline. Ladder is non-monotone in fold1 (report as-is, itself a finding)."},
    {"name": "F_spec_confmat", "phase": "the specificity analysis", "col": "single",
     "desc": "Row-normalised 3x3 marker-identity confusion matrix (real dominant vs. predicted dominant).",
     "source": "percell/r1_f{0,1}.pkl.gz (pos_pred/pos_real, all 3 channels)", "n": "120,924", "caveat": "none"},
    {"name": "F_spec_bars", "phase": "the specificity analysis / the specificity-null analysis", "col": "single",
     "desc": "Per-class marker-specificity agreement, with the marginal-matched permutation null "
            "(1000 draws, mean 0.360) as the primary reference line, majority-class baseline (0.412) "
            "as a second reference, and 1/3 kept only as a secondary annotation.",
     "source": "percell/r1_f{0,1}.pkl.gz (positivity vectors); metrics.json['r4b'] "
              "(kappa, majority baseline, marginal-matched null)", "n": "120,924",
     "caveat": "MANDATORY: agreement must never be quoted against 1/3 alone -- the real-dominant "
              "marginals are unbalanced (GFAP 43,277 / Olig2 27,807 / NeuN 49,840), so 1/3 understates "
              "chance; Cohen's kappa (0.129) and the majority-class baseline (0.412) must travel with "
              "this figure. Also: oligodendrocyte agreement (0.217) is a real weakness, and astrocyte "
              "(0.412) is barely above the majority baseline -- effectively 'always guess NeuN'."},
    {"name": "F_pos_scatter", "phase": "the positivity analysis", "col": "double",
     "desc": "(a) predicted vs. real positivity hexbin with identity+fit line; (b) Bland-Altman; "
            "(c) Pearson vs. real-positivity decile.",
     "source": "percell/r1_f{0,1}.pkl.gz", "n": "120,924",
     "caveat": "if central-fraction numbers are quoted in this figure's caption, they MUST carry the "
              "the null ladder stratum-confound decomposition (size component = 0.863 of the naive r=0.9765) -- "
              "never state cf r=0.97 alone as evidence of cell-specific reconstruction."},
    {"name": "F_denoise", "phase": "the denoising analysis", "col": "single",
     "desc": "Mean radially-averaged PSD, real vs. predicted, log-y, IQR band, high-freq cutoff marked.",
     "source": "percell/r6_denoise.pkl.gz", "n": "120,924", "caveat": "descriptive phase, no green-light gate."},
    {"name": "F_composite", "phase": "the colour composite", "col": "double",
     "desc": "Per class, cells at angular-error quantiles p10/p25/p50/p75/p90 (SEED=42): BF | predicted "
            "composite | real composite | predicted per-channel grayscale triplet (GFAP/Olig2/NeuN). "
            "Composite: R=clip(Olig2+NeuN), G=clip(GFAP+Olig2), B=0, identical for real & predicted.",
     "source": "percell/r10_composite.pkl.gz", "n": "15 cells (5 quantiles x 3 classes), drawn from n=120,924",
     "caveat": "MANDATORY: colour fidelity is bounded by the marker-specificity result (Cohen's kappa "
              "= 0.129); the composite is spatially accurate but colorimetrically unreliable, with a "
              "documented bias toward the NeuN channel. p90 row is the worst decile of angular error, "
              "kept in by design. Delta-E is agreement under an arbitrary false-colour convention, not "
              "a perceptual claim about the biology."},
    {"name": "F_ablation", "phase": "the ablations", "col": "single",
     "desc": "Grouped bars over loss/supervision variants (full, l1_heavy, l1_ssim, l1_only, allch, "
            "raw_bf): own-marker Pearson (top) and per-pixel angular error (bottom); full = reference "
            "(red). Key contrast: loss reweighting toward absolute error (l1_heavy/l1_ssim/l1_only) "
            "leaves angular error flat (~14.6 deg); all-channel supervision (allch) lowers it to "
            "11.79 deg; raw BF input (raw_bf) raises it to 19.75 deg.",
     "source": "tables/T5_ablation.csv, metrics.json['r7']",
     "n": "60,387 (fold-0 S_test per variant)",
     "caveat": "MANDATORY: qualitative, single-seed, medium (36k) / 20-epoch schedule -- comparable "
              "ACROSS variants only, NOT to the fidelity analysis headline (50-epoch, full-data). Reweighting the "
              "loss toward absolute error does NOT recover colour; the colour gain is from all-channel "
              "supervision, not from the L1/Pearson weighting."},
]


def build_figure_manifest() -> None:
    lines = ["# FIGURE_MANIFEST.md", "",
            "For each figure: filename, column width, what is plotted, source keys, n, and any "
            "MANDATORY caption caveat. Caveats marked MANDATORY must appear in the figure's caption "
            "text in the manuscript, not only in the body -- per the standing rule for this repo.", ""]
    for f in FIGURES:
        lines.append(f"## {f['name']}  ({f['phase']}, {f['col']}-column)")
        lines.append(f"- **plots:** {f['desc']}")
        lines.append(f"- **source:** {f['source']}")
        lines.append(f"- **n:** {f['n']}")
        lines.append(f"- **caveat:** {f['caveat']}")
        for ext in ("png", "pdf", "svg"):
            p = FIGDIR / f"{f['name']}.{ext}"
            lines.append(f"  - {'[x]' if p.exists() else '[ MISSING ]'} {p}")
        lines.append("")
    path = OUTROOT / "FIGURE_MANIFEST.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[r9] wrote {path}")

    missing = [f for f in FIGURES for ext in ("png", "pdf", "svg")
              if not (FIGDIR / f"{f['name']}.{ext}").exists()]
    if missing:
        print(f"[r9] WARNING: {len(missing)} figure file(s) missing -- see FIGURE_MANIFEST.md")
    else:
        print(f"[r9] all {len(FIGURES)} figures present in all 3 formats.")


def main() -> None:
    build_t1_dataset()
    build_numbers_for_paper()
    build_f_decomposition()
    build_figure_manifest()
    print("\n[r9] assemble done. Next: author RECON_PAPER_REPORT.md, then freeze paper/assets/v1/.")


if __name__ == "__main__":
    main()
