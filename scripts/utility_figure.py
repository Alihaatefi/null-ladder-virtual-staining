"""Regenerate Fig. utility with the triage null on panel (b). NO inference.

Panel (b) previously plotted the model's enrichment curve against the random
diagonal only. In a paper whose argument is that no number is interpretable without
a floor, the utility figure showed the model against the weakest possible floor. It
now carries the brightfield/size-only ranking as a third curve, so the figure shows
the same margin the text reports (+5.0 points of capture at the 20% operating point)
rather than the 2.7x lift over random.

Panel (a) is unchanged in content: mean own-marker positivity across the
differentiation time course, real solid and predicted dashed, one colour per lineage.

Sources, all frozen:
  outputs/paper_recon/percell/r1_f{0,1}.pkl.gz   time course
  outputs/triage/triage_curves.npz               enrichment curves from r11
Writes only figures/utility.{pdf,png}.

Run from repo root:  python scripts/utility_figure.py
"""
from __future__ import annotations
import os
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

PERCELL = "outputs/paper_recon/percell"
CURVES = "outputs/triage/triage_curves.npz"
OUT = "figures/utility"

DAY = {"12h": 0.5, "1d": 1.0, "2d": 2.0, "3d": 3.0, "5d": 5.0}
LIN = {"a": ("#4c72b0", "astrocyte / GFAP"),
       "n": ("#c0392b", "neuron / NeuN"),
       "o": ("#1b9e77", "oligodendr. / Olig2")}


def main():
    assert os.path.exists(CURVES), f"missing {CURVES}; run triage_null.py first"
    pc = pd.concat([pd.read_pickle(f"{PERCELL}/r1_f{f}.pkl.gz") for f in (0, 1)],
                   ignore_index=True)
    pc = pc[pc["mask_ok"]]
    tc = pc.groupby(["class", "time_label"])[["pos_real_own", "pos_pred_own"]].mean()

    z = np.load(CURVES)
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))

    # ---- (a) differentiation time course -------------------------------
    a = ax[0]
    for cls, (col, lab) in LIN.items():
        sub = tc.loc[cls]
        x = np.array([DAY[t] for t in sub.index])
        o = np.argsort(x)
        a.plot(x[o], sub["pos_real_own"].values[o], "-o", color=col, lw=2.0, ms=5, label=lab)
        a.plot(x[o], sub["pos_pred_own"].values[o], "--s", color=col, lw=1.6, ms=4.5,
               mfc="white", mew=1.4)
    a.set_xticks([0.5, 1, 2, 3, 5])
    a.set_xticklabels(["12 h", "1 d", "2 d", "3 d", "5 d"])
    a.set_xlabel("differentiation time")
    a.set_ylabel("mean own-marker positivity")
    a.set_title("(a) time course: real (solid) vs predicted (dashed)", fontsize=9.5)
    a.legend(fontsize=7.5, frameon=False, loc="lower right")
    a.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)

    # ---- (b) staining-triage enrichment, WITH its null ------------------
    b = ax[1]
    b.plot(z["model_frac"], z["model_cum"], color="#1b9e77", lw=2.4,
           label="model (AUC 0.771)")
    b.plot(z["bf_only_crossfit_frac"], z["bf_only_crossfit_cum"], color="#4c72b0",
           lw=2.0, ls="-.", label="brightfield/size only (0.746)")
    b.plot([0, 1], [0, 1], color="#8a8f96", lw=1.4, ls="--", label="random (0.500)")

    m20 = float(z["model_cum"][int(round(0.20 * len(z["model_frac"]))) - 1])
    n20 = float(z["bf_only_crossfit_cum"][int(round(0.20 * len(z["bf_only_crossfit_frac"]))) - 1])
    b.plot([0.20, 0.20], [0, m20], color="#333", lw=0.8, ls=":")
    b.annotate("", xy=(0.20, m20), xytext=(0.20, n20),
               arrowprops=dict(arrowstyle="<->", color="#c0392b", lw=1.4))
    b.text(0.235, (m20 + n20) / 2, f"+{100*(m20-n20):.1f} pts", color="#c0392b",
           fontsize=8.5, va="center", fontweight="bold")
    for y, c in ((m20, "#1b9e77"), (n20, "#4c72b0")):
        b.plot([0.20], [y], "o", color=c, ms=5, zorder=5)

    b.set_xlim(0, 1); b.set_ylim(0, 1)
    b.set_xticks([0, .2, .5, 1]); b.set_xticklabels(["0", "20%", "50%", "100%"])
    b.set_yticks([0, .25, .5, .75, 1]); b.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    b.set_xlabel("fraction of cells stained")
    b.set_ylabel("true high-expressers captured")
    b.set_title("(b) staining triage, against its null", fontsize=9.5)
    b.legend(fontsize=7.5, frameon=False, loc="lower right")
    b.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        b.spines[s].set_visible(False)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"model at 20%: {m20:.3f}   bf-only at 20%: {n20:.3f}   margin +{100*(m20-n20):.1f} pts")
    print(f"wrote {OUT}.pdf and {OUT}.png")


if __name__ == "__main__":
    main()
