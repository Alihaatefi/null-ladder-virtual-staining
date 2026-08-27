"""Does the checkpoint-selection criterion move the ours-vs-regression comparison?
(INFERENCE ONLY.)

Our model is selected on the composite validation loss of the staining objective,
which is dominated by 2*(1-rho); the baselines are selected on validation L1
(scripts/baselines/train_baselines.py). The comparison metric is Pearson and the
margin over regression is 0.004, so a reviewer is entitled to ask whether the margin
is an artifact of picking checkpoints by different rules.

We cannot re-select the baselines on a matched criterion without retraining, because
only two checkpoints per run were kept. But we can answer the question a better way,
without training anything: evaluate the baselines at their LAST epoch as well as at
their best-val_L1 epoch. The last epoch is a criterion-FREE choice. If Pearson barely
moves between the two, then selection is not what produces the margin, and the
asymmetry is a disclosure issue rather than a confound.

That check is well posed here because the regression runs converged: best-val_L1
lands at epoch 44-50 of 50 across the three seeds and both folds, with val_L1 flat
over that range (0.1136 to 0.1151). pix2pix is included for completeness and is
expected to be the unstable one, since GAN training does not converge monotonically
and its best epochs scatter (19 to 59 of 60).

Never trains, never writes to checkpoints/. Loads every checkpoint read-only.
Output -> outputs/baseline/selection_sensitivity.{csv,md}

Run from repo root:  python scripts/baselines/eval_selection_sensitivity.py
"""
from __future__ import annotations
import os
import sys
sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch

from eval_baselines import eval_model, summarize

OUTDIR = "outputs/baseline"
SANITIZED = "outputs/baseline/_weights_only"

# (label, checkpoint template, state-dict key). "_best" = selected on val_L1;
# the bare name = the final epoch, i.e. no selection at all.
VARIANTS = [
    ("ours (composite-loss sel.)", "checkpoints/stage1_f{f}_best.pt", "model_state_dict"),
    ("regression (val-L1 sel.)",   "checkpoints/baseline/regression_f{f}_best.pt", "model"),
    ("regression (last epoch)",    "checkpoints/baseline/regression_f{f}.pt", "model"),
    ("pix2pix (val-L1 sel.)",      "checkpoints/baseline/pix2pix_f{f}_best.pt", "model"),
    ("pix2pix (last epoch)",       "checkpoints/baseline/pix2pix_f{f}.pt", "model"),
]


def _md_table(t: pd.DataFrame) -> list[str]:
    """Markdown table without the optional `tabulate` dependency."""
    head = "| variant | " + " | ".join(t.columns) + " |"
    rule = "|---" * (len(t.columns) + 1) + "|"
    body = ["| " + i + " | " + " | ".join(
        ("" if pd.isna(v) else f"{v:.4f}") for v in r) + " |"
        for i, r in t.iterrows()]
    return [head, rule, *body]


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, flush=True)

    # The last-epoch checkpoints carry numpy objects (training history), which
    # torch>=2.6 refuses to unpickle under the weights_only default that
    # eval_baselines.eval_model relies on. Rather than loosen that default or edit
    # shared code, sanitise once into weights-only copies and evaluate those.
    os.makedirs(SANITIZED, exist_ok=True)

    def sanitise(src: str, want: str) -> str:
        dst = os.path.join(SANITIZED, os.path.basename(src))
        if not os.path.exists(dst):
            ck = torch.load(src, map_location="cpu", weights_only=False)
            sd = ck[want] if want in ck else (ck["model"] if "model" in ck else ck["G"])
            torch.save({"model": sd}, dst)
        return dst

    only = set(sys.argv[1:])          # optional: run a subset of labels
    rows = {}
    for label, tmpl, key in VARIANTS:
        if only and label not in only:
            continue
        for f in (0, 1):
            assert os.path.exists(tmpl.format(f=f)), f"missing {tmpl.format(f=f)}"
        print(f"[eval] {label} ...", flush=True)

        def path(f, tmpl=tmpl, key=key):
            src = tmpl.format(f=f)
            if key == "model_state_dict":
                return (src, key)          # our own checkpoints load cleanly
            return (sanitise(src, key), "model")

        df = eval_model(path, None, dev).dropna(subset=["own_r"])
        rows[label] = summarize(df)
        print(f"   own_rho={rows[label]['own_rho']:.4f}  "
              f"GFAP={rows[label]['GFAP']:.4f}  MAE={rows[label]['MAE_own']:.4f}", flush=True)

    cols = ["own_rho", "GFAP", "Olig2", "NeuN", "angular", "MAE_own"]
    tab = pd.DataFrame(rows).T.reindex(columns=cols) if rows else pd.DataFrame(columns=cols)
    os.makedirs(OUTDIR, exist_ok=True)
    prev = f"{OUTDIR}/selection_sensitivity.csv"
    if os.path.exists(prev):                      # merge with an earlier partial run
        old = pd.read_csv(prev, index_col=0)
        tab = pd.concat([old[~old.index.isin(tab.index)], tab])[cols]
    order = [lbl for lbl, _, _ in VARIANTS if lbl in tab.index]
    tab = tab.loc[order]
    tab.to_csv(prev)

    need = ["ours (composite-loss sel.)", "regression (val-L1 sel.)", "regression (last epoch)"]
    if not all(n in tab.index for n in need):
        print("partial run; have:", list(tab.index)); return
    o = tab.loc[need[0], "own_rho"]
    rb = tab.loc[need[1], "own_rho"]
    rl = tab.loc[need[2], "own_rho"]

    lines = ["# Checkpoint-selection sensitivity", "",
             "Does the ours-vs-regression margin depend on the selection criterion?",
             "The last-epoch column is a criterion-free choice, so comparing it with the",
             "best-val-L1 column isolates the effect of selection.", "",
             *_md_table(tab.round(4)), "",
             "## Reading", "",
             f"- ours (composite selection):        own rho = {o:.4f}",
             f"- regression, selected on val L1:    own rho = {rb:.4f}   (margin {o - rb:+.4f})",
             f"- regression, last epoch, no sel.:   own rho = {rl:.4f}   (margin {o - rl:+.4f})",
             f"- selection moves regression by {abs(rb - rl):.4f}, against a margin of "
             f"{abs(o - rb):.4f}.", ""]
    if abs(rb - rl) < abs(o - rb) / 2:
        lines.append("Selection is therefore not what produces the margin: giving regression a")
        lines.append("criterion-free checkpoint changes its Pearson by less than half the margin.")
    else:
        lines.append("Selection moves regression by an amount comparable to the margin, so the")
        lines.append("margin should NOT be presented as a win. Report the asymmetry explicitly.")
    lines.append("")

    with open(f"{OUTDIR}/selection_sensitivity.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    print("\n" + "\n".join(lines[-8:]))
    print(f"saved -> {OUTDIR}/selection_sensitivity.csv and .md")


if __name__ == "__main__":
    main()
