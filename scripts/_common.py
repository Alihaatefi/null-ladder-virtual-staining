"""Shared conventions for the R0-R9 reconstruction-paper asset pipeline.

Per PAPER_RECON_ASSETS_PROMPT.md "Conventions for every phase":
  - output root outputs/paper_recon/{figs,tables,percell,logs}
  - every figure written as .png (300dpi) + .pdf + .svg
  - IEEE column geometry, 8pt base font
  - Okabe-Ito colour-blind-safe palette for quantitative plots
  - SEED=42 everywhere
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 42

OUTROOT   = Path("outputs") / "paper_recon"
FIGDIR    = OUTROOT / "figs"
TABDIR    = OUTROOT / "tables"
PERCELDIR = OUTROOT / "percell"
LOGDIR    = OUTROOT / "logs"

for _d in (FIGDIR, TABDIR, PERCELDIR, LOGDIR):
    _d.mkdir(parents=True, exist_ok=True)

METRICS_JSON = OUTROOT / "metrics.json"

# IEEE two-column conference geometry (inches)
SINGLE_W = 3.45
DOUBLE_W = 7.16

# Okabe-Ito colour-blind-safe palette
OKABE_ITO = {
    "black":       "#000000",
    "orange":      "#E69F00",
    "sky_blue":    "#56B4E9",
    "green":       "#009E73",
    "yellow":      "#F0E442",
    "blue":        "#0072B2",
    "vermillion":  "#D55E00",
    "purple":      "#CC79A7",
}
MARKER_COLOR = {"gfap": OKABE_ITO["green"], "olig2": OKABE_ITO["orange"], "neun": OKABE_ITO["vermillion"]}
CLASS_COLOR  = {"a": OKABE_ITO["green"], "n": OKABE_ITO["vermillion"], "o": OKABE_ITO["orange"]}
FOLD_MARKER  = {0: "o", 1: "^"}


def set_ieee_rcparams() -> None:
    plt.rcParams.update({
        "font.size":        8,
        "axes.titlesize":   9,
        "axes.labelsize":   8,
        "xtick.labelsize":  7,
        "ytick.labelsize":  7,
        "legend.fontsize":  7,
        "figure.dpi":       150,
        "savefig.dpi":      300,
        "font.family":      "sans-serif",
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })


set_ieee_rcparams()


def save_fig(fig, name: str) -> None:
    """Write fig to figs/<name>.{png,pdf,svg}, tight bbox, then close it."""
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    ci: float = 95.0,
    seed: int = SEED,
    statistic=np.mean,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI over cells (non-independence caveat applies).

    Returns (point_estimate, ci_low, ci_high). NaNs are dropped first.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(statistic(v))
    if len(v) < 2:
        return point, point, point
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    n = len(v)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = statistic(v[idx])
    lo = float(np.percentile(boots, (100 - ci) / 2))
    hi = float(np.percentile(boots, 100 - (100 - ci) / 2))
    return point, lo, hi


def metrics_leaf(
    value: float, ci_low: float, ci_high: float, n: int,
    fold0: float | None = None, fold1: float | None = None, note: str = "",
) -> dict:
    return {
        "value": value, "ci_low": ci_low, "ci_high": ci_high, "n": int(n),
        "fold0": fold0, "fold1": fold1, "note": note,
    }


def load_metrics_json() -> dict:
    if METRICS_JSON.exists():
        with open(METRICS_JSON, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def save_metrics_json(d: dict) -> None:
    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"not JSON serialisable: {type(o)}")
    with open(METRICS_JSON, "w", encoding="utf-8") as fh:
        json.dump(d, fh, indent=2, default=_default)


def update_metrics_json(phase_key: str, phase_dict: dict) -> None:
    all_m = load_metrics_json()
    all_m[phase_key] = phase_dict
    save_metrics_json(all_m)
