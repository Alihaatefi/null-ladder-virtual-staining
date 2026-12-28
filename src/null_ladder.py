"""The null ladder: predictors carrying no cell-specific information, scored
under one metric on the same cells as the model.

Rungs: constant, population template, input identity, shape prior (Gaussian
blur of the brightfield Otsu mask), and size- and stratum-matched shuffled
pairing. This is the reference implementation every result in the paper uses.

    python null_ladder.py fidelity   # per-cell predictions -> data/predictions_fold{0,1}.pkl.gz
    python null_ladder.py ladder     # the rungs            -> data/ladder_scores.pkl.gz

Both need the images; see the README.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import sys
import torch
from pathlib import Path
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader
from tqdm import tqdm


# Run as `python src/null_ladder.py ...` from the repository root. Python puts
# src/ on the path, not the root, so the root goes on before importing from it.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ------------------------------------------------------------------------
# from _common.py
# ------------------------------------------------------------------------
from src.model import (Config, StainingLoss, StemCellNet, StemCellDataset,
                      ValTransform, build_cell_inventory, load_mask_cache,
                      make_split, make_inner_val_split, _OWN_CH,
                      _build_central_ellipse, _compute_positivity_batch,
                       load_weights)

"""Shared conventions for the reconstruction-paper asset pipeline.

Conventions applied by every analysis in this directory:
  - output root outputs/paper_recon/{figs,tables,percell,logs}
  - every figure written as .png (300dpi) + .pdf + .svg
  - IEEE column geometry, 8pt base font
  - Okabe-Ito color-blind-safe palette for quantitative plots
  - SEED=42 everywhere
"""


matplotlib.use("Agg")

SEED = 42

OUTROOT   = Path("outputs") / "paper_recon"
FIGDIR    = OUTROOT / "figs"
TABDIR    = OUTROOT / "tables"
PERCELDIR = Path("data")
LOGDIR    = OUTROOT / "logs"

for _d in (FIGDIR, TABDIR, PERCELDIR, LOGDIR):
    _d.mkdir(parents=True, exist_ok=True)

METRICS_JSON = OUTROOT / "metrics.json"

# IEEE two-column conference geometry (inches)
SINGLE_W = 3.45
DOUBLE_W = 7.16

# Okabe-Ito color-blind-safe palette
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


# ------------------------------------------------------------------------
# from reconstruction_fidelity.py
# ------------------------------------------------------------------------
"""Core reconstruction fidelity on held-out replicates (Protocol B).

Inference only: loads the frozen per-fold checkpoints
(model_fold0.pt / model_fold1.pt) and runs full-S_test inference for
each fold. Never touches checkpoints/ or trains anything.

Per-cell records -> data/predictions_fold{fold}.pkl.gz
(parquet requested by the spec, but pyarrow/fastparquet are not in this
repo's pinned requirements.txt -- pkl.gz is the project's existing
convention for cached tables, so records are cached that way instead. Same
column set for --figs-only replays.)

Aggregate -> outputs/paper_recon/tables/T2_fidelity.csv
             results/metrics.json key 'r1'
Figures    -> F_qual_montage, F_fidelity_bars, F_fidelity_by_time

Run from project root:
    python scripts/reconstruction_fidelity.py [--force] [--figs-only] [--max-cells N]
"""



sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))



MARKER_NAMES = ["gfap", "olig2", "neun"]          # index order matches _OWN_CH targets
IDX_TO_CLASS = {0: "a", 1: "n", 2: "o"}
CLASS_TO_OWN_MARKER = {"a": "gfap", "n": "neun", "o": "olig2"}
TIME_RANK_MAP = {
    "a": {"12h": 0, "1d": 1, "2d": 2},
    "n": {"1d": 0,  "3d": 1, "5d": 2},
    "o": {"1d": 0,  "2d": 1, "3d": 2},
}


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64); b = b.astype(np.float64)
    if a.size < 2:
        return float("nan")
    ac = a - a.mean(); bc = b - b.mean()
    denom = np.sqrt((ac * ac).sum() * (bc * bc).sum())
    if denom < 1e-12:
        return float("nan")
    return float((ac * bc).sum() / denom)


def central_fraction(
    marker_map: np.ndarray, cell_mask: np.ndarray, inner_r: float, disk_frac: float = 0.30,
) -> float:
    """Share of the marker signal within a disk of radius inner_r * disk_frac about its centroid.

    Region = the cell's own Otsu mask (not the fixed measurement ellipse).
    """
    region = np.where(cell_mask, marker_map, 0.0).astype(np.float64)
    total = region.sum()
    if total <= 0:
        return float("nan")
    region = region / total
    Y, X = np.indices(marker_map.shape)
    cy = (Y * region).sum(); cx = (X * region).sum()
    r2 = (X - cx) ** 2 + (Y - cy) ** 2
    central_disk = r2 <= (inner_r * disk_frac) ** 2
    return float(region[central_disk].sum())


# ---------------------------------------------------------------------------
# Per-fold inference
# ---------------------------------------------------------------------------

def run_fold(fold: int, device: torch.device, max_cells: int = 0) -> pd.DataFrame:
    cfg = dataclasses.replace(Config.default(), FOLD=fold)
    cells = build_cell_inventory(cfg)
    masks = load_mask_cache(cfg)
    test_df = make_split(cells, fold=fold, split="test")
    expected_sample = {0: {2}, 1: {1}}[fold]
    assert set(test_df["sample"].unique()) == expected_sample, (
        f"fold {fold}: expected held-out sample {expected_sample}, "
        f"got {set(test_df['sample'].unique())}"
    )
    if max_cells > 0:
        test_df = test_df.sample(n=min(max_cells, len(test_df)), random_state=SEED).reset_index(drop=True)

    ckpt_path = cfg.checkpoints_dir / f"model_fold{fold}.pt"
    assert ckpt_path.exists(), f"missing checkpoint: {ckpt_path}"
    model = StemCellNet(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    load_weights(model, ckpt["model_state_dict"])
    model.eval()
    print(f"[fidelity] fold={fold}  ckpt_epoch={ckpt.get('epoch','?')}  "
          f"val_loss={ckpt.get('val_loss', float('nan')):.4f}  N_test={len(test_df):,}")

    stain_fn = StainingLoss().to(device)  # only _ssim_map used; weights irrelevant

    inner_ell = _build_central_ellipse(cfg.PAD_SIZE, cfg.ELLIPSE_INNER_R)
    outer_ell = _build_central_ellipse(cfg.PAD_SIZE, cfg.ELLIPSE_OUTER_R)
    inner_flat = inner_ell.ravel()
    bg_flat = ~outer_ell.ravel()

    ds = StemCellDataset(test_df, cfg, ValTransform(cfg), masks)
    loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                        num_workers=cfg.NUM_WORKERS, pin_memory=(device.type == "cuda"))

    records: list[dict] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"fidelity fold{fold}", unit="batch"):
            bf     = batch["image"][:, 0:1].to(device)
            target = batch["image"][:, 1:4].to(device)          # [B,3,H,W] robust-[0,1]
            mask_t = batch["mask"].to(device)                    # [B,H,W] bool

            pred = model(bf)["staining"]                         # [B,3,H,W]
            ssim_map = stain_fn._ssim_map(pred, target)           # [B,3,H,W]

            pos_pred_b = _compute_positivity_batch(pred.cpu(), inner_flat, bg_flat)     # [B,3]
            pos_real_b = _compute_positivity_batch(target.cpu(), inner_flat, bg_flat)   # [B,3]

            pred_np   = pred.cpu().numpy()
            target_np = target.cpu().numpy()
            mask_np   = mask_t.cpu().numpy().astype(bool)
            ssim_np   = ssim_map.cpu().numpy()

            class_idx  = batch["class_idx"].numpy()
            sample_arr = batch["sample"].numpy()
            mask_ok_t  = batch["mask_ok"]
            cell_ids   = batch["cell_id"]
            time_labs  = batch["time_label"]

            B = pred_np.shape[0]
            for b in range(B):
                cls = int(class_idx[b])
                cls_letter = IDX_TO_CLASS[cls]
                own_ch = _OWN_CH[cls]
                m = mask_np[b]
                m_area = int(m.sum())

                p_all = pred_np[b]    # [3,H,W]
                t_all = target_np[b]

                pearson_own_full = _pearson(p_all[own_ch].ravel(), t_all[own_ch].ravel())

                if m_area >= 2:
                    pearson_own   = _pearson(p_all[own_ch][m], t_all[own_ch][m])
                    pearson_gfap  = _pearson(p_all[0][m], t_all[0][m])
                    pearson_olig2 = _pearson(p_all[1][m], t_all[1][m])
                    pearson_neun  = _pearson(p_all[2][m], t_all[2][m])

                    diff_own = p_all[own_ch][m] - t_all[own_ch][m]
                    mae_own  = float(np.abs(diff_own).mean())
                    mse_own  = float((diff_own ** 2).mean())
                    rmse_own = float(np.sqrt(mse_own))
                    psnr_own = float(10.0 * np.log10(1.0 / mse_own)) if mse_own > 1e-12 else float("inf")

                    ssim_own   = float(ssim_np[b, own_ch][m].mean())
                    ssim_gfap  = float(ssim_np[b, 0][m].mean())
                    ssim_olig2 = float(ssim_np[b, 1][m].mean())
                    ssim_neun  = float(ssim_np[b, 2][m].mean())

                    cf_real_own = central_fraction(t_all[own_ch], m, cfg.ELLIPSE_INNER_R)
                    cf_pred_own = central_fraction(p_all[own_ch], m, cfg.ELLIPSE_INNER_R)
                else:
                    pearson_own = pearson_gfap = pearson_olig2 = pearson_neun = float("nan")
                    mae_own = rmse_own = psnr_own = float("nan")
                    ssim_own = ssim_gfap = ssim_olig2 = ssim_neun = float("nan")
                    cf_real_own = cf_pred_own = float("nan")

                records.append({
                    "cell_key": f"{cls_letter}_{time_labs[b]}_{int(sample_arr[b])}_{cell_ids[b]}",
                    "fold": fold, "sample": int(sample_arr[b]), "class": cls_letter,
                    "class_idx": cls, "time_label": time_labs[b],
                    "mask_ok": bool(mask_ok_t[b]), "mask_area": m_area,
                    "pearson_own": pearson_own, "pearson_gfap": pearson_gfap,
                    "pearson_olig2": pearson_olig2, "pearson_neun": pearson_neun,
                    "pearson_own_full": pearson_own_full,
                    "ssim_own": ssim_own, "ssim_gfap": ssim_gfap,
                    "ssim_olig2": ssim_olig2, "ssim_neun": ssim_neun,
                    "psnr_own": psnr_own, "mae_own": mae_own, "rmse_own": rmse_own,
                    "pos_real_own": float(pos_real_b[b, own_ch]), "pos_pred_own": float(pos_pred_b[b, own_ch]),
                    "cf_real_own": cf_real_own, "cf_pred_own": cf_pred_own,
                    "pos_real_gfap": float(pos_real_b[b, 0]), "pos_real_olig2": float(pos_real_b[b, 1]),
                    "pos_real_neun": float(pos_real_b[b, 2]),
                    "pos_pred_gfap": float(pos_pred_b[b, 0]), "pos_pred_olig2": float(pos_pred_b[b, 1]),
                    "pos_pred_neun": float(pos_pred_b[b, 2]),
                })

    df = pd.DataFrame.from_records(records)
    df["time_rank"] = [TIME_RANK_MAP[c][t] for c, t in zip(df["class"], df["time_label"])]
    return df


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _agg_row(df: pd.DataFrame, dim: str, group: str) -> dict:
    r_val, r_lo, r_hi = bootstrap_ci(df["pearson_own"].values)
    return {
        "dimension": dim, "group": group, "n": len(df),
        "pearson_own_mean": r_val, "pearson_own_ci_lo": r_lo, "pearson_own_ci_hi": r_hi,
        "ssim_own_mean": float(np.nanmean(df["ssim_own"])),
        "mae_own_mean": float(np.nanmean(df["mae_own"])),
        "rmse_own_mean": float(np.nanmean(df["rmse_own"])),
        "psnr_own_mean": float(np.nanmean(df["psnr_own"].replace(np.inf, np.nan))),
        "pos_pearson": _pearson(df["pos_pred_own"].values, df["pos_real_own"].values),
        "cf_pearson": _pearson(df["cf_pred_own"].dropna().values,
                               df.loc[df["cf_pred_own"].notna(), "cf_real_own"].values)
                      if df["cf_pred_own"].notna().any() else float("nan"),
    }


def build_aggregate_table(all_df: pd.DataFrame) -> pd.DataFrame:
    rows = [_agg_row(all_df, "overall", "all")]
    for fold, g in all_df.groupby("fold"):
        rows.append(_agg_row(g, "fold", str(fold)))
    for cls, g in all_df.groupby("class"):
        rows.append(_agg_row(g, "class", cls))
    for marker in MARKER_NAMES:
        cls_letter = {v: k for k, v in CLASS_TO_OWN_MARKER.items()}[marker]
        g = all_df[all_df["class"] == cls_letter]
        rows.append(_agg_row(g, "marker_channel", marker))
    for (cls, t), g in all_df.groupby(["class", "time_label"]):
        rows.append(_agg_row(g, "class_time", f"{cls}:{t}"))
    for ok, g in all_df.groupby("mask_ok"):
        rows.append(_agg_row(g, "mask_ok", str(bool(ok))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_fidelity_bars(all_df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(SINGLE_W, 6.2), sharex=True)
    metrics = [("pearson_own", "Pearson r"), ("ssim_own", "SSIM"), ("mae_own", "MAE")]
    markers = MARKER_NAMES
    x = np.arange(len(markers))

    for ax, (col, ylabel) in zip(axes, metrics):
        means, los, his = [], [], []
        fold_vals = {0: [], 1: []}
        for m in markers:
            cls_letter = {v: k for k, v in CLASS_TO_OWN_MARKER.items()}[m]
            g = all_df[all_df["class"] == cls_letter]
            if col == "mae_own":
                v, lo, hi = bootstrap_ci(g[col].values)
            else:
                v, lo, hi = bootstrap_ci(g[col].values)
            means.append(v); los.append(v - lo); his.append(hi - v)
            for fold in (0, 1):
                gf = g[g["fold"] == fold]
                fold_vals[fold].append(float(np.nanmean(gf[col])))
        colors = [MARKER_COLOR[m] for m in markers]
        ax.bar(x, means, yerr=[los, his], color=colors, width=0.6, capsize=3)
        for fold, marker_sym in ((0, "o"), (1, "^")):
            ax.scatter(x, fold_vals[fold], color="black", marker=marker_sym, s=18, zorder=5,
                      label=f"fold {fold}")
        ax.set_ylabel(ylabel)
    axes[0].legend(fontsize=6, loc="lower right")
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([m.upper() if m != "olig2" else "Olig2" for m in
                               ["GFAP", "Olig2", "NeuN"]])
    axes[-1].set_xlabel("Own marker channel")
    fig.suptitle("the fidelity analysis: fidelity by marker (mean ± 95% bootstrap CI over cells)", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "F_fidelity_bars")


def fig_fidelity_by_time(all_df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(SINGLE_W, 2.6))
    for cls, label in [("a", "Astrocyte"), ("n", "Neuron"), ("o", "Oligodendrocyte")]:
        g = all_df[all_df["class"] == cls]
        ranks = sorted(g["time_rank"].unique())
        means = [float(np.nanmean(g[g["time_rank"] == r]["pearson_own"])) for r in ranks]
        labels = [sorted(TIME_RANK_MAP[cls].items(), key=lambda kv: kv[1])[r][0] for r in ranks]
        ax.plot(ranks, means, "o-", color=CLASS_COLOR[cls], label=label)
        for r, lab in zip(ranks, labels):
            ax.annotate(lab, (r, means[ranks.index(r)]), fontsize=5, textcoords="offset points",
                       xytext=(0, 4), ha="center")
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("Time stage rank (class-specific labels annotated)")
    ax.set_ylabel("Own-marker Pearson r")
    ax.legend(fontsize=6)
    fig.tight_layout()
    save_fig(fig, "F_fidelity_by_time")


def fig_qual_montage(all_df: pd.DataFrame, device: torch.device) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    cfgs = {f: dataclasses.replace(Config.default(), FOLD=f) for f in (0, 1)}
    cells_cache = {f: build_cell_inventory(cfgs[f]) for f in (0, 1)}
    masks_cache = {f: load_mask_cache(cfgs[f]) for f in (0, 1)}
    models: dict[int, StemCellNet] = {}
    for f in (0, 1):
        ckpt_path = cfgs[f].checkpoints_dir / f"model_fold{f}.pt"
        m = StemCellNet(cfgs[f]).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        load_weights(m, ckpt["model_state_dict"])
        m.eval()
        models[f] = m

    quantiles = [0.10, 0.25, 0.50, 0.75, 0.90]
    rng = np.random.default_rng(SEED)

    class_order = [("a", "Astrocyte"), ("n", "Neuron"), ("o", "Oligodendrocyte")]
    n_rows = len(class_order) * len(quantiles)
    fig, axes = plt.subplots(n_rows, 4, figsize=(DOUBLE_W, 1.05 * n_rows))

    col_titles = ["BF", "Predicted own-marker", "Real own-marker", "Signed error"]
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=7)

    # First pass: collect chosen cell keys and their diff range for a shared symmetric scale
    chosen: list[tuple] = []
    max_abs_err = 0.0
    for cls, cls_label in class_order:
        g = all_df[(all_df["class"] == cls) & (all_df["mask_area"] >= 2)].sort_values("pearson_own")
        n = len(g)
        for q in quantiles:
            idx = int(round(q * (n - 1)))
            row = g.iloc[idx]
            chosen.append((cls, cls_label, q, row))

    # Re-run inference for exactly the chosen cells (image arrays weren't cached)
    rendered = []
    for cls, cls_label, q, row in chosen:
        fold = int(row["fold"])
        cells = cells_cache[fold]
        cell_row = cells[
            (cells["class"] == cls) & (cells["time_label"] == row["time_label"]) &
            (cells["sample"] == row["sample"]) & (cells["cell_id"] == str(row["cell_id"] if "cell_id" in row else row["cell_key"].split("_")[-1]))
        ]
        if len(cell_row) == 0:
            # fall back: parse cell_id from cell_key (format class_time_sample_cellid)
            cell_id = row["cell_key"].split("_")[-1]
            cell_row = cells[
                (cells["class"] == cls) & (cells["time_label"] == row["time_label"]) &
                (cells["sample"] == row["sample"]) & (cells["cell_id"] == cell_id)
            ]
        cell_row = cell_row.iloc[[0]].reset_index(drop=True)
        ds = StemCellDataset(cell_row, cfgs[fold], ValTransform(cfgs[fold]), masks_cache[fold])
        sample = ds[0]
        bf_img = sample["image"][0:1].unsqueeze(0).to(device)
        target_img = sample["image"][1:4].numpy()
        own_ch = _OWN_CH[int(row["class_idx"])]
        with torch.no_grad():
            pred_img = models[fold](bf_img)["staining"][0].cpu().numpy()
        err = pred_img[own_ch] - target_img[own_ch]
        max_abs_err = max(max_abs_err, float(np.abs(err).max()))
        rendered.append((cls_label, q, row["pearson_own"], sample["image"][0].numpy(),
                         pred_img[own_ch], target_img[own_ch], err))

    norm = TwoSlopeNorm(vmin=-max_abs_err, vcenter=0.0, vmax=max_abs_err)
    im_err = None
    for i, (cls_label, q, r_val, bf_np, pred_np, real_np, err) in enumerate(rendered):
        bf_disp = (bf_np - bf_np.min()) / (bf_np.max() - bf_np.min() + 1e-8)
        axes[i, 0].imshow(bf_disp, cmap="gray", vmin=0, vmax=1)
        axes[i, 1].imshow(pred_np, cmap="viridis", vmin=0, vmax=1)
        axes[i, 2].imshow(real_np, cmap="viridis", vmin=0, vmax=1)
        im_err = axes[i, 3].imshow(err, cmap="RdBu_r", norm=norm)
        axes[i, 0].set_ylabel(f"{cls_label}\np{int(q*100)}  r={r_val:.2f}", fontsize=5.5, rotation=0,
                              ha="right", va="center", labelpad=28)
        for j in range(4):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])

    fig.subplots_adjust(left=0.14, right=0.90, top=0.965, bottom=0.005, hspace=0.30, wspace=0.05)
    fig.colorbar(im_err, ax=axes[:, 3].tolist(), fraction=0.02, pad=0.01, label="signed error")
    fig.suptitle("the fidelity analysis: quality montage, quantile-sampled (SEED=42, no cherry-picking; p10 = worst decile)",
                fontsize=7, y=0.99)
    save_fig(fig, "F_qual_montage")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_fidelity() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--figs-only", action="store_true")
    ap.add_argument("--max-cells", type=int, default=0, help="debug: subsample S_test per fold")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[fidelity] device={device}")

    cache_paths = {f: PERCELDIR / f"predictions_fold{f}.pkl.gz" for f in (0, 1)}
    dfs = []
    for fold in (0, 1):
        if cache_paths[fold].exists() and not args.force and not args.max_cells:
            print(f"[fidelity] fold={fold}: cache exists, loading {cache_paths[fold]}")
            df = pd.read_pickle(cache_paths[fold])
        elif args.figs_only:
            raise SystemExit(f"--figs-only but no cache at {cache_paths[fold]}")
        else:
            df = run_fold(fold, device, max_cells=args.max_cells)
            df.to_pickle(cache_paths[fold])
            print(f"[fidelity] fold={fold}: wrote {cache_paths[fold]} ({len(df):,} cells)")
        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)
    print(f"[fidelity] total cells: {len(all_df):,}")

    agg = build_aggregate_table(all_df)
    agg_path = TABDIR / "T2_fidelity.csv"
    agg.round(4).to_csv(agg_path, index=False)
    print(f"[fidelity] wrote {agg_path}")

    overall_val, overall_lo, overall_hi = bootstrap_ci(all_df["pearson_own"].values)
    fold0_mean = float(np.nanmean(all_df[all_df["fold"] == 0]["pearson_own"]))
    fold1_mean = float(np.nanmean(all_df[all_df["fold"] == 1]["pearson_own"]))

    per_class = {}
    for cls, g in all_df.groupby("class"):
        v, lo, hi = bootstrap_ci(g["pearson_own"].values)
        per_class[cls] = metrics_leaf(
            v, lo, hi, len(g),
            fold0=float(np.nanmean(g[g["fold"] == 0]["pearson_own"])),
            fold1=float(np.nanmean(g[g["fold"] == 1]["pearson_own"])),
        )

    pos_r = _pearson(all_df["pos_pred_own"].values, all_df["pos_real_own"].values)
    cf_mask = all_df["cf_pred_own"].notna()
    cf_r = _pearson(all_df.loc[cf_mask, "cf_pred_own"].values, all_df.loc[cf_mask, "cf_real_own"].values)

    r1_metrics = {
        "pearson_own": {
            "overall": metrics_leaf(overall_val, overall_lo, overall_hi, len(all_df),
                                    fold0=fold0_mean, fold1=fold1_mean),
            "per_class": per_class,
        },
        "ssim_own_mean": float(np.nanmean(all_df["ssim_own"])),
        "mae_own_mean": float(np.nanmean(all_df["mae_own"])),
        "rmse_own_mean": float(np.nanmean(all_df["rmse_own"])),
        "psnr_own_mean": float(np.nanmean(all_df["psnr_own"].replace(np.inf, np.nan))),
        "pos_pearson_own": pos_r,
        "cf_pearson_own": cf_r,
        "n_total": int(len(all_df)),
        "n_mask_ok_true": int((all_df["mask_ok"]).sum()),
        "n_mask_ok_false": int((~all_df["mask_ok"]).sum()),
    }
    update_metrics_json("r1", r1_metrics)
    print(f"[fidelity] metrics.json updated")

    print("\n[fidelity] === GREEN-LIGHT CHECK ===")
    print(f"  own-marker Pearson overall: {overall_val:.4f}  [{overall_lo:.4f}, {overall_hi:.4f}]  "
         f"fold0={fold0_mean:.4f} fold1={fold1_mean:.4f}")
    all_pass = 0.86 <= overall_val <= 0.90
    for cls, leaf in per_class.items():
        v = leaf["value"]
        ok = 0.86 <= v <= 0.90
        all_pass &= ok
        print(f"  class={cls}: {v:.4f}  {'PASS' if ok else 'OUT OF [0.86,0.90] -- flag for report'}")
    print(f"  GREEN-LIGHT: {'PASS' if all_pass else 'REVIEW NEEDED (see per-class values above)'}")

    print("\n[fidelity] plotting figures ...")
    fig_fidelity_bars(all_df)
    fig_fidelity_by_time(all_df)
    fig_qual_montage(all_df, device)
    print("[fidelity] done. figs -> outputs/paper_recon/figs/{F_fidelity_bars,F_fidelity_by_time,F_qual_montage}.{png,pdf,svg}")


# ------------------------------------------------------------------------
# from null_ladder.py
# ------------------------------------------------------------------------
"""The baseline / null ladder (the most important honesty gate).

Inference only. For each fold's frozen checkpoint, on the same S_test
cells as the fidelity analysis, scores five null predictors plus the decisive shuffled-pairing
control against the model's own predictions (reused from the fidelity analysis' per-cell cache
where possible). Reports Delta_specific = mean(pearson_own_matched) -
mean(pearson_own_shuffled): if <= 0.02, the paper's claim must narrow to
per-cell intensity/positivity prediction rather than morphological
reconstruction -- this script reports whatever number comes out, it does not
retune anything to make the gap look bigger.

Requires data/predictions_fold{0,1}.pkl.gz to exist (run
reconstruction_fidelity.py first) for the matched (model) pearson_own values and cell
metadata (class, time_label, sample, mask_area, mask_ok).

Run from project root:
    python scripts/null_ladder.py [--force] [--max-cells N]
"""



sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))







# ---------------------------------------------------------------------------
# Per-fold raw-map collection (predicted own map, real own map, mask, bf-disp)
# ---------------------------------------------------------------------------

def collect_fold_arrays(fold: int, device: torch.device, max_cells: int = 0) -> dict:
    cfg = dataclasses.replace(Config.default(), FOLD=fold)
    cells = build_cell_inventory(cfg)
    masks = load_mask_cache(cfg)
    test_df = make_split(cells, fold=fold, split="test")
    if max_cells > 0:
        test_df = test_df.sample(n=min(max_cells, len(test_df)), random_state=SEED).reset_index(drop=True)

    ckpt_path = cfg.checkpoints_dir / f"model_fold{fold}.pt"
    model = StemCellNet(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    load_weights(model, ckpt["model_state_dict"])
    model.eval()

    ds = StemCellDataset(test_df, cfg, ValTransform(cfg), masks)
    loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                        num_workers=cfg.NUM_WORKERS, pin_memory=(device.type == "cuda"))

    N = len(test_df)
    P = cfg.PAD_SIZE
    pred_own = np.empty((N, P, P), dtype=np.float32)
    real_own = np.empty((N, P, P), dtype=np.float32)
    bf_disp  = np.empty((N, P, P), dtype=np.float32)
    mask_arr = np.empty((N, P, P), dtype=bool)
    cell_keys = []
    classes, time_labels, samples, mask_oks = [], [], [], []

    ptr = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"ladder collect fold{fold}", unit="batch"):
            bf     = batch["image"][:, 0:1].to(device)
            target = batch["image"][:, 1:4]
            mask_t = batch["mask"]
            pred   = model(bf)["staining"].cpu().numpy()
            target_np = target.numpy()
            mask_np   = mask_t.numpy().astype(bool)
            bf_np     = batch["image"][:, 0].numpy()

            class_idx = batch["class_idx"].numpy()
            B = pred.shape[0]
            for b in range(B):
                cls = int(class_idx[b])
                own_ch = _OWN_CH[cls]
                pred_own[ptr] = pred[b, own_ch]
                real_own[ptr] = target_np[b, own_ch]
                mask_arr[ptr] = mask_np[b]
                bfi = bf_np[b]
                rng_ = bfi.max() - bfi.min()
                bf_disp[ptr] = (bfi - bfi.min()) / rng_ if rng_ > 1e-8 else np.zeros_like(bfi)
                cell_keys.append(f"{IDX_TO_CLASS[cls]}_{batch['time_label'][b]}_{int(batch['sample'][b])}_{batch['cell_id'][b]}")
                classes.append(IDX_TO_CLASS[cls])
                time_labels.append(batch["time_label"][b])
                samples.append(int(batch["sample"][b]))
                mask_oks.append(bool(batch["mask_ok"][b]))
                ptr += 1

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    meta = pd.DataFrame({
        "cell_key": cell_keys, "class": classes, "time_label": time_labels,
        "sample": samples, "mask_ok": mask_oks,
        "mask_area": mask_arr.reshape(N, -1).sum(axis=1),
    })
    return {"pred_own": pred_own, "real_own": real_own, "mask": mask_arr,
            "bf_disp": bf_disp, "meta": meta, "cfg": cfg}


def collect_population_template(fold: int, device: torch.device, per_class_n: int = 5000) -> dict[str, np.ndarray]:
    """Mean real own-marker map over (a subsample of) train_inner, per class."""
    cfg = dataclasses.replace(Config.default(), FOLD=fold)
    cells = build_cell_inventory(cfg)
    masks = load_mask_cache(cfg)
    s_train = make_split(cells, fold=fold, split="train")
    train_inner, _ = make_inner_val_split(s_train, cfg.VAL_INNER_FRAC, cfg.INNER_SPLIT_SEED)

    templates: dict[str, np.ndarray] = {}
    for cls_letter, cls_idx in [("a", 0), ("n", 1), ("o", 2)]:
        own_ch = _OWN_CH[cls_idx]
        sub = train_inner[train_inner["class"] == cls_letter]
        if len(sub) > per_class_n:
            sub = sub.sample(n=per_class_n, random_state=SEED)
        ds = StemCellDataset(sub.reset_index(drop=True), cfg, ValTransform(cfg), masks)
        loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                            num_workers=cfg.NUM_WORKERS)
        acc = np.zeros((cfg.PAD_SIZE, cfg.PAD_SIZE), dtype=np.float64)
        n = 0
        for batch in loader:
            target = batch["image"][:, 1:4].numpy()
            acc += target[:, own_ch].sum(axis=0)
            n += target.shape[0]
        templates[cls_letter] = (acc / max(n, 1)).astype(np.float32)
    return templates


# ---------------------------------------------------------------------------
# Shuffled-pairing null
# ---------------------------------------------------------------------------

def build_shuffled_pairs(meta: pd.DataFrame, n_perms: int = 6, tol: float = 0.10, seed: int = SEED) -> list[np.ndarray]:
    """For each cell i, draw n_perms partner indices j!=i from the same
    (class, time_label) stratum with mask_area within +-tol, seed 42.
    Falls back to nearest-mask_area cell in stratum if none qualify.
    Returns list of length n_perms, each an int array of partner indices [N].
    """
    rng = np.random.default_rng(seed)
    n = len(meta)
    area = meta["mask_area"].values.astype(np.float64)
    strata = (meta["class"].astype(str) + "_" + meta["time_label"].astype(str)).values
    unique_strata = np.unique(strata)

    perms = [np.full(n, -1, dtype=np.int64) for _ in range(n_perms)]
    for s in unique_strata:
        idx = np.where(strata == s)[0]
        if len(idx) < 2:
            continue
        a_s = area[idx]
        for local_i, i in enumerate(idx):
            lo, hi = a_s[local_i] * (1 - tol), a_s[local_i] * (1 + tol)
            cand_mask = (a_s >= lo) & (a_s <= hi)
            cand_mask[local_i] = False
            cand_local = np.where(cand_mask)[0]
            if len(cand_local) == 0:
                order = np.argsort(np.abs(a_s - a_s[local_i]))
                order = order[order != local_i]
                cand_local = order[:max(1, min(5, len(order)))]
            cand_global = idx[cand_local]
            for p in range(n_perms):
                perms[p][i] = rng.choice(cand_global)
    return perms


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _masked_pearson_stack(pred_stack: np.ndarray, real_stack: np.ndarray, mask_stack: np.ndarray) -> np.ndarray:
    """Per-cell within-mask Pearson for stacked [N,H,W] arrays. Vectorized over cells."""
    N = pred_stack.shape[0]
    out = np.full(N, np.nan, dtype=np.float64)
    for i in range(N):
        m = mask_stack[i]
        if int(m.sum()) < 2:
            continue
        out[i] = _pearson(pred_stack[i][m], real_stack[i][m])
    return out


def _own_masks_pearson_stack(pred_stack: np.ndarray, partner_real_stack: np.ndarray,
                             mask_stack: np.ndarray, partner_mask_stack: np.ndarray) -> np.ndarray:
    """Shuffled pairing with each image inside its own cell's mask ("own masks"): the prediction of cell i keeps only the
    pixels of M_i and the real map of its partner j only those of M_j, each set to zero elsewhere, and the correlation is
    taken over the union M_i | M_j. Neither map is read outside the cell it belongs to."""
    p = np.where(mask_stack, pred_stack, 0.0).astype(np.float32)
    r = np.where(partner_mask_stack, partner_real_stack, 0.0).astype(np.float32)
    return _masked_pearson_stack(p, r, mask_stack | partner_mask_stack)


def _masked_mae_ssim(pred_stack, real_stack, mask_stack, stain_fn, device) -> tuple[np.ndarray, np.ndarray]:
    N = pred_stack.shape[0]
    mae = np.full(N, np.nan, dtype=np.float64)
    ssim = np.full(N, np.nan, dtype=np.float64)
    bs = 256
    for start in range(0, N, bs):
        end = min(start + bs, N)
        p = torch.from_numpy(pred_stack[start:end]).unsqueeze(1).to(device)
        t = torch.from_numpy(real_stack[start:end]).unsqueeze(1).to(device)
        with torch.no_grad():
            smap = stain_fn._ssim_map(p, t).cpu().numpy()[:, 0]
        for i in range(end - start):
            m = mask_stack[start + i]
            if int(m.sum()) < 2:
                continue
            mae[start + i] = np.abs(pred_stack[start + i][m] - real_stack[start + i][m]).mean()
            ssim[start + i] = smap[i][m].mean()
    return mae, ssim


# ---------------------------------------------------------------------------
# Stratum-confound check for the positivity / central-fraction null
#
# A globally-pooled Pearson r over (pred_i, real_j) with j drawn from the SAME
# stratum as i is not a clean cell-specific null: if class x time_label groups
# differ systematically in their typical positivity/central-fraction level
# (very plausible -- differentiation stage genuinely shifts marker expression),
# the pooled r for BOTH the matched and the within-stratum-shuffled pairing can
# be inflated (or deflated) by that between-stratum (ecological) covariance,
# in a way that does not net out cleanly for every summary statistic. The fix:
# compute the correlation WITHIN each stratum and combine with an n-weighted
# mean, which removes the between-stratum component entirely.
# ---------------------------------------------------------------------------

def _stratum_weighted_r(pred: np.ndarray, real: np.ndarray, strata: np.ndarray, min_n: int = 5) -> tuple[float, int, int]:
    """N-weighted mean of per-stratum Pearson r. Returns (combined_r, n_strata_used, n_cells_used)."""
    df = pd.DataFrame({"pred": pred, "real": real, "stratum": strata}).dropna(subset=["pred", "real"])
    num, w_total, n_strata = 0.0, 0, 0
    for _, g in df.groupby("stratum"):
        if len(g) < min_n:
            continue
        r = _pearson(g["pred"].values, g["real"].values)
        if not np.isfinite(r):
            continue
        num += r * len(g)
        w_total += len(g)
        n_strata += 1
    combined = num / w_total if w_total > 0 else float("nan")
    return combined, n_strata, w_total


def _global_shuffle_pearson(pred: np.ndarray, real: np.ndarray, seed: int) -> float:
    """Pearson r under a single FULLY RANDOM permutation of real (stratum ignored)."""
    rng = np.random.default_rng(seed)
    n = len(real)
    perm = rng.permutation(n)
    self_pair = perm == np.arange(n)
    if self_pair.any():
        idx = np.where(self_pair)[0]
        perm[idx] = np.roll(perm[idx], 1)
    ok = np.isfinite(pred) & np.isfinite(real[perm])
    return _pearson(pred[ok], real[perm][ok])


def four_number_report(name: str, pred: np.ndarray, real: np.ndarray,
                       real_shuffled_stratified: np.ndarray, strata: np.ndarray, seed: int = SEED) -> dict:
    a_val = _pearson(pred[np.isfinite(pred) & np.isfinite(real)],
                     real[np.isfinite(pred) & np.isfinite(real)])
    b_val = _global_shuffle_pearson(pred, real, seed)
    c_val, c_strata, c_n = _stratum_weighted_r(pred, real, strata)
    d_val, d_strata, d_n = _stratum_weighted_r(pred, real_shuffled_stratified, strata)
    honest_delta = c_val - d_val
    print(f"\n[ladder] {name} -- stratum-confound four-number report (stratum = class x time_label):")
    print(f"  (a) all cells, matched:                 r={a_val:.4f}  n={int((np.isfinite(pred)&np.isfinite(real)).sum()):,}")
    print(f"  (b) all cells, GLOBAL shuffle:           r={b_val:.4f}  (stratum ignored -- pure random pairing)")
    print(f"  (c) within-stratum, matched:             r={c_val:.4f}  ({c_strata} strata, n={c_n:,}) <- honest cell-specific number")
    print(f"  (d) within-stratum, shuffled:            r={d_val:.4f}  ({d_strata} strata, n={d_n:,})")
    print(f"  HONEST DELTA (c - d):                    {honest_delta:.4f}")
    return {
        "a_all_cells_matched": a_val, "b_all_cells_global_shuffle": b_val,
        "c_within_stratum_matched": c_val, "c_n_strata": c_strata, "c_n_cells": c_n,
        "d_within_stratum_shuffled": d_val, "d_n_strata": d_strata, "d_n_cells": d_n,
        "honest_delta_c_minus_d": honest_delta,
    }


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def fig_null_ladder(bar_data: dict, matched: np.ndarray, shuffled: np.ndarray) -> None:
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_W, 3.0))

    order = ["model", "shuffled", "population-template", "BF-identity", "mask-prior", "constant"]
    colors = [OKABE_ITO["blue"], OKABE_ITO["vermillion"], OKABE_ITO["orange"],
             OKABE_ITO["sky_blue"], OKABE_ITO["purple"], OKABE_ITO["black"]]
    vals = [bar_data[k] for k in order]
    axes[0].bar(range(len(order)), vals, color=colors)
    axes[0].set_xticks(range(len(order)))
    axes[0].set_xticklabels(order, rotation=30, ha="right", fontsize=6.5)
    axes[0].set_ylabel("Own-marker Pearson r")
    axes[0].axhline(0, color="gray", lw=0.5)
    axes[0].set_title("(a) predictor ladder", fontsize=8)

    n = min(500, len(matched))
    sub_idx = rng.choice(len(matched), n, replace=False)
    m_sub, s_sub = matched[sub_idx], shuffled[sub_idx]
    parts = axes[1].violinplot([m_sub[np.isfinite(m_sub)], s_sub[np.isfinite(s_sub)]],
                               showmeans=True, showextrema=False)
    for i, x in enumerate([1, 2]):
        jitter = rng.normal(0, 0.02, n)
        axes[1].scatter(np.full(n, x) + jitter, [m_sub, s_sub][i], s=2, alpha=0.15,
                        color=OKABE_ITO["blue"] if i == 0 else OKABE_ITO["vermillion"])
    for i in range(n):
        axes[1].plot([1, 2], [m_sub[i], s_sub[i]], color="gray", alpha=0.03, lw=0.4)
    axes[1].set_xticks([1, 2]); axes[1].set_xticklabels(["matched", "shuffled"])
    axes[1].set_ylabel("Own-marker Pearson r")
    axes[1].set_title(f"(b) paired per-cell comparison (n={n} subsample)", fontsize=8)

    fig.tight_layout()
    save_fig(fig, "F_null_ladder")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_ladder() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-cells", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ladder] device={device}")

    r1_paths = {f: PERCELDIR / f"predictions_fold{f}.pkl.gz" for f in (0, 1)}
    for f in (0, 1):
        assert r1_paths[f].exists(), f"the fidelity analysis must run first: missing {r1_paths[f]}"

    stain_fn = StainingLoss().to(device)

    all_rows = []
    all_matched, all_shuffled = [], []
    all_pos_pred, all_pos_shuffled_real = [], []

    for fold in (0, 1):
        print(f"\n[ladder] === fold {fold} ===")
        arrs = collect_fold_arrays(fold, device, max_cells=args.max_cells)
        pred_own, real_own, mask_arr, bf_disp, meta, cfg = (
            arrs["pred_own"], arrs["real_own"], arrs["mask"], arrs["bf_disp"], arrs["meta"], arrs["cfg"])
        N = len(meta)

        # --- matched (model) pearson: recompute here for exact index alignment with nulls ---
        matched_pearson = _masked_pearson_stack(pred_own, real_own, mask_arr)

        # --- 1. constant: per-cell spatial mean of the REAL own map (within mask) ---
        const_pred = np.array([
            real_own[i][mask_arr[i]].mean() if mask_arr[i].sum() >= 2 else np.nan
            for i in range(N)
        ])
        const_pred_stack = np.stack([np.full((cfg.PAD_SIZE, cfg.PAD_SIZE), c, dtype=np.float32)
                                     for c in np.nan_to_num(const_pred)])
        const_pearson = np.full(N, 0.0)  # Pearson == 0 by construction (zero variance predictor)
        const_mae, const_ssim = _masked_mae_ssim(const_pred_stack, real_own, mask_arr, stain_fn, device)

        # --- 2. BF-identity ---
        bf_pearson = _masked_pearson_stack(bf_disp, real_own, mask_arr)

        # --- 3. mask-prior: Otsu mask, Gaussian blur sigma=2 ---
        mask_blur = np.stack([gaussian_filter(mask_arr[i].astype(np.float32), sigma=2) for i in range(N)])
        maskprior_pearson = _masked_pearson_stack(mask_blur, real_own, mask_arr)

        # --- 4. population-template ---
        templates = collect_population_template(fold, device, per_class_n=5000)
        template_stack = np.stack([templates[c] for c in meta["class"]])
        template_pearson = _masked_pearson_stack(template_stack, real_own, mask_arr)

        # --- 5. shuffled-pairing null (the decisive control), scored with each image inside its own cell's mask ---
        perms = build_shuffled_pairs(meta, n_perms=6, tol=0.10, seed=SEED)
        shuffled_pearson_perms = []
        for p_idx, partner_idx in enumerate(perms):
            shuffled_pearson_perms.append(
                _own_masks_pearson_stack(pred_own, real_own[partner_idx], mask_arr, mask_arr[partner_idx]))
        shuffled_main = shuffled_pearson_perms[0]
        shuffled_extra = np.stack(shuffled_pearson_perms[1:])  # [5, N]
        # the same partners with both maps inside M_i, kept to compare the scoring regions
        shuffled_mask_i = _masked_pearson_stack(pred_own, real_own[perms[0]], mask_arr)

        # positivity / central-fraction shuffled null: pred_own (from the fidelity analysis) vs shuffled
        # partner's real_own -- partner drawn from the SAME (class,time_label) stratum
        # (perms[0], built above), so this is a WITHIN-stratum shuffle by construction.
        r1_df = pd.read_pickle(r1_paths[fold])
        r1_df = r1_df.set_index("cell_key").loc[meta["cell_key"]].reset_index()
        pos_pred = r1_df["pos_pred_own"].values
        pos_real = r1_df["pos_real_own"].values
        pos_real_shuffled = pos_real[perms[0]]
        cf_pred = r1_df["cf_pred_own"].values
        cf_real = r1_df["cf_real_own"].values
        cf_real_shuffled = cf_real[perms[0]]

        fold_df = meta.copy()
        fold_df["fold"] = fold
        fold_df["pearson_own_matched"] = matched_pearson
        fold_df["pearson_own_shuffled"] = shuffled_main
        fold_df["pearson_own_shuffled_std"] = shuffled_extra.std(axis=0)
        fold_df["pearson_own_shuffled_mask_i"] = shuffled_mask_i
        fold_df["pearson_const"] = const_pearson
        fold_df["mae_const"] = const_mae
        fold_df["ssim_const"] = const_ssim
        fold_df["pearson_bf_identity"] = bf_pearson
        fold_df["pearson_mask_prior"] = maskprior_pearson
        fold_df["pearson_population_template"] = template_pearson
        fold_df["pos_pred_own"] = pos_pred
        fold_df["pos_real_own"] = pos_real
        fold_df["pos_real_own_shuffled"] = pos_real_shuffled
        fold_df["cf_pred_own"] = cf_pred
        fold_df["cf_real_own"] = cf_real
        fold_df["cf_real_own_shuffled"] = cf_real_shuffled
        all_rows.append(fold_df)
        all_matched.append(matched_pearson)
        all_shuffled.append(shuffled_main)
        all_pos_pred.append(pos_pred)
        all_pos_shuffled_real.append(pos_real_shuffled)

        del pred_own, real_own, mask_arr, bf_disp, const_pred_stack, mask_blur, template_stack
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    all_df = pd.concat(all_rows, ignore_index=True)
    percell_path = PERCELDIR / "ladder_scores.pkl.gz"
    all_df.to_pickle(percell_path)
    print(f"\n[ladder] wrote {percell_path} ({len(all_df):,} cells)")

    # The score of a cell is rho = |r|, the absolute within-mask Pearson correlation, taken per cell before any average.
    # The per-cell table written above keeps the signed r; every summary below reads the absolute values.
    score_cols = [c for c in all_df.columns if c.startswith("pearson_") and not c.endswith("_std")]
    all_df = all_df.copy()
    all_df[score_cols] = all_df[score_cols].abs()
    matched = np.abs(np.concatenate(all_matched))
    shuffled = np.abs(np.concatenate(all_shuffled))
    pos_pred_all = np.concatenate(all_pos_pred)
    pos_shuf_real_all = np.concatenate(all_pos_shuffled_real)

    delta_val, delta_lo, delta_hi = bootstrap_ci(matched - shuffled)
    print("\n[ladder] === HONESTY GATE ===")
    print(f"  Delta_specific (overall) = {delta_val:.4f}  [{delta_lo:.4f}, {delta_hi:.4f}]  "
         f"n={len(matched):,}")

    per_class_delta = {}
    for cls, g in all_df.groupby("class"):
        d = g["pearson_own_matched"].values - g["pearson_own_shuffled"].values
        v, lo, hi = bootstrap_ci(d)
        per_class_delta[cls] = metrics_leaf(v, lo, hi, len(g))
        print(f"  Delta_specific class={cls}: {v:.4f}  [{lo:.4f}, {hi:.4f}]  n={len(g):,}")

    if delta_val <= 0.02:
        print("  *** STOP: Delta_specific <= 0.02 -- reconstruction fidelity is explained by a "
             "shared shape prior. Narrow paper claim to per-cell intensity/positivity prediction. ***")
    else:
        print(f"  Delta_specific > 0.10: {'YES' if delta_val > 0.10 else 'NO (between 0.02 and 0.10 -- borderline, report as-is)'}")

    print("\n[ladder] === SCORING REGIONS (shuffled-pairing null, own-marker score rho = |r|) ===")
    print("  matched  : pearson(pred_i, real_i) within M_i")
    print("  shuffled : pearson(pred_i zeroed outside M_i, real_j zeroed outside M_j) over M_i | M_j  (own masks)")
    print("  pearson_own_shuffled_mask_i keeps the same partners with both maps inside M_i, for comparison.")

    strata_all = (all_df["class"].astype(str) + "_" + all_df["time_label"].astype(str)).values
    pos_report = four_number_report(
        "positivity (pos_pred_own vs pos_real_own)",
        pos_pred_all, all_df["pos_real_own"].values, pos_shuf_real_all, strata_all,
    )
    cf_report = four_number_report(
        "central fraction (cf_pred_own vs cf_real_own)",
        all_df["cf_pred_own"].values, all_df["cf_real_own"].values,
        all_df["cf_real_own_shuffled"].values, strata_all,
    )

    bar_means = {
        "model": float(np.nanmean(matched)),
        "shuffled": float(np.nanmean(shuffled)),
        "population-template": float(np.nanmean(all_df["pearson_population_template"])),
        "BF-identity": float(np.nanmean(all_df["pearson_bf_identity"])),
        "mask-prior": float(np.nanmean(all_df["pearson_mask_prior"])),
        "constant": float(np.nanmean(all_df["pearson_const"])),
    }
    print("\n[ladder] ladder means:")
    for k, v in bar_means.items():
        print(f"  {k:>22s}: {v:.4f}")

    r2_metrics = {
        "delta_specific": {
            "overall": metrics_leaf(delta_val, delta_lo, delta_hi, len(matched),
                                    fold0=float(np.nanmean((all_df[all_df['fold']==0]['pearson_own_matched']
                                                           - all_df[all_df['fold']==0]['pearson_own_shuffled']))),
                                    fold1=float(np.nanmean((all_df[all_df['fold']==1]['pearson_own_matched']
                                                           - all_df[all_df['fold']==1]['pearson_own_shuffled'])))),
            "per_class": per_class_delta,
        },
        "ladder_means": bar_means,
        "scoring": (
            "rho = |r| per cell, then averaged. Shuffled pairing in own masks: pred_i zeroed outside M_i, real_j "
            "zeroed outside M_j, correlated over M_i | M_j (pearson_own_shuffled_mask_i: both maps inside M_i)."
        ),
        "positivity_null_stratum_report": pos_report,
        "central_fraction_null_stratum_report": cf_report,
        "n_total": int(len(all_df)),
        "note": ("population-template computed from a 5000-cell/class subsample of train_inner "
                "(not the full ~17-51k) for tractability; shuffled null matched within "
                "(class, time_label) stratum, mask_area +-10%, seed=42, 6 permutations "
                "(1 run_ladder + 5 for spread, std reported per cell as pearson_own_shuffled_std). "
                "positivity/central-fraction null reports the stratum-aware four-number "
                "breakdown (a-d) per the user's 2026-07-24 request, since a globally-pooled "
                "matched-vs-shuffled r can be inflated or deflated by between-stratum "
                "(class x time_label) variance shared by both terms."),
    }
    update_metrics_json("r2", r2_metrics)

    agg_rows = []
    for dim_name, g in [("overall", all_df)] + [("fold", g) for _, g in all_df.groupby("fold")] + \
                       [("class", g) for _, g in all_df.groupby("class")]:
        agg_rows.append({
            "dimension": dim_name,
            "n": len(g),
            "pearson_model": float(np.nanmean(g["pearson_own_matched"])),
            "pearson_shuffled": float(np.nanmean(g["pearson_own_shuffled"])),
            "pearson_population_template": float(np.nanmean(g["pearson_population_template"])),
            "pearson_bf_identity": float(np.nanmean(g["pearson_bf_identity"])),
            "pearson_mask_prior": float(np.nanmean(g["pearson_mask_prior"])),
            "pearson_constant": float(np.nanmean(g["pearson_const"])),
            "mae_constant": float(np.nanmean(g["mae_const"])),
            "ssim_constant": float(np.nanmean(g["ssim_const"])),
            "delta_specific": float(np.nanmean(g["pearson_own_matched"] - g["pearson_own_shuffled"])),
        })
    agg_df = pd.DataFrame(agg_rows)
    agg_path = TABDIR / "T3_nulls.csv"
    agg_df.round(4).to_csv(agg_path, index=False)
    print(f"[ladder] wrote {agg_path}")

    print("\n[ladder] plotting F_null_ladder ...")
    fig_null_ladder(bar_means, matched, shuffled)
    print("[ladder] done.")


# ------------------------------------------------------------------------
# from ladder_statistics.py
# ------------------------------------------------------------------------
"""Statistical treatment of the ladder: Fisher z, clustered bootstrap, paired deltas.

Three things a referee is entitled to ask about the ladder as reported, all
answerable from the frozen per-cell table with no inference:

1. AVERAGING CONVENTION. Every rung is reported as an arithmetic mean of per-cell
   Pearson r. Correlations are not additive, so the conventional treatment is to
   average in Fisher z and transform back. If the two agree the convention is
   immaterial and saying so closes the question; if they disagree, the gaps
   themselves are partly an artifact of the choice.

2. UNCERTAINTY. The manuscript prints cell-level bootstrap CIs while also arguing
   that cells within a replicate are not independent, which is inconsistent. The
   honest unit is the stratum: 18 of them, being replicate x lineage x time. A
   clustered bootstrap over those units gives an interval that respects the
   dependence the paper itself describes.

3. PAIRED EVIDENCE. Delta_spec is a difference of two means. The paired per-cell
   distribution says more: how often the matched score actually beats its own
   shuffled partner, cell by cell, which no difference of means can show.

Reads only data/ladder_scores.pkl.gz. Writes nothing under
outputs/paper_recon/.

Output -> outputs/ladder_stats/ladder_statistics.{csv,md}

Run from repo root:  python src/null_ladder.py statistics
"""
sys.path.insert(0, ".")

SRC = "data/ladder_scores.pkl.gz"
OUTDIR = "outputs/ladder_stats"
N_BOOT = 2000

RUNGS = [
    ("model", "pearson_own_matched"),
    ("shape prior", "pearson_mask_prior"),
    ("population template", "pearson_population_template"),
    ("shuffled pairing (own masks)", "pearson_own_shuffled"),
    ("brightfield identity", "pearson_bf_identity"),
    ("constant", "pearson_const"),
]
LINEAGE = {"a": "astrocytes", "n": "neurons", "o": "oligodendrocytes"}


def fisher_mean(r):
    """Mean correlation via Fisher z. Clipped just inside +-1 so atanh is finite."""
    r = np.asarray(r, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return np.nan
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    return float(np.tanh(z.mean()))


def clustered_bootstrap(df, value_fn, n_boot=N_BOOT, seed=SEED):
    """Resample the 18 (sample x class x time_label) strata with replacement."""
    rng = np.random.default_rng(seed)
    keys = df["_stratum"].unique()
    groups = {k: df[df["_stratum"] == k] for k in keys}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(keys, size=len(keys), replace=True)
        out.append(value_fn(pd.concat([groups[k] for k in pick], ignore_index=True)))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def _spread(v):
    """mean, SD, median, Q1, Q3 over cells (NaN dropped)."""
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    return (float(v.mean()), float(v.std(ddof=1)), float(np.median(v)),
            float(np.percentile(v, 25)), float(np.percentile(v, 75)))


def run_statistics():
    signed = pd.read_pickle(SRC)
    # the score of a cell is rho = |r|, taken per cell before any average; the table stores the signed r
    d = signed.copy()
    score_cols = [c for c in d.columns if c.startswith("pearson_") and not c.endswith("_std")]
    d[score_cols] = d[score_cols].abs()
    d["_stratum"] = (d["sample"].astype(str) + "|" + d["class"].astype(str)
                     + "|" + d["time_label"].astype(str))
    n_strata = d["_stratum"].nunique()
    print("cells %d, strata %d" % (len(d), n_strata))

    rows = []
    for name, col in RUNGS:
        mean, sd, med, q1, q3 = _spread(d[col].values)
        sv = signed[col].values
        rows.append({"rung": name, "mean": mean, "sd": sd, "median": med, "q1": q1, "q3": q3,
                     "fisher_z": fisher_mean(d[col].values), "signed_mean": float(np.nanmean(sv)),
                     "neg_frac": float(np.mean(sv[np.isfinite(sv)] < 0))})
    tab = pd.DataFrame(rows)

    m, s, p = (d[c].values for c in ("pearson_own_matched", "pearson_own_shuffled", "pearson_mask_prior"))
    s_i = d["pearson_own_shuffled_mask_i"].values
    gaps = {"Delta_shape (model - shape prior)": (m, p), "Delta_spec (model - shuffled, own masks)": (m, s)}

    print("clustered bootstrap over %d strata, %d resamples ..." % (n_strata, N_BOOT), flush=True)
    lo_rho, hi_rho = clustered_bootstrap(d, lambda x: float(np.nanmean(x["pearson_own_matched"])))
    ci = {
        "Delta_shape (model - shape prior)": clustered_bootstrap(
            d, lambda x: float(np.nanmean(x["pearson_own_matched"]) - np.nanmean(x["pearson_mask_prior"]))),
        "Delta_spec (model - shuffled, own masks)": clustered_bootstrap(
            d, lambda x: float(np.nanmean(x["pearson_own_matched"]) - np.nanmean(x["pearson_own_shuffled"]))),
    }

    os.makedirs(OUTDIR, exist_ok=True)
    tab.to_csv(f"{OUTDIR}/ladder_statistics.csv", index=False)

    L = ["# Statistical treatment of the ladder", "",
         f"n = {len(d):,} cells in {n_strata} strata (replicate x lineage x time point).",
         "Computed from the frozen per-cell table; no inference. The score of a cell is rho = |r|, the absolute",
         "within-mask Pearson correlation, taken per cell before any average; the table keeps the signed r.", "",
         "## 1. The ladder over all cells", "",
         "| rung | mean | SD | median [Q1, Q3] | Fisher-z mean | signed mean | cells with r < 0 |",
         "|---|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        L.append("| %s | %.4f | %.4f | %.4f [%.4f, %.4f] | %.4f | %+.4f | %.1f%% |"
                 % (r["rung"], r["mean"], r["sd"], r["median"], r["q1"], r["q3"], r["fisher_z"], r["signed_mean"],
                    100 * r["neg_frac"]))
    L += ["", "The constant predictor has zero variance, so its r is undefined and is set to 0.", "",
          "## 2. By lineage (mean +- SD; median [Q1, Q3])", "",
          "| rung | " + " | ".join(LINEAGE.values()) + " |", "|---|" + "---|" * len(LINEAGE)]
    for name, col in RUNGS[:-1]:
        cells = []
        for k in LINEAGE:
            mean, sd, med, q1, q3 = _spread(d.loc[d["class"] == k, col].values)
            cells.append("%.3f +- %.3f; %.3f [%.3f, %.3f]" % (mean, sd, med, q1, q3))
        L.append(f"| {name} | " + " | ".join(cells) + " |")

    L += ["", "## 3. The two gaps", "",
          "The gap to the most demanding floor, the shape prior, leads; the gap to the shuffled pairing asks a",
          "different question, whether a prediction belongs to its own cell.", "",
          "| gap | mean | Fisher z | clustered 95% CI | cells where the model is higher | median paired difference [IQR] |",
          "|---|---|---|---|---|---|"]
    for name, (a, b) in gaps.items():
        ok = np.isfinite(a) & np.isfinite(b)
        diff = a[ok] - b[ok]
        lo, hi = ci[name]
        L.append("| %s | %+.4f | %+.4f | [%+.4f, %+.4f] | %.1f%% | %+.4f [%+.4f, %+.4f] |"
                 % (name, float(np.nanmean(a) - np.nanmean(b)), fisher_mean(a) - fisher_mean(b), lo, hi,
                    100 * float((diff > 0).mean()), np.median(diff), np.percentile(diff, 25), np.percentile(diff, 75)))

    L += ["", "## 4. Scoring region of the shuffled pairing", "",
          "| region | shuffled mean | Delta_spec |", "|---|---|---|",
          "| own masks (used): pred_i inside M_i, real_j inside M_j, over the union of the two masks | %.4f | %+.4f |"
          % (float(np.nanmean(s)), float(np.nanmean(m) - np.nanmean(s))),
          "| both maps inside M_i | %.4f | %+.4f |" % (float(np.nanmean(s_i)), float(np.nanmean(m) - np.nanmean(s_i))), "",
          "## 5. Clustered uncertainty", "",
          "Resampling the 18 strata with replacement, rather than the cells, respects the dependence between",
          "sibling cells of one dish. 95% interval of the own-marker score:", "",
          "| quantity | point | clustered 95% CI |", "|---|---|---|",
          "| own-marker rho | %.4f | [%.4f, %.4f] |" % (float(np.nanmean(m)), lo_rho, hi_rho), ""]

    with open(f"{OUTDIR}/ladder_statistics.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("\n".join(L[4:]))
    print(f"saved -> {OUTDIR}/ladder_statistics.md")


if __name__ == "__main__":
    import sys as _sys
    _cmd = _sys.argv[1] if len(_sys.argv) > 1 else ""
    _sys.argv = [_sys.argv[0]] + _sys.argv[2:]
    if _cmd == "fidelity":
        run_fidelity()
    elif _cmd == "ladder":
        run_ladder()
    elif _cmd == "statistics":
        run_statistics()
    else:
        raise SystemExit(
            "usage: python null_ladder.py {fidelity|ladder|statistics}")
