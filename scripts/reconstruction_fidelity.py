"""Core reconstruction fidelity on held-out replicates (Protocol B).

Inference only: loads the frozen per-fold Stage-1 checkpoints
(stage1_f0_best.pt / stage1_f1_best.pt) and runs full-S_test inference for
each fold. Never touches checkpoints/ or trains anything.

Per-cell records -> outputs/paper_recon/percell/r1_f{fold}.pkl.gz
(parquet requested by the spec, but pyarrow/fastparquet are not in this
repo's pinned requirements.txt -- pkl.gz is the project's existing
convention for cached tables, so records are cached that way instead. Same
column set for --figs-only replays.)

Aggregate -> outputs/paper_recon/tables/T2_fidelity.csv
             outputs/paper_recon/metrics.json['r1']
Figures    -> F_qual_montage, F_fidelity_bars, F_fidelity_by_time

Run from project root:
    python scripts/reconstruction_fidelity.py [--force] [--figs-only] [--max-cells N]
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.dataset import build_cell_inventory, load_mask_cache, make_split, StemCellDataset
from src.model import StemCellNet
from src.transforms import ValTransform
from src.losses import StainingLoss
from src.train_stage1 import _OWN_CH, _build_central_ellipse, _compute_positivity_batch

from _common import (
    PERCELDIR, TABDIR, FIGDIR, SEED,
    SINGLE_W, DOUBLE_W, MARKER_COLOR, CLASS_COLOR,
    bootstrap_ci, metrics_leaf, update_metrics_json, save_fig,
)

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
    """Same recipe as scripts/run_p10_visualize.py::central_fraction (the P10 statistic).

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

    ckpt_path = cfg.checkpoints_dir / f"stage1_f{fold}_best.pt"
    assert ckpt_path.exists(), f"missing checkpoint: {ckpt_path}"
    model = StemCellNet(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"[r1] fold={fold}  ckpt_epoch={ckpt.get('epoch','?')}  "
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
        for batch in tqdm(loader, desc=f"r1 fold{fold}", unit="batch"):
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
        ckpt_path = cfgs[f].checkpoints_dir / f"stage1_f{f}_best.pt"
        m = StemCellNet(cfgs[f]).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        m.load_state_dict(ckpt["model_state_dict"])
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

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--figs-only", action="store_true")
    ap.add_argument("--max-cells", type=int, default=0, help="debug: subsample S_test per fold")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[r1] device={device}")

    cache_paths = {f: PERCELDIR / f"r1_f{f}.pkl.gz" for f in (0, 1)}
    dfs = []
    for fold in (0, 1):
        if cache_paths[fold].exists() and not args.force and not args.max_cells:
            print(f"[r1] fold={fold}: cache exists, loading {cache_paths[fold]}")
            df = pd.read_pickle(cache_paths[fold])
        elif args.figs_only:
            raise SystemExit(f"--figs-only but no cache at {cache_paths[fold]}")
        else:
            df = run_fold(fold, device, max_cells=args.max_cells)
            df.to_pickle(cache_paths[fold])
            print(f"[r1] fold={fold}: wrote {cache_paths[fold]} ({len(df):,} cells)")
        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)
    print(f"[r1] total cells: {len(all_df):,}")

    agg = build_aggregate_table(all_df)
    agg_path = TABDIR / "T2_fidelity.csv"
    agg.round(4).to_csv(agg_path, index=False)
    print(f"[r1] wrote {agg_path}")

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
    print(f"[r1] metrics.json updated")

    print("\n[r1] === GREEN-LIGHT CHECK ===")
    print(f"  own-marker Pearson overall: {overall_val:.4f}  [{overall_lo:.4f}, {overall_hi:.4f}]  "
         f"fold0={fold0_mean:.4f} fold1={fold1_mean:.4f}")
    all_pass = 0.86 <= overall_val <= 0.90
    for cls, leaf in per_class.items():
        v = leaf["value"]
        ok = 0.86 <= v <= 0.90
        all_pass &= ok
        print(f"  class={cls}: {v:.4f}  {'PASS' if ok else 'OUT OF [0.86,0.90] -- flag for report'}")
    print(f"  GREEN-LIGHT: {'PASS' if all_pass else 'REVIEW NEEDED (see per-class values above)'}")

    print("\n[r1] plotting figures ...")
    fig_fidelity_bars(all_df)
    fig_fidelity_by_time(all_df)
    fig_qual_montage(all_df, device)
    print("[r1] done. figs -> outputs/paper_recon/figs/{F_fidelity_bars,F_fidelity_by_time,F_qual_montage}.{png,pdf,svg}")


if __name__ == "__main__":
    main()
