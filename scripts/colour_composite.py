"""Colour composite, CLASSIFIER-FREE.

Inference only on the frozen Stage-1 per-fold checkpoints. No Stage-2, no
render_head, no predicted class anywhere -- composites are built directly from
the three Stage-1 decoder output channels (GFAP, Olig2, NeuN).

COMPOSITE CONVENTION (src/visualize.py::colorize_markers): the three [0,1] marker
maps map to a display RGB as
    R = clip(Olig2 + NeuN, 0, 1)
    G = clip(GFAP  + Olig2, 0, 1)
    B = 0
i.e. GFAP->green, NeuN->red, Olig2->yellow (=R+G). Applied IDENTICALLY to the
real and the predicted maps, with no per-channel rescaling beyond the [0,1]
robust-normalised maps already produced by the pipeline (ValTransform). The
composite is therefore fully reproducible from the three channel maps and this
formula; no free parameters.

Metrics on S_test, both folds:
  2a per-channel Pearson / SSIM / MAE for ALL THREE channels (Pearson & SSIM
     surfaced from the fidelity analysis' cache where they were recorded but never reported; MAE
     computed here since the fidelity analysis cached only mae_own).
  2b per-pixel ANGULAR ERROR (deg) = arccos of cosine similarity between the
     real and predicted (GFAP,Olig2,NeuN) triplets, in-mask. Convention-
     independent -- the principled colour metric. Per-cell mean over valid
     in-mask pixels; report mean/median per class with fold values.
  2c per-pixel Delta-E in CIELAB (CIE76 = Euclidean distance in L*a*b*, which
     is exactly the 1976 CIELAB Delta-E) between real and predicted composites,
     in-mask -- the reader-facing number, under an ARBITRARY false-colour
     convention (stated).
  2d per-cell dominant-hue error: angle (deg) between the real and predicted
     mean in-mask marker vectors (marker space, convention-independent).

Null ladder for the colour result (item 4):
  - shuffled-pairing null: pred_i angular error vs real_j (partner from the same
    fold/sample, mask_area matched +-10%, seed 42), within mask_i.
  - constant mean-colour predictor: flat map = population mean marker vector from
    a 5000-cell/class train_inner subsample (same precedent as the null ladder's
    population-template), angular error vs each real test cell.

Figure F_composite (double column): per class, cells at angular-error quantiles
p10/p25/p50/p75/p90 (p90 = worst decile, kept in), seed 42:
    BF | predicted composite | real composite | predicted per-channel grayscale triplet.

Writes to the mutable working area outputs/paper_recon/ only. paper/assets/v1/
stays frozen and is NOT touched.

Run from project root:
    python scripts/colour_composite.py [--max-cells N] [--figs-only]
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import sys

import numpy as np
import pandas as pd
import torch
from skimage.color import rgb2lab, deltaE_cie76
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.dataset import build_cell_inventory, load_mask_cache, make_split, make_inner_val_split, StemCellDataset
from src.model import StemCellNet
from src.transforms import ValTransform
from src.losses import StainingLoss

from _common import (
    PERCELDIR, TABDIR, FIGDIR, SEED, DOUBLE_W, OKABE_ITO,
    bootstrap_ci, metrics_leaf, update_metrics_json, load_metrics_json, save_fig,
)
from null_ladder import build_shuffled_pairs

IDX_TO_CLASS = {0: "a", 1: "n", 2: "o"}
CLASS_NAME = {"a": "Astrocyte", "n": "Neuron", "o": "Oligodendrocyte"}
CHANNEL_NAMES = ["gfap", "olig2", "neun"]        # decoder output channel order 0,1,2
NORM_EPS = 1e-8
ANG_TOL = 1e-2   # min per-pixel vector norm to count a pixel as colour-defined


# ---------------------------------------------------------------------------
# Composite + metric kernels (all vectorised per batch)
# ---------------------------------------------------------------------------

def composite_rgb(maps3: np.ndarray) -> np.ndarray:
    """maps3: [..., 3, H, W] in [0,1] (channel order gfap,olig2,neun).
    Returns [..., H, W, 3] float composite in [0,1] per src/visualize.py convention."""
    gfap, olig2, neun = maps3[..., 0, :, :], maps3[..., 1, :, :], maps3[..., 2, :, :]
    r = np.clip(olig2 + neun, 0.0, 1.0)
    g = np.clip(gfap + olig2, 0.0, 1.0)
    b = np.zeros_like(gfap)
    return np.stack([r, g, b], axis=-1)


def _per_cell_masked_mean(per_pixel: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """per_pixel, valid: [B,H,W]. Returns [B] masked mean, NaN where <1 valid pixel."""
    B = per_pixel.shape[0]
    pp = np.where(valid, per_pixel, 0.0).reshape(B, -1)
    cnt = valid.reshape(B, -1).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pp.sum(1) / cnt
    out[cnt < 1] = np.nan
    return out


def angular_error_deg(pred3: np.ndarray, real3: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """pred3, real3: [B,3,H,W]; mask: [B,H,W] bool.
    Returns (per_cell_mean_deg [B], per_cell_valid_frac [B]) -- angle between the
    two marker triplets per in-mask, colour-defined pixel."""
    dot = (pred3 * real3).sum(1)                       # [B,H,W]
    pn = np.sqrt((pred3 ** 2).sum(1))
    rn = np.sqrt((real3 ** 2).sum(1))
    valid = mask & (pn > ANG_TOL) & (rn > ANG_TOL)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip(dot / (pn * rn + NORM_EPS), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos))                   # [B,H,W]
    per_cell = _per_cell_masked_mean(ang, valid)
    mask_cnt = mask.reshape(mask.shape[0], -1).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        valid_frac = valid.reshape(valid.shape[0], -1).sum(1) / np.maximum(mask_cnt, 1)
    return per_cell, valid_frac


def deltaE_cie76_percell(pred3: np.ndarray, real3: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-cell mean in-mask CIE76 Delta-E between the two composites. [B]."""
    pred_rgb = composite_rgb(pred3)                    # [B,H,W,3]
    real_rgb = composite_rgb(real3)
    lab_pred = rgb2lab(pred_rgb)                        # [B,H,W,3]
    lab_real = rgb2lab(real_rgb)
    de = deltaE_cie76(lab_pred, lab_real)              # [B,H,W]
    return _per_cell_masked_mean(de, mask)


def dominant_hue_error_deg(pred3: np.ndarray, real3: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-cell angle (deg) between mean in-mask marker vectors. [B]."""
    B = pred3.shape[0]
    m = mask[:, None, :, :]                             # [B,1,H,W]
    cnt = mask.reshape(B, -1).sum(1)[:, None]           # [B,1]
    with np.errstate(invalid="ignore", divide="ignore"):
        pred_mean = (pred3 * m).reshape(B, 3, -1).sum(-1) / cnt   # [B,3]
        real_mean = (real3 * m).reshape(B, 3, -1).sum(-1) / cnt
    dot = (pred_mean * real_mean).sum(1)
    pn = np.sqrt((pred_mean ** 2).sum(1)); rn = np.sqrt((real_mean ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip(dot / (pn * rn + NORM_EPS), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos))
    ang[cnt[:, 0] < 1] = np.nan
    return ang


def per_channel_mae(pred3: np.ndarray, real3: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """[B,3] in-mask MAE per channel."""
    B = pred3.shape[0]
    m = mask[:, None, :, :]
    cnt = mask.reshape(B, -1).sum(1)[:, None]
    ad = (np.abs(pred3 - real3) * m).reshape(B, 3, -1).sum(-1)   # [B,3]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ad / cnt
    out[cnt[:, 0] < 1] = np.nan
    return out


# ---------------------------------------------------------------------------
# Per-fold pass
# ---------------------------------------------------------------------------

def run_fold(fold: int, device: torch.device, max_cells: int = 0) -> dict:
    cfg = dataclasses.replace(Config.default(), FOLD=fold)
    cells = build_cell_inventory(cfg)
    masks = load_mask_cache(cfg)
    test_df = make_split(cells, fold=fold, split="test")
    if max_cells > 0:
        test_df = test_df.sample(n=min(max_cells, len(test_df)), random_state=SEED).reset_index(drop=True)

    ckpt_path = cfg.checkpoints_dir / f"stage1_f{fold}_best.pt"
    model = StemCellNet(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = StemCellDataset(test_df, cfg, ValTransform(cfg), masks)
    loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                        num_workers=cfg.NUM_WORKERS, pin_memory=(device.type == "cuda"))

    N, P = len(test_df), cfg.PAD_SIZE
    pred_store = np.empty((N, 3, P, P), dtype=np.float16)
    real_store = np.empty((N, 3, P, P), dtype=np.float16)
    mask_store = np.empty((N, P, P), dtype=bool)
    records = []
    ptr = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"r10 fold{fold}", unit="batch"):
            bf = batch["image"][:, 0:1].to(device)
            real3 = batch["image"][:, 1:4].numpy().astype(np.float32)     # [B,3,H,W]
            mask = batch["mask"].numpy().astype(bool)
            pred3 = model(bf)["staining"].cpu().numpy().astype(np.float32)  # [B,3,H,W]

            ang, valid_frac = angular_error_deg(pred3, real3, mask)
            de = deltaE_cie76_percell(pred3, real3, mask)
            hue = dominant_hue_error_deg(pred3, real3, mask)
            mae3 = per_channel_mae(pred3, real3, mask)

            B = pred3.shape[0]
            class_idx = batch["class_idx"].numpy()
            for b in range(B):
                cls = IDX_TO_CLASS[int(class_idx[b])]
                records.append({
                    "cell_key": f"{cls}_{batch['time_label'][b]}_{int(batch['sample'][b])}_{batch['cell_id'][b]}",
                    "fold": fold, "sample": int(batch["sample"][b]), "class": cls,
                    "mask_ok": bool(batch["mask_ok"][b]),
                    "angular_error_deg": float(ang[b]), "angular_valid_frac": float(valid_frac[b]),
                    "deltaE_cie76": float(de[b]), "dominant_hue_error_deg": float(hue[b]),
                    "mae_gfap": float(mae3[b, 0]), "mae_olig2": float(mae3[b, 1]), "mae_neun": float(mae3[b, 2]),
                })
            pred_store[ptr:ptr + B] = pred3.astype(np.float16)
            real_store[ptr:ptr + B] = real3.astype(np.float16)
            mask_store[ptr:ptr + B] = mask
            ptr += B

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    df = pd.DataFrame.from_records(records)

    # ---- null ladder (within this fold) ----
    # shuffled-pairing: pred_i vs real_j, partner from build_shuffled_pairs (same
    # fold=same sample; mask_area matched +-10%, seed 42), angular error within mask_i.
    meta = df[["cell_key", "class"]].copy()
    meta["time_label"] = [k.split("_")[1] for k in df["cell_key"]]
    meta["mask_area"] = mask_store.reshape(N, -1).sum(1)
    perms = build_shuffled_pairs(meta, n_perms=1, tol=0.10, seed=SEED)
    partner = perms[0]
    shuffled_ang = np.full(N, np.nan)
    for start in range(0, N, 256):
        end = min(start + 256, N)
        pj = real_store[partner[start:end]].astype(np.float32)
        pi = pred_store[start:end].astype(np.float32)
        mi = mask_store[start:end]
        a, _ = angular_error_deg(pi, pj, mi)
        shuffled_ang[start:end] = a
    df["shuffled_angular_error_deg"] = shuffled_ang

    # constant mean-colour predictor: population mean marker vector from a
    # 5000-cell/class train_inner subsample (no leakage; matches the null ladder precedent).
    const_vec = _train_inner_mean_colour(fold, per_class_n=5000)   # [3]
    const_ang = np.full(N, np.nan)
    for start in range(0, N, 256):
        end = min(start + 256, N)
        ri = real_store[start:end].astype(np.float32)
        mi = mask_store[start:end]
        Bloc = end - start
        const_pred = np.broadcast_to(const_vec[None, :, None, None], (Bloc, 3, P, P)).copy()
        a, _ = angular_error_deg(const_pred, ri, mi)
        const_ang[start:end] = a
    df["const_angular_error_deg"] = const_ang

    del pred_store, real_store, mask_store
    gc.collect()
    return {"df": df, "const_vec": const_vec}


def _train_inner_mean_colour(fold: int, per_class_n: int = 5000) -> np.ndarray:
    """Population mean in-mask marker vector over a train_inner subsample. [3]."""
    cfg = dataclasses.replace(Config.default(), FOLD=fold)
    cells = build_cell_inventory(cfg)
    masks = load_mask_cache(cfg)
    s_train = make_split(cells, fold=fold, split="train")
    train_inner, _ = make_inner_val_split(s_train, cfg.VAL_INNER_FRAC, cfg.INNER_SPLIT_SEED)
    subs = []
    for cls in ("a", "n", "o"):
        g = train_inner[train_inner["class"] == cls]
        subs.append(g.sample(n=min(per_class_n, len(g)), random_state=SEED))
    sub = pd.concat(subs).reset_index(drop=True)
    ds = StemCellDataset(sub, cfg, ValTransform(cfg), masks)
    loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS)
    ssum = np.zeros(3, dtype=np.float64); n = 0
    for batch in loader:
        real3 = batch["image"][:, 1:4].numpy().astype(np.float32)
        mask = batch["mask"].numpy().astype(bool)
        m = mask[:, None, :, :]
        ssum += (real3 * m).reshape(real3.shape[0], 3, -1).sum(-1).sum(0)
        n += mask.reshape(mask.shape[0], -1).sum()
    return (ssum / max(n, 1)).astype(np.float32)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def build_montage(all_df: pd.DataFrame, device: torch.device) -> None:
    import matplotlib.pyplot as plt

    quantiles = [0.10, 0.25, 0.50, 0.75, 0.90]
    classes = [("a", "Astrocyte"), ("n", "Neuron"), ("o", "Oligodendrocyte")]
    chosen = []
    for cls, cls_label in classes:
        g = all_df[(all_df["class"] == cls) & all_df["angular_error_deg"].notna()].sort_values("angular_error_deg")
        n = len(g)
        for q in quantiles:
            row = g.iloc[int(round(q * (n - 1)))]
            chosen.append((cls, cls_label, q, row))

    cfgs = {f: dataclasses.replace(Config.default(), FOLD=f) for f in (0, 1)}
    cells_cache = {f: build_cell_inventory(cfgs[f]) for f in (0, 1)}
    masks_cache = {f: load_mask_cache(cfgs[f]) for f in (0, 1)}
    models = {}
    for f in (0, 1):
        m = StemCellNet(cfgs[f]).to(device)
        ck = torch.load(cfgs[f].checkpoints_dir / f"stage1_f{f}_best.pt", map_location=device, weights_only=True)
        m.load_state_dict(ck["model_state_dict"]); m.eval()
        models[f] = m

    n_rows = len(chosen)
    col_titles = ["BF", "Pred composite", "Real composite", "Pred GFAP", "Pred Olig2", "Pred NeuN"]
    fig, axes = plt.subplots(n_rows, 6, figsize=(DOUBLE_W, 1.02 * n_rows))
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=6.5)

    for i, (cls, cls_label, q, row) in enumerate(chosen):
        fold = int(row["fold"])
        cell_id = row["cell_key"].split("_")[-1]
        time_label = row["cell_key"].split("_")[1]
        sample = int(row["cell_key"].split("_")[2])
        cells = cells_cache[fold]
        cr = cells[(cells["class"] == cls) & (cells["time_label"] == time_label) &
                   (cells["sample"] == sample) & (cells["cell_id"] == cell_id)].iloc[[0]].reset_index(drop=True)
        sample_d = StemCellDataset(cr, cfgs[fold], ValTransform(cfgs[fold]), masks_cache[fold])[0]
        bf_np = sample_d["image"][0].numpy()
        real3 = sample_d["image"][1:4].numpy()
        with torch.no_grad():
            pred3 = models[fold](sample_d["image"][0:1].unsqueeze(0).to(device))["staining"][0].cpu().numpy()

        bf_disp = (bf_np - bf_np.min()) / (bf_np.max() - bf_np.min() + 1e-8)
        pred_rgb = composite_rgb(pred3[None])[0]
        real_rgb = composite_rgb(real3[None])[0]

        axes[i, 0].imshow(bf_disp, cmap="gray", vmin=0, vmax=1)
        axes[i, 1].imshow(np.clip(pred_rgb, 0, 1))
        axes[i, 2].imshow(np.clip(real_rgb, 0, 1))
        for k in range(3):
            axes[i, 3 + k].imshow(pred3[k], cmap="gray", vmin=0, vmax=1)
        axes[i, 0].set_ylabel(f"{cls_label}\np{int(q*100)}  {row['angular_error_deg']:.0f}°",
                              fontsize=5.2, rotation=0, ha="right", va="center", labelpad=26)
        for j in range(6):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])

    fig.subplots_adjust(left=0.11, right=0.995, top=0.975, bottom=0.005, hspace=0.28, wspace=0.05)
    fig.suptitle("the colour composite: colour composite, quantile-sampled on angular error (p90 = worst decile, kept in; SEED=42). "
                 "Colour fidelity is bounded by marker specificity (kappa=0.13); spatially accurate, "
                 "colorimetrically unreliable, biased toward NeuN.", fontsize=6.2, y=0.995)
    save_fig(fig, "F_composite")


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def _fold_split(g: pd.DataFrame, col: str, stat="mean") -> tuple[float, float]:
    f = lambda d: float(np.nanmedian(d) if stat == "median" else np.nanmean(d))
    return f(g[g["fold"] == 0][col]), f(g[g["fold"] == 1][col])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cells", type=int, default=0)
    ap.add_argument("--figs-only", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[r10] device={device}")

    percell_path = PERCELDIR / "r10_composite.pkl.gz"
    if args.figs_only:
        all_df = pd.read_pickle(percell_path)
    else:
        parts, const_vecs = [], {}
        for fold in (0, 1):
            out = run_fold(fold, device, max_cells=args.max_cells)
            parts.append(out["df"]); const_vecs[fold] = out["const_vec"].tolist()
        all_df = pd.concat(parts, ignore_index=True)
        all_df.to_pickle(percell_path)
        print(f"[r10] wrote {percell_path} ({len(all_df):,} cells)")

    # ---- surface per-channel Pearson/SSIM (from the fidelity analysis cache) + MAE (this pass) ----
    r1 = pd.concat([pd.read_pickle(PERCELDIR / f"r1_f{f}.pkl.gz") for f in (0, 1)], ignore_index=True)
    per_channel = {}
    for ch in CHANNEL_NAMES:
        pear = float(np.nanmean(r1[f"pearson_{ch}"]))
        pf0, pf1 = float(np.nanmean(r1[r1.fold == 0][f"pearson_{ch}"])), float(np.nanmean(r1[r1.fold == 1][f"pearson_{ch}"]))
        ssim = float(np.nanmean(r1[f"ssim_{ch}"]))
        mae = float(np.nanmean(all_df[f"mae_{ch}"]))
        mf0, mf1 = _fold_split(all_df, f"mae_{ch}")
        per_channel[ch] = {
            "pearson": metrics_leaf(pear, *bootstrap_ci(r1[f"pearson_{ch}"].values)[1:], int(r1[f"pearson_{ch}"].notna().sum()), fold0=pf0, fold1=pf1),
            "ssim_mean": ssim,
            "mae": metrics_leaf(mae, *bootstrap_ci(all_df[f"mae_{ch}"].values)[1:], int(all_df[f"mae_{ch}"].notna().sum()), fold0=mf0, fold1=mf1),
        }

    def _ang_block(col: str) -> dict:
        v, lo, hi = bootstrap_ci(all_df[col].values)
        med = float(np.nanmedian(all_df[col]))
        mf0, mf1 = _fold_split(all_df, col, "mean")
        block = {"mean": metrics_leaf(v, lo, hi, int(all_df[col].notna().sum()), fold0=mf0, fold1=mf1),
                 "median": med, "per_class": {}}
        for cls, g in all_df.groupby("class"):
            cv, clo, chi = bootstrap_ci(g[col].values)
            cf0, cf1 = _fold_split(g, col, "mean")
            block["per_class"][cls] = {"mean": metrics_leaf(cv, clo, chi, int(g[col].notna().sum()), fold0=cf0, fold1=cf1),
                                       "median": float(np.nanmedian(g[col]))}
        return block

    # ---- null ladder for angular error ----
    model_ang = float(np.nanmean(all_df["angular_error_deg"]))
    shuf_ang = float(np.nanmean(all_df["shuffled_angular_error_deg"]))
    const_ang = float(np.nanmean(all_df["const_angular_error_deg"]))

    r10_metrics = {
        "composite_convention": ("R=clip(Olig2+NeuN,0,1); G=clip(GFAP+Olig2,0,1); B=0; "
                                 "GFAP->green, NeuN->red, Olig2->yellow; identical for real & pred; "
                                 "inputs are the [0,1] robust-normalised maps, no extra per-channel scaling."),
        "per_channel_fidelity": per_channel,
        "angular_error_deg": _ang_block("angular_error_deg"),
        "deltaE_cie76": _ang_block("deltaE_cie76"),
        "dominant_hue_error_deg": _ang_block("dominant_hue_error_deg"),
        "colour_null_ladder_angular_error_deg": {
            "model": model_ang, "shuffled_pairing": shuf_ang, "constant_mean_colour": const_ang,
            "note": ("angular error in degrees, lower = better; shuffled = pred_i vs real_j "
                     "(same fold/sample, mask_area +-10%, seed 42); constant = flat population "
                     "mean colour from 5000-cell/class train_inner subsample."),
        },
        "deltaE_note": ("CIE76 (Euclidean distance in CIELAB L*a*b*, i.e. the 1976 Delta-E). "
                        "Agreement under an ARBITRARY false-colour convention -- not a perceptual "
                        "claim about the real biology."),
        "angular_valid_frac_mean": float(np.nanmean(all_df["angular_valid_frac"])),
        "n_total": int(len(all_df)),
        "n_angular_nan": int(all_df["angular_error_deg"].isna().sum()),
    }
    update_metrics_json("r10", r10_metrics)
    print("[r10] metrics.json['r10'] written.")

    # ---- table ----
    rows = []
    for ch in CHANNEL_NAMES:
        rows.append({"metric": f"pearson_{ch}", "value": per_channel[ch]["pearson"]["value"],
                     "fold0": per_channel[ch]["pearson"]["fold0"], "fold1": per_channel[ch]["pearson"]["fold1"]})
        rows.append({"metric": f"ssim_{ch}", "value": per_channel[ch]["ssim_mean"], "fold0": np.nan, "fold1": np.nan})
        rows.append({"metric": f"mae_{ch}", "value": per_channel[ch]["mae"]["value"],
                     "fold0": per_channel[ch]["mae"]["fold0"], "fold1": per_channel[ch]["mae"]["fold1"]})
    for name, col in [("angular_error_deg", "angular_error_deg"), ("deltaE_cie76", "deltaE_cie76"),
                      ("dominant_hue_error_deg", "dominant_hue_error_deg")]:
        f0, f1 = _fold_split(all_df, col)
        rows.append({"metric": f"{name}_mean", "value": float(np.nanmean(all_df[col])), "fold0": f0, "fold1": f1})
        rows.append({"metric": f"{name}_median", "value": float(np.nanmedian(all_df[col])), "fold0": np.nan, "fold1": np.nan})
    rows += [
        {"metric": "angular_error_model", "value": model_ang, "fold0": np.nan, "fold1": np.nan},
        {"metric": "angular_error_shuffled", "value": shuf_ang, "fold0": np.nan, "fold1": np.nan},
        {"metric": "angular_error_constant", "value": const_ang, "fold0": np.nan, "fold1": np.nan},
    ]
    pd.DataFrame(rows).round(4).to_csv(TABDIR / "T_r10_colour.csv", index=False)
    print(f"[r10] wrote {TABDIR / 'T_r10_colour.csv'}")

    # ---- report highlights ----
    print("\n[r10] === COLOUR RESULT SUMMARY ===")
    for ch in CHANNEL_NAMES:
        pc = per_channel[ch]
        print(f"  {ch:>6}: Pearson={pc['pearson']['value']:.4f}  SSIM={pc['ssim_mean']:.4f}  MAE={pc['mae']['value']:.4f}")
    print(f"  angular error (deg): mean={model_ang:.2f}  median={float(np.nanmedian(all_df['angular_error_deg'])):.2f}")
    print(f"  Delta-E (CIE76):     mean={float(np.nanmean(all_df['deltaE_cie76'])):.2f}  "
          f"median={float(np.nanmedian(all_df['deltaE_cie76'])):.2f}")
    print(f"  dominant-hue error:  mean={float(np.nanmean(all_df['dominant_hue_error_deg'])):.2f} deg")
    print(f"  angular ladder (deg, lower=better): model={model_ang:.2f}  "
          f"shuffled={shuf_ang:.2f}  constant={const_ang:.2f}")

    print("\n[r10] building F_composite ...")
    build_montage(all_df, device)
    print("[r10] done. NOTE: paper/assets/v1/ NOT touched -- the colour composite lives in outputs/paper_recon/ "
          "pending a v2 freeze decision.")


if __name__ == "__main__":
    main()
