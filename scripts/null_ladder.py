"""The baseline / null ladder (the most important honesty gate).

Inference only. For each fold's frozen Stage-1 checkpoint, on the same S_test
cells as the fidelity analysis, scores five null predictors plus the decisive shuffled-pairing
control against the model's own predictions (reused from the fidelity analysis' per-cell cache
where possible). Reports Delta_specific = mean(pearson_own_matched) -
mean(pearson_own_shuffled): if <= 0.02, the paper's claim must narrow to
per-cell intensity/positivity prediction rather than morphological
reconstruction -- this script reports whatever number comes out, it does not
retune anything to make the gap look bigger.

Requires outputs/paper_recon/percell/r1_f{0,1}.pkl.gz to exist (run
reconstruction_fidelity.py first) for the matched (model) pearson_own values and cell
metadata (class, time_label, sample, mask_area, mask_ok).

Run from project root:
    python scripts/null_ladder.py [--force] [--max-cells N]
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.dataset import build_cell_inventory, load_mask_cache, make_split, make_inner_val_split, StemCellDataset
from src.model import StemCellNet
from src.transforms import ValTransform
from src.losses import StainingLoss
from src.train_stage1 import _OWN_CH

from _common import (
    PERCELDIR, TABDIR, FIGDIR, SEED,
    SINGLE_W, DOUBLE_W, OKABE_ITO,
    bootstrap_ci, metrics_leaf, update_metrics_json, save_fig,
)

IDX_TO_CLASS = {0: "a", 1: "n", 2: "o"}


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64); b = b.astype(np.float64)
    if a.size < 2:
        return float("nan")
    ac = a - a.mean(); bc = b - b.mean()
    denom = np.sqrt((ac * ac).sum() * (bc * bc).sum())
    if denom < 1e-12:
        return float("nan")
    return float((ac * bc).sum() / denom)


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

    ckpt_path = cfg.checkpoints_dir / f"stage1_f{fold}_best.pt"
    model = StemCellNet(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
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
        for batch in tqdm(loader, desc=f"r2 collect fold{fold}", unit="batch"):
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
    """Per-cell within-mask Pearson for stacked [N,H,W] arrays. Vectorised over cells."""
    N = pred_stack.shape[0]
    out = np.full(N, np.nan, dtype=np.float64)
    for i in range(N):
        m = mask_stack[i]
        if int(m.sum()) < 2:
            continue
        out[i] = _pearson(pred_stack[i][m], real_stack[i][m])
    return out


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
    print(f"\n[r2] {name} -- stratum-confound four-number report (stratum = class x time_label):")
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

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-cells", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[r2] device={device}")

    r1_paths = {f: PERCELDIR / f"r1_f{f}.pkl.gz" for f in (0, 1)}
    for f in (0, 1):
        assert r1_paths[f].exists(), f"the fidelity analysis must run first: missing {r1_paths[f]}"

    stain_fn = StainingLoss().to(device)

    all_rows = []
    all_matched, all_shuffled = [], []
    all_pos_pred, all_pos_shuffled_real = [], []

    for fold in (0, 1):
        print(f"\n[r2] === fold {fold} ===")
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

        # --- 5. shuffled-pairing null (the decisive control) ---
        perms = build_shuffled_pairs(meta, n_perms=6, tol=0.10, seed=SEED)
        shuffled_pearson_perms = []
        for p_idx, partner_idx in enumerate(perms):
            real_shuffled = real_own[partner_idx]
            shuffled_pearson_perms.append(_masked_pearson_stack(pred_own, real_shuffled, mask_arr))
        shuffled_main = shuffled_pearson_perms[0]
        shuffled_extra = np.stack(shuffled_pearson_perms[1:])  # [5, N]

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
    percell_path = PERCELDIR / "r2_nulls.pkl.gz"
    all_df.to_pickle(percell_path)
    print(f"\n[r2] wrote {percell_path} ({len(all_df):,} cells)")

    matched = np.concatenate(all_matched)
    shuffled = np.concatenate(all_shuffled)
    pos_pred_all = np.concatenate(all_pos_pred)
    pos_shuf_real_all = np.concatenate(all_pos_shuffled_real)

    delta_val, delta_lo, delta_hi = bootstrap_ci(matched - shuffled)
    print("\n[r2] === HONESTY GATE ===")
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

    print("\n[r2] === MASK CONSISTENCY CHECK (shuffled-pairing null, own-marker Pearson) ===")
    print("  matched   = _masked_pearson_stack(pred_own,       real_own,          mask_arr)  -> pearson(pred_i, real_i) within mask_i")
    print("  shuffled  = _masked_pearson_stack(pred_own,       real_own[partner], mask_arr)  -> pearson(pred_i, real_j) within mask_i")
    print("  The third argument to _masked_pearson_stack is mask_arr in BOTH calls (unpermuted, indexed by i, never mask_arr[partner_idx]).")
    print("  Confirmed by source inspection (null_ladder.py lines ~306 and ~335): shuffled branch uses mask_i, not mask_j.")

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
    print("\n[r2] ladder means:")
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
        "mask_consistency_check": (
            "shuffled branch of _masked_pearson_stack called with mask_arr (unpermuted, indexed "
            "by i) in both the matched and shuffled calls -- confirmed shuffled = pearson(pred_i, "
            "real_j) within mask_i, not mask_j."
        ),
        "positivity_null_stratum_report": pos_report,
        "central_fraction_null_stratum_report": cf_report,
        "n_total": int(len(all_df)),
        "note": ("population-template computed from a 5000-cell/class subsample of train_inner "
                "(not the full ~17-51k) for tractability; shuffled null matched within "
                "(class, time_label) stratum, mask_area +-10%, seed=42, 6 permutations "
                "(1 main + 5 for spread, std reported per cell as pearson_own_shuffled_std). "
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
    print(f"[r2] wrote {agg_path}")

    print("\n[r2] plotting F_null_ladder ...")
    fig_null_ladder(bar_means, matched, shuffled)
    print("[r2] done.")


if __name__ == "__main__":
    main()
